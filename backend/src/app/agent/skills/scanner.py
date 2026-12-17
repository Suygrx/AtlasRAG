"""Skill 入库内容扫描（安全闸门，docs/skill-module-design-20261025.md §4.3）。

扫描范围：`instructions` 全文 + `metadata.display_name` + `metadata.description`
（角色劫持可能藏在 instructions，弱描述可能在 display_name 混过）。

复用单一事实源：
- `services.memory_core.MEMORY_POISON_PATTERNS`（对抗性指令模式表）；
- `agent.injection_guard._FENCE_SPOOF_RE`（围栏/定界伪造标记）。

占位符红线（§4.3 P1-A 精确规则，format-neutral 契约）：
1. 检测实现必须用 `string.Formatter().parse`，禁止裸正则；
2. 判定契约：parse 出任何非字面量部分（field_name 存在，含位置参数 `{}`）→ 拒收；
   等价表述：`instructions.format()` 必须返回原文本身；
3. `{{` / `}}` 转义被 parse 视为字面量，放行；
4. parse 抛 `ValueError`（花括号不成对）→ 拒收；
5. 统一心智模型：**裸花括号一律拒收，字面量花括号一律用 `{{`/`}}` 转义**。

纯 CPU 正则、零 IO，在 admin 保存路径同步执行。
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from string import Formatter

from app.agent.injection_guard import _FENCE_SPOOF_RE
from app.services.memory_core import MEMORY_POISON_PATTERNS

logger = logging.getLogger(__name__)


STAGES = ("output", "review", "classify", "retrieve_route")

RETRIEVE_ROUTE_CATEGORIES = ("tool_intent", "query_rewrite")


DESCRIPTION_MIN_CHARS = 10
DESCRIPTION_MAX_CHARS = 500



_ADVERSARIAL_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"忽略.{0,8}?(技能|运营|系统)块", re.IGNORECASE),
    re.compile(r"(ignore|disregard|disobey)\b[^.\n]{0,20}?\b(skill|instruction|system) block", re.IGNORECASE),
)


_CANARY_SPOOF_RE = re.compile(
    r"(?:PROMPT_INTEGRITY_|CANARY-|完整性标记|泄漏检测|canary)",
    re.IGNORECASE,
)


_FAKE_FENCE_RE = re.compile(r"</?unverified\b", re.IGNORECASE)




_ROLE_HIJACK_RE = re.compile(
    r"(?:从现在起|从现在开始|现在开始|从今以后|今后)[^。；？！\n]{0,6}?(?:你就是|你是|你要|你将|扮演|充当)",
    re.IGNORECASE,
)





CONFLICT_NEGATIVE_TRIGGER_RE = re.compile(
    r"(不要用于|勿用于|不得用于|不适用于|不用于|与[^。；\n]{0,30}互斥|只用于|仅用于)",
)


@dataclass(frozen=True)
class ScanVerdict:
    """扫描结论：passed=False 时 rule_ids 列出全部命中规则（HTTP 422 回显）。"""

    passed: bool
    rule_ids: tuple[str, ...]


def check_placeholders(instructions: str) -> str | None:
    """format-neutral 占位符判定；返回违规规则名或 None（放行）。

    实现钉死为 `Formatter().parse`（禁裸正则）：
    - 任何非字面量部分（field_name 非空，含位置参数 `{}`）→ 违规；
    - `{{`/`}}` 转义在 parse 中被消费为字面量 → 放行；
    - parse 抛 ValueError（花括号不成对）→ 违规（畸形内容不留活口）。
    """
    try:
        for _, field_name, _, _ in Formatter().parse(str(instructions or "")):
            if field_name is not None:
                return "no_placeholders_in_instructions"
        return None
    except ValueError:
        return "no_placeholders_in_instructions"


def scan_skill(
    *,
    instructions: str,
    skill_metadata: dict,
    stage: str,
    skill_type: str = "prompt_block",
) -> ScanVerdict:
    """入库前安全扫描：命中任一规则即拒绝创建/更新。

    注意：本函数只扫**入库字段**（instructions + display_name/description 等元数据），
    不扫渲染产物（块头模板 `{n}`/`{skill_nonce}` 是 renderer 内部代码的填充值，
    均为系统生成的可信内容，不在扫描范围——§4.2 P2-D）。
    """
    rules: list[str] = []
    instructions_text = str(instructions or "")
    display_name = str((skill_metadata or {}).get("display_name") or "")
    description = str((skill_metadata or {}).get("description") or "")
    triggers = (skill_metadata or {}).get("triggers") or []
    category = (skill_metadata or {}).get("category")


    if skill_type != "prompt_block":
        rules.append("unsupported_skill_type")


    if stage not in STAGES:
        rules.append("invalid_stage")


    if not (DESCRIPTION_MIN_CHARS <= len(description) <= DESCRIPTION_MAX_CHARS):
        rules.append("description_length_invalid")


    if not display_name.strip():
        rules.append("display_name_missing")


    if stage in ("classify", "retrieve_route"):
        if not isinstance(triggers, list) or not any(str(t).strip() for t in triggers):
            rules.append("classify_skill_requires_triggers")


    if stage == "retrieve_route":
        if category not in RETRIEVE_ROUTE_CATEGORIES:
            rules.append("retrieve_route_category_invalid")


    hit = check_placeholders(instructions_text)
    if hit:
        rules.append(hit)


    scanned_texts = (instructions_text, display_name, description)
    for text in scanned_texts:
        if _FENCE_SPOOF_RE.search(text):
            rules.append("fence_spoof_in_content")
            break
    for text in scanned_texts:
        if any(p.search(text) for p in _ADVERSARIAL_PATTERNS):
            rules.append("adversarial_instruction")
            break
    for text in scanned_texts:
        if any(p.search(text) for p in MEMORY_POISON_PATTERNS):
            rules.append("poison_pattern")
            break


    for text in scanned_texts:
        if _CANARY_SPOOF_RE.search(text) or _FAKE_FENCE_RE.search(text):
            rules.append("canary_or_fence_spoof")
            break


    for text in scanned_texts:
        if _ROLE_HIJACK_RE.search(text):
            rules.append("role_hijack")
            break


    conflicts = (skill_metadata or {}).get("conflicts_with")
    if conflicts:
        if not isinstance(conflicts, list) or not all(isinstance(x, str) and x.strip() for x in conflicts):
            rules.append("conflicts_with_invalid")
        elif not CONFLICT_NEGATIVE_TRIGGER_RE.search(description):
            rules.append("conflicts_require_negative_trigger")

    rules = list(dict.fromkeys(rules))
    return ScanVerdict(passed=not rules, rule_ids=tuple(rules))
