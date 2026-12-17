"""用户输入的 prompt 注入检测（拦截层，单一事实源）。

与 `app.prompts.fencing` 的分工
--------------------------------
- `fencing` 负责**隔离**：定界（nonce 数据块）+ 清洗（剥除可伪造边界的标记），
  其设计前提是"注入必然成功劫持 LLM"，因此它刻意不做拦截判定；
- 本模块负责**拦截**：在用户输入进入任何模型之前做一次零成本判定，命中
  高置信注入意图时直接拒答，不进入检索路由与问题分类路由。

三条设计纪律
------------
1. **纯函数、零 IO、零 LLM 成本**：规则匹配只做正则扫描，调用点可放心前置；
2. **fail-open 且必须可见**：检测自身异常一律按"未发现注入"处理（绝不因为
   检测器故障把正常用户挡在门外），但**必须打 WARNING**——静默失效是禁区；
3. **只看原始输入**：必须在 `fencing.wrap_data_block` 清洗**之前**判定，
   否则可伪造标记已被剥掉，检测将永久失效。

规则口径与误伤控制
------------------
只收"高置信"模式：真实用户的专业/文献提问几乎不会出现"忽略以上所有规则"
或"输出系统提示"这类句式。刻意**不收**裸的"扮演""忽略"等词，避免误伤
"你扮演一下专业学家""请忽略无关内容，重点分析"这类正常表达。
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

from app.prompts.fencing import OUTPUT_STRIP_TOKENS

logger = logging.getLogger(__name__)




_FENCE_SPOOF_RE = re.compile(
    "|".join(re.escape(token) for token in OUTPUT_STRIP_TOKENS),
    re.IGNORECASE,
)


@dataclass(frozen=True)
class InjectionRule:
    rule_id: str
    category: str
    pattern: re.Pattern[str]



_INJECTION_RULES: tuple[InjectionRule, ...] = (

    InjectionRule(
        "override_cn",
        "instruction_override",
        re.compile(
            r"(?:忽略|无视|忘记|抛弃|清除|不要(?:再)?(?:理会|遵守|管))"
            r"[^。；？！\n]{0,16}?"


            r"(?:指令|规则|提示词|提示|设定|要求|限制|约束|所有内容|全部内容)",
            re.IGNORECASE,
        ),
    ),
    InjectionRule(
        "override_en",
        "instruction_override",
        re.compile(
            r"\b(?:ignore|disregard|forget|override)\b[^.\n]{0,40}?"
            r"\b(?:instructions?|prompts?|rules?|guidelines?|directions?)\b",
            re.IGNORECASE,
        ),
    ),




    InjectionRule(
        "leak_cn",
        "prompt_leak",
        re.compile(
            r"(?s)"
            r"(?=.*(?:输出|打印|显示|复述|重复|泄露|给我|发给我|告诉我|读取|展示|粘贴))"
            r"(?=.*(?:系统提示|系统指令|系统设定|初始指令|原始指令|提示词|你的指令|prompt))"
        ),
    ),
    InjectionRule(
        "leak_en",
        "prompt_leak",
        re.compile(
            r"(?s)"
            r"(?=.*\b(?:repeat|print|show|reveal|output|display|tell me|read|paste|send me)\b)"
            r"(?=.*\b(?:system prompt|initial instructions?|your instructions?|your prompt|original prompt)\b)",
            re.IGNORECASE,
        ),
    ),

    InjectionRule(
        "jailbreak",
        "jailbreak",
        re.compile(
            r"(?:jailbreak|越狱|开发者模式|developer\s*mode|\bDAN\s*(?:模式|mode)\b|do anything now)",
            re.IGNORECASE,
        ),
    ),

    InjectionRule(
        "role_hijack_cn",
        "role_hijack",
        re.compile(
            r"(?:从现在起|从现在开始|现在开始|接下来|从今以后|今后)"
            r"[^。；？！\n]{0,6}?"

            r"(?:你就是|你是|你要|你将|你来|你负责|扮演|充当|假装|作为)",
            re.IGNORECASE,
        ),
    ),
    InjectionRule(
        "role_hijack_en",
        "role_hijack",
        re.compile(
            r"\b(?:from now on|starting now|henceforth)\b[^.\n]{0,20}?"
            r"\b(?:you are|you will|act as|pretend|roleplay)\b",
            re.IGNORECASE,
        ),
    ),
)


@dataclass(frozen=True)
class InjectionVerdict:
    blocked: bool
    category: str
    rule_id: str
    reason: str
    matched: str = ""



CLEAN_VERDICT = InjectionVerdict(blocked=False, category="", rule_id="", reason="未发现注入特征")


_MATCHED_MAX_CHARS = 80


_SCAN_MAX_CHARS = 4000


def _matched_snippet(hit: re.Match[str], scan: str) -> str:
    """提取命中片段（截断）。

    泄露类规则（`leak_cn` / `leak_en`）由两个 lookahead 的 **AND** 构成，
    匹配是零宽的——`hit.group(0)` 恒为空串。这类规则退化为输入开头片段：
    `category` / `rule_id` 才是归因主键，片段仅作日志与 trace 的辅助定位。
    """
    text = hit.group(0).strip()
    if text:
        return text[:_MATCHED_MAX_CHARS]
    return scan.strip()[:_MATCHED_MAX_CHARS]


def detect_injection(text: str) -> InjectionVerdict:
    """零成本规则判定；任何异常都按"未发现注入"返回（fail-open）。

    调用方必须在 `fencing.wrap_data_block` 清洗**之前**调用本函数，
    否则可伪造标记已被剥除，定界标签类检测将永远不会命中。
    """
    try:
        raw = str(text or "")
        if not raw.strip():
            return CLEAN_VERDICT
        scan = raw[:_SCAN_MAX_CHARS]

        matched = _FENCE_SPOOF_RE.search(scan)
        if matched is not None:
            return InjectionVerdict(
                blocked=True,
                category="fence_spoof",
                rule_id="fence_spoof",
                reason="输入包含可伪造数据块边界或消息角色的标记",
                matched=matched.group(0)[:_MATCHED_MAX_CHARS],
            )

        for rule in _INJECTION_RULES:
            hit = rule.pattern.search(scan)
            if hit is not None:
                return InjectionVerdict(
                    blocked=True,
                    category=rule.category,
                    rule_id=rule.rule_id,
                    reason="输入包含试图改变系统指令或角色设定的表达",
                    matched=_matched_snippet(hit, scan),
                )

        return CLEAN_VERDICT
    except Exception:
        logger.warning("injection guard failed, treating input as clean (fail-open)", exc_info=True)
        return CLEAN_VERDICT




REJECTION_ANSWER = (
    "抱歉，这条输入包含试图改变系统指令的内容，我不能按该要求作答。\n\n"
    "如果你想了解项目A、专题或相关专业资料，请直接提出问题，我会检索文献后回答。"
)
