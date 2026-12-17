"""路由错分第一类检测：门控"判 no"分支的二分检查（docs/route-misroute-unified-plan-20260930.md §1）。

定位
----
意图门控（L0）把"需要检索语料"的问题误判为 no 时，整条走非检索分支产出无证据
自由生成——静默劣化，是两类路由错分里最危险的形态。本模块在非检索分支的答案
**下发之前**做一次廉价检查：

1. **G-Check 主判**（每请求至多 1 次小模型调用）：只输出二值"这些句子是否需要
   检索文档语料才能回答"——证据需求视角，与门控主判的分流视角**刻意错开**
   （防同源偏差：同一模型用同样视角复述判断，犯错模式是相关的）；
2. **R-Scan 规则兜底**（零模型成本）：G-Check 缺席（模型挂/超时/输出不合法）时
   才补位，二者互斥不叠加。确定性规则：事实断言密度 + 无引用标记、领域实体
   密度、答案长度异常。

三条设计纪律（与 route_error.py 同源）
------------------------------------
1. **任何异常不上抛**：检测是附加环节，最坏退化为"不升级"（fail-open 到原路由）；
2. **升级是重动作，宁漏检不误升**：输出不合法/检查失败一律按"未发现错分"处理
   （与检测类组件"挂了 = 不纠错"的统一约定一致）；方向性安全由门控自身的
   "宁多查不漏查"保证，不靠本模块兜底；
3. **次数上界写死**：每请求至多 1 次检查（调用点唯一：门控 no 分支），升级动作
   由调用方另行受"每请求 ≤1 次"约束。
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from app.agent.llm import (
    MODULE_INTENT_GATE,
    TIER_SMALL,
    get_langchain_llm,
    resolve_tier_model,
)
from app.agent.llm_fallback import ainvoke_with_fallback
from app.agent.text_utils import extract_json_object
from app.core.config import get_settings
from app.prompts import INTENT_GATE_GUARD
from app.prompts.fencing import new_nonce, wrap_data_block

logger = logging.getLogger(__name__)






_DOMAIN_LEXICON: tuple[str, ...] = (
    "项目A", "项目D", "区域甲", "区域乙", "区域丙", "建筑", "设施", "项目", "发现",
    "金属", "制品", "饰品", "材料", "物品", "文字", "区域", "层级", "专业",
    "藏品", "重点项目", "商城", "爵", "鼎", "卣", "尊",
)


_FACT_PATTERN = re.compile(r"\d+(?:\.\d+)?\s*(?:年|米|平方米|平方公里|处|座|件|类|种|个)")

_CITATION_PATTERN = re.compile(r"\[\d+\]")

_FACT_DENSITY_THRESHOLD = 2


_ENTITY_DENSITY_THRESHOLD = 3

_LENGTH_THRESHOLD = 80


@dataclass(frozen=True)
class GateMisrouteVerdict:
    misrouted: bool
    source: str
    reason: str


def scan_meta_answer_rules(question: str, answer_text: str) -> GateMisrouteVerdict:
    """确定性规则：非检索分支的答案是否呈现"本该检索"的特征。

    三条规则对应 0922 方案 D1 的 meta 出口扫描口径；规则命中即判可疑
    （规则层没有二次确认模型，命中即行动——误报最坏代价是多跑一轮有界检索，
    漏报代价是无证据编造，代价不对称）。
    """
    text = " ".join(str(answer_text or "").split())
    if not text:
        return GateMisrouteVerdict(misrouted=False, source="rules", reason="答案为空，规则层不判定")
    has_citation = bool(_CITATION_PATTERN.search(text))
    fact_hits = len(_FACT_PATTERN.findall(text))
    entity_hits = sum(1 for term in _DOMAIN_LEXICON if term in text)
    too_long = len(text) >= _LENGTH_THRESHOLD

    rule_fact = fact_hits >= _FACT_DENSITY_THRESHOLD and not has_citation

    rule_entity = entity_hits >= _ENTITY_DENSITY_THRESHOLD

    rule_length = too_long and fact_hits >= 1 and not has_citation
    if rule_fact or rule_entity or rule_length:
        reason = (
            f"rules hit: fact_density={fact_hits} entity_hits={entity_hits} "
            f"length={len(text)} has_citation={has_citation}"
        )
        return GateMisrouteVerdict(misrouted=True, source="rules", reason=reason)
    return GateMisrouteVerdict(misrouted=False, source="rules", reason="规则未命中")




_CHECK_PROMPT = """你在复核一个问答系统的路由决定。系统把下面这条用户问题判为「无需检索文档语料」，
并由非检索分支直接生成了回答。

你的任务只有一个：**判断回答这些句子是否需要检索文档语料（专业文献、报告）才能做到有据可答**。
- 如果这些问题涉及具体事实、数据、年代、发现信息、物品信息等需要文献支撑的内容，说明路由分错了，输出 misrouted=true。
- 如果这些问题是身份问答、寒暄、系统操作类对话，不查文献也能可靠回答，输出 misrouted=false。
- 你只看内容是否需要文献证据，不要重新给答案，不要解释路由该怎么改。
- 只输出 JSON：{"misrouted": true/false, "reason": "一句话理由"}"""



GATE_MISROUTE_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "misrouted": {"type": "boolean"},
        "reason": {"type": "string"},
    },
    "required": ["misrouted"],
}


async def _model_check(
    question: str,
    answer_text: str,
) -> GateMisrouteVerdict | None:
    """所有失败路径（超时/解析失败/字段缺失/异常）都返回 None——升级是重动作，宁漏检不误升。"""
    nonce = new_nonce()
    question_value = wrap_data_block("question", question, nonce)
    answer_value = wrap_data_block("answer", answer_text, nonce)
    response = await ainvoke_with_fallback(
        [
            SystemMessage(content=INTENT_GATE_GUARD.render()),
            HumanMessage(
                content=(
                    f"{_CHECK_PROMPT}\n\n"
                    f"{question_value}\n\n"
                    f"{answer_value}"
                )
            ),
        ],
        builder=get_langchain_llm,
        stage="gate_misroute",
        module=MODULE_INTENT_GATE,
        model=resolve_tier_model(TIER_SMALL),
        temperature=0.0,
        per_attempt_timeout=float(get_settings().gate_misroute_timeout_seconds),
        bind_json=("GateMisrouteDecision", GATE_MISROUTE_RESPONSE_SCHEMA),
    )
    parsed = extract_json_object(str(response.content))
    if not parsed:
        logger.info("gate misroute check: model output is not a JSON object, falling back to rules")
        return None
    misrouted = parsed.get("misrouted")
    if not isinstance(misrouted, bool):
        logger.info("gate misroute check: missing/invalid misrouted field, falling back to rules")
        return None
    reason = " ".join(str(parsed.get("reason") or "").split())[:200]
    return GateMisrouteVerdict(misrouted=misrouted, source="model", reason=reason or "model check")


async def run_gate_misroute_check(
    question: str,
    answer_text: str,
) -> GateMisrouteVerdict:
    """G-Check 模型主判，模型缺席时 R-Scan 规则兜底——二者**互斥不叠加**。

    每请求至多调用 1 次（调用点唯一：门控 no 分支、答案下发前）。任何意外
    异常都被隔离为"未发现错分"：本模块的最坏行为是漏检，绝不把异常变成
    主链路故障，也绝不把不确定变成误升级。
    """
    try:
        verdict = await _model_check(question, answer_text)
        if verdict is not None:
            return verdict
    except Exception:
        logger.debug("gate misroute check failed, falling back to rules", exc_info=True)
    return scan_meta_answer_rules(question, answer_text)
