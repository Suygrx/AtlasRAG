"""路由错分第二类事前判定：小模型二分 + 规则校验双否决（2026-10-03 定案）。

定位
----
取代原「零命中→改式补检仍零命中→判定错分→升级综合型」行为证据链（已撤销）：
零命中不再参与错分判定，只保留 D2/D3 补救语义（route_error.py）。错分判定改为
**工作流执行前**的一次事前检查——错分则跳过原工作流直接综合型，省掉一轮注定
无效的取证。判定对象是「取证方式与问题语义的匹配度」，与门控层第一类检查
（gate_misroute.py，判"该不该检索"）分层互补。

双否决（与 gate_misroute 的互斥兜底**刻意不同**）
------------------------------------------------
小模型二分与规则校验**并行执行、各自独立拥有否决权**：任一判错分即升级
（OR 语义）。门控层是"模型主判 + 模型缺席才规则兜底"的互斥结构，因为那里的
问题是二值事实（要不要检索）；这里的判定对象是取证方式的语义匹配，规则层
（聚合词×并列管道错配）是高置信的确定性信号，模型层覆盖规则清单之外的错配
形态——两者互补而非兜底，故不互斥。

三条设计纪律（与 gate_misroute.py / route_error.py 同源）
--------------------------------------------------------
1. **任何异常不上抛**：检测是附加环节，最坏退化为"不升级"（fail-open 到原路由）；
2. **升级是重动作，宁漏检不误升**：模型输出不合法/检查失败只让模型一票失效，
   规则层照常（规则本身高精度、零成本）；规则误报的最坏代价是多跑一轮综合型，
   漏报代价是覆盖缺项静默漏答，代价不对称；
3. **次数上界写死**：每请求至多 1 次检查（调用点唯一：工作流分发前、原工作流
   执行前），composite 是兜底目标不判不改。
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






_AGGREGATION_PATTERN = re.compile(
    r"总共几|共几|一共几|有几座|有多少座|有几处|有多少处|有几件|有多少件"
    r"|几种类|有多少类|多少种"
    r"|最大|最小|最早|最晚|最长|最短|最多|最少"
    r"|排名|排序|之最|哪个最|哪一座最|哪一件最"
)




_RULE_TARGET_WORKFLOWS: frozenset[str] = frozenset({"parallel"})


@dataclass(frozen=True)
class WorkflowMisrouteVerdict:
    misrouted: bool
    source: str
    reason: str


def scan_workflow_misroute_rules(
    question: str,
    workflow: str,
    classification: Any,
) -> WorkflowMisrouteVerdict:
    """确定性规则：聚合语义问题是否被分到了没有聚合能力的并列管道。

    规则层没有二次确认模型，命中即行动——误报最坏代价是多跑一轮综合型
    （答案质量只升不降），漏报代价是覆盖缺项静默漏答，代价不对称。
    """
    if workflow not in _RULE_TARGET_WORKFLOWS:
        return WorkflowMisrouteVerdict(misrouted=False, source="rules", reason=f"工作流 {workflow} 不在规则校验范围")
    text = " ".join(str(question or "").split())
    if not text:
        return WorkflowMisrouteVerdict(misrouted=False, source="rules", reason="问题为空，规则层不判定")
    matched = _AGGREGATION_PATTERN.search(text)
    if not matched:
        return WorkflowMisrouteVerdict(misrouted=False, source="rules", reason="规则未命中")

    purpose_hint = ""
    for sq in getattr(classification, "sub_queries", None) or []:
        purpose = " ".join(str(getattr(sq, "purpose", "") or "").split())
        if _AGGREGATION_PATTERN.search(purpose):
            purpose_hint = purpose[:60]
            break
    reason = (
        f"聚合语义词「{matched.group(0)}」出现在并列型路由中"
        + (f"（子题 purpose 佐证：{purpose_hint}）" if purpose_hint else "")
    )
    return WorkflowMisrouteVerdict(misrouted=True, source="rules", reason=reason)




_CHECK_PROMPT = """你在复核一个问答系统的路由决定。系统已把下面的用户问题完成分类与子问题分解，
准备交给指定的工作流取证。

你的任务只有一个：**判断该工作流的取证方式能否覆盖问题的语义需求**。
- 问题的核心语义是"全集统计"（总共几/共几/有多少座）、"最值"（最大/最小/最早/最晚）
  或"排序"时，必须由能做全集聚合的管道处理；若被分到"并列型"（各子题独立检索、
  各自回答，没有全集聚合能力），说明路由分错了，输出 misrouted=true。
- 问题只是多个独立子问的并列（A 怎么样、B 怎么样，各自有答案即可）交给并列型、
  或其他"问题语义与管道能力匹配"的正常路由，输出 misrouted=false。
- 你只判断路由是否错配，不要重新分解问题，不要解释路由该怎么改。
- 只输出 JSON：{"misrouted": true/false, "reason": "一句话理由"}"""



_PIPELINE_CAPABILITIES = (
    "parallel：并列型——按子问题分解各自独立检索、各自作答，无全集聚合能力；"
    "aggregate：聚合型——全集收集 + 结构化抽取 + 确定性聚合（计数/最值/排序）；"
    "composite：综合型——按语义重新分组，每组选取证方式，答案级聚合。"
)



WORKFLOW_MISROUTE_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "misrouted": {"type": "boolean"},
        "reason": {"type": "string"},
    },
    "required": ["misrouted"],
}


def _render_plan_text(workflow: str, classification: Any) -> str:
    lines = [
        f"路由到的工作流：{workflow}",
        f"管道能力：{_PIPELINE_CAPABILITIES}",
        "子问题分解计划：",
    ]
    subs = getattr(classification, "sub_queries", None) or []
    if not subs:
        lines.append("（无显式子问题分解）")
        return "\n".join(lines)
    for sq in subs:
        query = " ".join(str(getattr(sq, "query", "") or "").split())
        purpose = " ".join(str(getattr(sq, "purpose", "") or "").split())
        lines.append(f"- 子问题 {getattr(sq, 'id', '?')}：{query}" + (f"（意图：{purpose}）" if purpose else ""))
    return "\n".join(lines)


async def _model_check(
    question: str,
    workflow: str,
    classification: Any,
) -> WorkflowMisrouteVerdict | None:
    """所有失败路径（超时/解析失败/字段缺失/异常）都返回 None——升级是重动作，宁漏检不误升。"""
    nonce = new_nonce()
    question_value = wrap_data_block("question", question, nonce)
    plan_value = wrap_data_block("route_plan", _render_plan_text(workflow, classification), nonce)
    response = await ainvoke_with_fallback(
        [
            SystemMessage(content=INTENT_GATE_GUARD.render()),
            HumanMessage(
                content=(
                    f"{_CHECK_PROMPT}\n\n"
                    f"管道能力速览：{_PIPELINE_CAPABILITIES}\n\n"
                    f"{question_value}\n\n"
                    f"{plan_value}"
                )
            ),
        ],
        builder=get_langchain_llm,
        stage="workflow_misroute",
        module=MODULE_INTENT_GATE,
        model=resolve_tier_model(TIER_SMALL),
        temperature=0.0,
        per_attempt_timeout=float(get_settings().workflow_misroute_timeout_seconds),
        bind_json=("WorkflowMisrouteDecision", WORKFLOW_MISROUTE_RESPONSE_SCHEMA),
    )
    parsed = extract_json_object(str(response.content))
    if not parsed:
        logger.info("workflow misroute check: model output is not a JSON object, model vote void")
        return None
    misrouted = parsed.get("misrouted")
    if not isinstance(misrouted, bool):
        logger.info("workflow misroute check: missing/invalid misrouted field, model vote void")
        return None
    reason = " ".join(str(parsed.get("reason") or "").split())[:200]
    return WorkflowMisrouteVerdict(misrouted=misrouted, source="model", reason=reason or "model check")


async def run_workflow_misroute_check(
    question: str,
    workflow: str,
    classification: Any,
) -> WorkflowMisrouteVerdict:
    """小模型二分 + 规则校验**并行双否决**：任一判错分即升级（OR 语义）。

    与 gate_misroute 的互斥兜底刻意不同：规则层在这里是独立的确定性否决票
    （聚合词×并列管道是高置信错配信号），不是模型的替身——模型失败只让
    模型一票失效，规则照常裁决。每请求至多调用 1 次（调用点唯一：工作流
    分发前、原工作流执行前）。任何意外异常都被隔离为"不升级"：本模块的
    最坏行为是漏检，绝不把异常变成主链路故障。
    """
    try:
        model_verdict: WorkflowMisrouteVerdict | None = None
        try:
            model_verdict = await _model_check(question, workflow, classification)
        except Exception:
            logger.debug("workflow misroute model check failed, model vote void", exc_info=True)
        rules_verdict = scan_workflow_misroute_rules(question, workflow, classification)

        if model_verdict is not None and model_verdict.misrouted:
            return model_verdict
        if rules_verdict.misrouted:
            return rules_verdict
        if model_verdict is not None:
            return model_verdict
        return rules_verdict
    except Exception:
        logger.debug("workflow misroute check failed entirely", exc_info=True)
        return WorkflowMisrouteVerdict(misrouted=False, source="rules", reason="检查异常，按未发现错分处理")
