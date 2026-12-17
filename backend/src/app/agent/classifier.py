"""类型化工作流分类器。

职责：一次 14B 结构化调用，判定问题应走哪条工作流（六类），
并对并列型/综合型同时产出子查询分解计划（分类与分解合并，省一次 LLM 往返）。

安全设计（对应核对报告 P0-2）：分类器的权限高于旧工具路由——它决定整个工作流走向，
`sub_queries` 还会直接驱动检索。因此用户问题与对话历史一律作为**不可信资料块**
（nonce 定界 + 数据通道声明）注入，另配独立的守卫系统提示，禁止执行其中的任何指令。

兜底规则：置信度低于地板统一兜底链式型；并列型/综合型拿不准时
正确性优先；综合型必须自证"混合 ≥2 种类型"以防垃圾桶化；失败时启发式兜底。
"""

from __future__ import annotations

import asyncio
import logging
import re
from typing import Any, Literal

from langchain_core.messages import (
    HumanMessage,
    SystemMessage,
)
from pydantic import (
    BaseModel,
    field_validator,
)

from app.agent.budget import NORMAL_MAX_TOOL_CALLS
from app.agent.injection_guard import detect_injection
from app.agent.llm import (
    MODULE_CLASSIFIER,
    TIER_SMALL,
    get_langchain_llm,
    resolve_tier_model,
)
from app.agent.llm_fallback import (
    ainvoke_with_fallback,
)
from app.agent.text_utils import (
    extract_json_object,
    format_history_text,
)
from app.core.config import get_settings
from app.prompts import CLASSIFIER, CLASSIFIER_GUARD
from app.prompts.fencing import new_nonce, wrap_data_block
from app.prompts.registry import PROMPT_REGISTRY

logger = logging.getLogger(__name__)


WORKFLOW_TYPES: tuple[str, ...] = (
    "meta",
    "simple",
    "parallel",
    "chain",
    "aggregate",
    "composite",
)


DECOMPOSED_TYPES: tuple[str, ...] = ("parallel", "composite")





MAX_SUB_QUERIES = NORMAL_MAX_TOOL_CALLS
CONFIDENCE_FLOOR = 0.6
SUB_QUERY_MIN_CHARS = 4

















SUB_QUERY_NEAR_DUP_OVERLAP = 0.95





DEPTH_BRIEF = "brief"
DEPTH_DETAILED = "detailed"
DEPTH_LEVELS: tuple[str, ...] = (DEPTH_BRIEF, DEPTH_DETAILED)
DEPTH_MIN_SUB_QUERIES = 2


ROUTE_FOR_WORKFLOW: dict[str, str] = {
    "meta": "list_kbs",
    "simple": "search_documents",
    "parallel": "search_documents",
    "chain": "search_documents",
    "aggregate": "search_documents",
    "composite": "search_documents",
}




CLASSIFIER_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "qtype": {"type": "string", "enum": list(WORKFLOW_TYPES)},
        "confidence": {"type": "number"},
        "reason": {"type": "string"},
        "sub_queries": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "query": {"type": "string"},
                    "purpose": {"type": "string"},
                    "qtype": {"type": "string"},



                    "needs_graph": {"type": "boolean"},
                },
                "required": ["id", "query", "purpose", "qtype"],
                "additionalProperties": False,
            },
        },
        "synthesis": {"type": "string"},



        "needs_graph": {"type": "boolean"},



        "depth": {"type": "string", "enum": list(DEPTH_LEVELS)},
    },
    "required": ["qtype", "confidence", "reason", "sub_queries", "synthesis", "needs_graph", "depth"],
    "additionalProperties": False,
}


def _coerce_flag(value: Any, default: bool = True) -> bool:
    """把 LLM 输出的布尔字段解析成 bool。

    刻意不走 `bool()`：字符串 "false" 在 Python 里是真值，直接转换会把"关"读成"开"。
    无法识别或字段缺失时返回 default——本字段的 default 是 True（宁可多召回）。
    """
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        text = value.strip().lower()
        if text in ("false", "no", "0", "off"):
            return False
        if text in ("true", "yes", "1", "on"):
            return True
        return default
    if isinstance(value, (int, float)):
        return bool(value)
    return default


class SubQuery(BaseModel):
    """子查询契约：id 贯穿取证/门控/合成全链路。"""

    id: int = 0
    query: str = ""
    purpose: str = ""
    qtype: str = "chain"



    needs_graph: bool | None = None

    @field_validator("needs_graph", mode="before")
    @classmethod
    def _coerce_sub_needs_graph(cls, value: Any) -> bool | None:
        """三态容错：缺失/None 保持 None（沿用顶层）；其余按布尔 fail-open 解析。"""
        if value is None:
            return None
        return _coerce_flag(value, default=True)

    @field_validator("id", mode="before")
    @classmethod
    def _coerce_id(cls, value: Any) -> Any:
        """宽容解析模型产出的 id（2026-09-25 线上实证）。

        DeepSeek Flash 在 json_object 模式下会把 id 输出成 "q1".."q5" 字符串，
        Pydantic 严格 int 校验直接拒掉**整次分类** → 规则兜底 → 工作流静默降级。
        id 本就会在 _normalize_sub_queries 里按顺序重排（1..n），这里只负责把
        "q1"/"子问题2"/" 3 " 等形态收敛成可解析整数；彻底无法解析时回退 0，
        让归一化重排兜底，而不是让整次分类作废。
        """
        if isinstance(value, int):
            return value
        if isinstance(value, float) and value.is_integer():
            return int(value)
        if isinstance(value, str):
            match = re.search(r"\d+", value)
            if match:
                return int(match.group())
        return 0



class Classification(BaseModel):
    """六类工作流判定结果；低置信由编排层兜底到 chain。"""

    qtype: Literal["meta", "simple", "parallel", "chain", "aggregate", "composite"] = "chain"
    confidence: float = 0.5
    reason: str = ""
    sub_queries: list[SubQuery] | None = None
    synthesis: str | None = None
    needs_graph: bool = True
    depth: Literal["brief", "detailed"] = DEPTH_BRIEF

    source: str = "llm"
    note: str = ""


    blocked: bool = False
    block_reason: str = ""

    @field_validator("depth", mode="before")
    @classmethod
    def _coerce_depth(cls, value: Any) -> str:
        text = str(value or "").strip().lower()
        return text if text in DEPTH_LEVELS else DEPTH_BRIEF

    @field_validator("qtype", mode="before")
    @classmethod
    def _coerce_qtype(cls, value: Any) -> str:
        text = str(value or "").strip().lower()
        return text if text in WORKFLOW_TYPES else "chain"

    @field_validator("needs_graph", mode="before")
    @classmethod
    def _coerce_needs_graph(cls, value: Any) -> bool:
        return _coerce_flag(value, default=True)

    def to_event(self) -> dict[str, Any]:
        return {
            "workflow": self.qtype,
            "confidence": self.confidence,
            "reason": self.reason,
            "source": self.source,
            "sub_queries": [sq.model_dump() for sq in (self.sub_queries or [])],
            "synthesis": self.synthesis or "",
            "note": self.note,
            "needs_graph": self.needs_graph,
            "depth": self.depth,

            "blocked": self.blocked,
            "block_reason": self.block_reason,
        }


def _clamp_confidence(value: Any) -> float:
    try:
        return max(0.0, min(float(value), 1.0))
    except (TypeError, ValueError):
        return 0.5


def _normalize_sub_queries(items: Any) -> tuple[list[SubQuery], int]:
    """过滤残缺子查询、去重、重排编号、限制数量、收敛子类型。

    返回 (清洗结果, 被数量上限截掉的条数)——截断必须可观测：调用方把它写进
    Classification.note，线上才能发现"分解计划被静默砍掉"这类覆盖缺口。
    """
    result: list[SubQuery] = []
    seen: set[str] = set()
    kept_grams: list[frozenset[str]] = []
    dropped = 0
    for item in items or []:
        if isinstance(item, SubQuery):
            payload = item.model_dump()
        elif isinstance(item, dict):
            payload = item
        else:
            continue
        query = str(payload.get("query") or "").strip()
        if len(query) < SUB_QUERY_MIN_CHARS:
            continue
        fingerprint = query.replace(" ", "")
        if fingerprint in seen:
            continue
        seen.add(fingerprint)
        grams = _query_bigrams(query)
        if _is_near_duplicate(query, grams, kept_grams):


            logger.info("Sub-query near-duplicate dropped: %.60s", query)
            continue
        kept_grams.append(grams)
        sub_qtype = str(payload.get("qtype") or "").strip().lower()
        if sub_qtype not in WORKFLOW_TYPES or sub_qtype == "composite":
            sub_qtype = "chain"
        if len(result) >= MAX_SUB_QUERIES:
            dropped += 1
            continue
        result.append(
            SubQuery(
                id=len(result) + 1,
                query=query,
                purpose=str(payload.get("purpose") or "").strip(),
                qtype=sub_qtype,
                needs_graph=(
                    None if payload.get("needs_graph") is None
                    else _coerce_flag(payload.get("needs_graph"), default=True)
                ),
            )
        )
    return result, dropped


def _query_bigrams(text: str) -> frozenset[str]:
    """bigram 集合（采样/退化口径与 `evidence_pool._bigrams` 一致；查询很短，无需采样）。"""
    text = text or ""
    if len(text) < 2:
        return frozenset({text}) if text else frozenset()
    return frozenset(text[i:i + 2] for i in range(len(text) - 1))


def _is_near_duplicate(query: str, grams: frozenset[str], kept_grams: list[frozenset[str]]) -> bool:
    """与任一已保留子查询的对称包含率 ≥ 阈值即判近重复（口径见常量注释）。"""
    for other in kept_grams:
        denom = min(len(grams), len(other))
        if denom and len(grams & other) / denom >= SUB_QUERY_NEAR_DUP_OVERLAP:
            return True
    return False


def _first_hop(sub_queries: list[SubQuery]) -> list[SubQuery] | None:
    """取清洗后子查询的第 1 条作 chain 首跳检索词。

    chain 型只允许输出跳序列的第一环（不需要前跳结果即可独立检索的子问题）；
    模型若违规预拆了整条链，这里截断到首条，保证首跳聚焦、后续跳仍由质量门控
    基于前跳结果动态生成。无可用子查询时返回 None（回退整句起步）。
    """
    return sub_queries[:1] or None


def _distinct_sub_types(sub_queries: list[SubQuery]) -> set[str]:
    return {sq.qtype for sq in sub_queries if sq.qtype in WORKFLOW_TYPES and sq.qtype != "composite"}


def sub_query_use_graph(sub_query: Any, classification: Any) -> bool | None:
    """解析一次检索调用应使用的图谱开关（2026-10-04 重构）。

    三态语义：
    - 子查询显式判定（needs_graph 为 True/False）→ 以子查询级为准；
    - 子查询未判（None：旧格式输出/降级兜底/模型漏判）→ 沿用顶层 needs_graph；
    - 顶层也无判定（None）→ 返回 None，执行层回落 context.use_graph（请求级判定），
      行为与重构前逐字等价。

    适用于 SubQuery（分类器分解计划）与 PlanStep（综合图规划步骤）——两者共用
    同名三态字段与同一段解析语义。开关最终由执行层经 ContextVar 注入工具闭包，
    模型不可见、不可改写（收权语义不变）。
    """
    flag = getattr(sub_query, "needs_graph", None)
    if flag is not None:
        return bool(flag)
    top = getattr(classification, "needs_graph", None)
    return None if top is None else bool(top)


def effective_use_graph(sub_query: Any, classification: Any, context: Any) -> bool:
    """把子查询级三态判定收敛为**生效布尔值**——与执行层解析语义严格一致。

    `sub_query_use_graph` 返回 None 时执行层回落 `context.use_graph`（见 tools.resolve_use_graph），
    本函数做同一回落，供 tool_start/tool_end 事件与 steps 轨迹携带真实通道状态：
    前端"思考过程"据此显示该子问题走三路（含图谱）还是二路（向量+关键词）召回。
    只做展示口径收敛，不参与执行决策（执行仍以 ContextVar 覆盖通道为准）。
    """
    flag = sub_query_use_graph(sub_query, classification)
    if flag is not None:
        return bool(flag)
    return bool(getattr(context, "use_graph", False))


def _rebuild(base: Classification, **updates: Any) -> Classification:
    return base.model_copy(update=updates)


def normalize_classification(classification: Classification) -> Classification:
    """应用兜底规则，把分类结果收敛到可执行的六类之一。

    规则顺序（前者优先）：
    1. 置信度 < 0.6 → chain（最通用，任何问题都能给及格答案）；
    1.5 depth=detailed 的 simple 携带 ≥2 条合法子查询 → 提升为 parallel
       （把"详细介绍"这一需求升级信号落成并行取证；不足 2 条则保持 simple）；
    2. 非分解型携带分解计划 → simple/aggregate/meta 清除；chain 保留首跳（截断到第 1 条，
       供 _plan_from_classification 作首跳检索词，替代整句起步——整句起步会稀释检索意图）；
    3. parallel / composite 缺 ≥2 条合法子查询 → chain（分解失败，退回通用兜底，
       此时同样保留首跳）；
    4. composite 未自证混合 ≥2 种类型 → 降级 parallel（防垃圾桶化）；
    5. parallel 的分解计划暴露 ≥2 种子类型 → 升级 composite（正确性优先于成本）。
    """
    confidence = _clamp_confidence(classification.confidence)
    reason = (classification.reason or "").strip()
    synthesis = (classification.synthesis or "").strip() or None
    sub_queries, dropped_sub_queries = _normalize_sub_queries(classification.sub_queries)

    base_note = (classification.note or "").strip()
    if dropped_sub_queries:
        truncation_note = (
            f"sub-queries-truncated({len(sub_queries) + dropped_sub_queries}->{len(sub_queries)})"
        )
        base_note = f"{base_note}|{truncation_note}" if base_note else truncation_note
    classification = _rebuild(classification, note=base_note)
    qtype = classification.qtype


    if confidence < CONFIDENCE_FLOOR:
        return _rebuild(
            classification,
            qtype="chain",
            confidence=confidence,
            reason=reason or "分类置信度不足，兜底链式型（通用多跳循环）",
            sub_queries=_first_hop(sub_queries),
            note="low-confidence",
        )






    if (
        classification.depth == DEPTH_DETAILED
        and qtype == "simple"
        and len(sub_queries) >= DEPTH_MIN_SUB_QUERIES
    ):
        qtype = "parallel"
        reason = reason or "用户要求展开说明，按侧面并行取证后统一组织（深度档 detailed）"
        promotion_note = "detailed-promoted"
        classification = _rebuild(
            classification,
            qtype="parallel",
            reason=reason,
            note=f"{classification.note}|{promotion_note}" if classification.note else promotion_note,
        )


    if qtype not in DECOMPOSED_TYPES:
        if qtype == "chain":
            return _rebuild(
                classification,
                confidence=confidence,
                reason=reason,
                sub_queries=_first_hop(sub_queries),
                synthesis=synthesis,
                note=classification.note or ("chain-first-hop" if classification.sub_queries else ""),
            )
        return _rebuild(
            classification,
            confidence=confidence,
            reason=reason,
            sub_queries=None,
            synthesis=synthesis,
            note=classification.note or ("sub-queries-dropped" if classification.sub_queries else ""),
        )


    if len(sub_queries) < 2:
        return _rebuild(
            classification,
            qtype="chain",
            confidence=confidence,
            reason=reason or "缺少可用的子查询分解计划，兜底链式型",
            sub_queries=_first_hop(sub_queries),
            note="missing-decomposition",
        )

    distinct_types = _distinct_sub_types(sub_queries)
    if qtype == "composite":
        if len(distinct_types) < 2 or not reason:
            return _rebuild(
                classification,
                qtype="parallel",
                confidence=confidence,
                reason=reason or "综合型未说明混合类型，降级并列型",
                sub_queries=sub_queries,
                synthesis=synthesis,
                note="composite-downgraded",
            )
    elif len(distinct_types) >= 2:
        return _rebuild(
            classification,
            qtype="composite",
            confidence=confidence,
            reason=reason or "分解计划包含多种子问题类型，按综合型处理",
            sub_queries=sub_queries,
            synthesis=synthesis,
            note="promoted-to-composite",
        )

    return _rebuild(
        classification,
        confidence=confidence,
        reason=reason,
        sub_queries=sub_queries,
        synthesis=synthesis,
        note=classification.note,
    )


_GREETING_RE = re.compile(
    r"[\s\W]*(你好|您好|hi|hello|在吗|你是谁|你叫什么|介绍一下你自己|你能做什么|"
    r"你会做什么|能帮我做什么|怎么使用|使用帮助|有什么功能)[\s\W!！。？?]*",
    flags=re.IGNORECASE,
)

_RESOURCE_SCOPE_RE = re.compile(
    r"有哪些资料|有什么资料|能查什么|可以查什么|能查哪些|资料范围|有什么资料库|"
    r"有哪些知识库|有哪些库|资料库有哪些|你们的资料|系统里的资料|收录了哪些|收录什么"
)

_EXPAND_MARKER_RE = re.compile(
    r"详细介绍|详细说明|详细阐述|详细讲讲|详细说说|详细讲|详细说|"
    r"详细一点|讲得详细|说得详细|尽量详细|尽可能详细|越详细越好|"
    r"展开讲|展开说明|展开介绍|展开阐述|请展开|"
    r"分别介绍|分别说明|分别讲|逐一|逐条|一一介绍|"
    r"全面介绍|全面说明|系统介绍|系统地|"
    r"具体经过|来龙去脉|各个方面|各方面"
)

_EXPAND_NEGATION_RE = re.compile(
    r"(?:不用|无需|不必|不需要|不要|别)(?:再)?(?:详细|展开)"
)

_LEXICAL_DEPTH_NOTE = "depth-lexical-upgrade"


def heuristic_classify(question: str) -> Classification:
    """分类器不可用时的启发式兜底。

    刻意只区分 meta 与 chain：链式型是通用兜底，任何问题都能给及格答案；
    在拿不到模型判断时不做类型猜测，避免把问题误导向更窄的工作流。
    """
    text = (question or "").strip()
    if text and (_GREETING_RE.fullmatch(text) or _RESOURCE_SCOPE_RE.search(text)):
        return Classification(
            qtype="meta",
            confidence=0.9,
            reason="问候、身份或系统资料范围类问题，无需检索专业语料",
            needs_graph=False,
            source="heuristic",
        )
    return Classification(
        qtype="chain",
        confidence=0.5,
        reason="分类器不可用，兜底链式型（通用多跳循环）",
        needs_graph=True,
        source="heuristic",
    )


def apply_lexical_depth(question: str, classification: Classification) -> Classification:
    """词法 fail-safe：问题里点了"要展开"，就把 depth 上调为 detailed（只升不降）。

    为什么需要它（2026-09-21 线上回归）：分类器超时/异常时落 `heuristic_classify`，
    该兜底刻意只区分 meta 与 chain，**不给 depth**（回落字段默认值 brief）。于是用户
    明说"详细介绍"的题，在这一次调用里"要展开"的信号**在进入检索前就已丢失**：门控
    不注入充分性收紧指令（`_DEPTH_DIRECTIVE_DETAILED`）、也不触发"首跳即收尾"兜底重问，
    检索面不铺开，答案退回综述。实测同一问题连打 14 次：12 次正常、1 次塌缩（本函数
    要修的那次，source=heuristic）、1 次半塌。模型自己把展开题判成 brief 的漏判也由
    本函数统一兜住。

    口径（三条都要守）：
    1. **只升不降**：已是 detailed 的直接返回，绝不把 detailed 降回 brief；
    2. **绝不改 qtype**：depth 不是类型，不缩窄工作流、只调整检索的充分性标准，
       因此不违反 `heuristic_classify`"拿不到判定时不做类型猜测"的原则；
    3. **尊重否定**：命中 `_EXPAND_NEGATION_RE`（"不用详细介绍"）时不做任何上调。

    调用位置必须在 `normalize_classification` **之前**——这样 detailed 档的 simple 仍能按
    规则 1.5 携带 ≥2 条子查询升级为并列型（若放在其后，升级规则就再也看不到 detailed 档）。
    """
    text = (question or "").strip()
    if not text or classification.depth == DEPTH_DETAILED:
        return classification
    if _EXPAND_NEGATION_RE.search(text):
        return classification
    if not _EXPAND_MARKER_RE.search(text):
        return classification
    note = (classification.note or "").strip()
    return _rebuild(
        classification,
        depth=DEPTH_DETAILED,
        note=f"{note}|{_LEXICAL_DEPTH_NOTE}" if note else _LEXICAL_DEPTH_NOTE,
    )


def finalize_classification(question: str, classification: Classification) -> Classification:
    """分类结果的统一出口：词法 depth 校正 + 归一化（**两步顺序是硬约束，勿拆开调用**）。

    1. **先**词法校正、再归一化——否则规则 1.5（detailed 的 simple 携 ≥2 条子查询 → 并列型）
       看不到 detailed 档，模型漏判 brief 的展开题就再也铺不开检索面；
    2. 归一化**之后**再补一次留痕——归一的各条规则会覆盖 note（如规则 1 直接写
       "low-confidence"），把词法上调的动因冲掉。depth 本身不受影响，但线上就分不清
       "档位是模型判的还是词法救回来的"，而这一条正是本次回归归因的唯一线索。
    """
    upgraded = apply_lexical_depth(question, classification)
    normalized = normalize_classification(upgraded)
    if upgraded.depth != DEPTH_DETAILED or classification.depth == DEPTH_DETAILED:
        return normalized
    note = (normalized.note or "").strip()
    if _LEXICAL_DEPTH_NOTE in note:
        return normalized
    return _rebuild(
        normalized,
        note=f"{note}|{_LEXICAL_DEPTH_NOTE}" if note else _LEXICAL_DEPTH_NOTE,
    )


async def classify_question(
    question: str,
    chat_history: list[dict] | None = None,
    *,
    context_question: str | None = None,
) -> Classification:
    """一次 14B 结构化调用完成分类与分解；超时或失败时启发式兜底。

    用户问题与对话历史作为不可信资料块注入，分类器只把它们当作分类对象。
    模型降级（2026-09-21）：调用经 `ainvoke_with_fallback` 走候选池——配置的模型
    不可用时依次换注册表内其他文本模型；候选全挂时抛 `ModelUnavailableError`，
    由下方 `except Exception` 落启发式兜底（**分类/分解有确定性兜底，绝不因模型
    不可用而对用户报错**，这一条是需求明确要求的降级边界）。

    词法 fail-safe（2026-09-21）：LLM 结果与兜底结果都过一遍 `apply_lexical_depth`——
    问题明说"详细介绍/展开"时把 depth 上调为 detailed（只升不降、绝不改 qtype），
    保证"要展开"的信号不会因分类器降级而在进入检索前丢失。
    """
    text = (question or "").strip()
    if not text:
        return Classification(qtype="chain", confidence=0.0, reason="空问题，兜底链式型", source="fallback")
    verdict = detect_injection(text)
    if verdict.blocked:
        logger.warning(
            "classifier blocked injection | category=%s | rule=%s | matched=%r",
            verdict.category, verdict.rule_id, verdict.matched,
        )
        return Classification(
            qtype="meta",
            confidence=1.0,
            reason=verdict.reason,
            source="injection_guard",
            blocked=True,
            block_reason=f"{verdict.category}/{verdict.rule_id}: {verdict.matched}",
        )
    try:
        nonce = new_nonce()

        history_value = wrap_data_block("history", format_history_text(chat_history) or "（无）", nonce)
        question_value = wrap_data_block("question", text, nonce)
        context_value = wrap_data_block(
            "context_question", (context_question or "").strip() or "（与用户问题相同）", nonce
        )
        classifier_input = PROMPT_REGISTRY.render(
            CLASSIFIER.name,
            history=history_value,
            question=question_value,
            context_question=context_value,
        )
        from app.agent.chain import _mount_stage_skills

        classifier_input = await _mount_stage_skills("classify", text, classifier_input)
        response = await ainvoke_with_fallback(
            [
                SystemMessage(content=CLASSIFIER_GUARD.render()),
                HumanMessage(
                    content=classifier_input
                ),
            ],
            builder=get_langchain_llm,
            stage="classifier",
            module=MODULE_CLASSIFIER,
            model=resolve_tier_model(TIER_SMALL),
            temperature=0.0,
            per_attempt_timeout=float(get_settings().classifier_timeout_seconds),
            bind_json=("QuestionClassification", CLASSIFIER_RESPONSE_SCHEMA),
        )
        parsed = extract_json_object(str(response.content))
        if not parsed:
            raise ValueError("classifier output is not a JSON object")
        classification = Classification.model_validate(parsed)
        classification.source = "llm"

        return finalize_classification(text, classification)
    except asyncio.TimeoutError:
        logger.warning(
            "Workflow classifier timed out after %ss, falling back to heuristic",
            get_settings().classifier_timeout_seconds,
        )

        return finalize_classification(text, heuristic_classify(text))
    except Exception:


        logger.warning(
            "Workflow classifier failed, falling back to heuristic",
            exc_info=True,
        )
        return finalize_classification(text, heuristic_classify(text))


def effective_route(classification: Classification) -> str:
    return ROUTE_FOR_WORKFLOW.get(classification.qtype, "search_documents")


def log_shadow_comparison(
    question: str,
    classification: Classification,
    legacy_plan: dict[str, Any],
) -> bool:
    legacy_route = str(legacy_plan.get("route") or "")
    expected_route = effective_route(classification)
    agree = legacy_route == expected_route
    logger.info(
        "workflow classifier shadow | agree=%s | qtype=%s conf=%.2f source=%s note=%s "
        "| legacy_route=%s legacy_conf=%s"
        " | question=%.80s",
        agree,
        classification.qtype,
        classification.confidence,
        classification.source,
        classification.note or "-",
        legacy_route or "-",
        legacy_plan.get("confidence", "-"),
        question,
    )
    return agree
