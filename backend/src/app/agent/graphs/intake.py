"""入口主图（intake graph）：LangGraph 化「指代补全 → 意图门控 → 混合意图确认 → 检索路由 → 检索改写」。

与 `chain._run_agent_workflow` 入口段（A–E 五段）的关系：

- **对外契约完全一致**：同构的 async 生成器（事件流形状、事件**次序**、条件事件
  「不满足即不发」的语义逐条保持），因此 chain 可整段替换入口段，SSE 契约不变。
- **节点复用既有实现**（不改其内部逻辑）：`_resolve_context_question` / `run_intent_gate` /
  `classify_question` + `_plan_from_classification` + `_plan_tool_intent` / `resolve_tool_budget` /
  `_needs_context_rewrite` + `_rewrite_query` / `_stream_meta_branch` / `_finish_meta_only`。

图结构（阶段 1：无确认节点；阶段 2 在 `mixed` 分支上插入 `confirm`/`resplit`）::

    START → resolve → gate
      gate ─(no)────────→ meta_branch ──→ meta_finish → END     # 纯非检索：请求就此结束
      gate ─(yes)───────→ route → budget → rewrite → END        # 交给下游（工具循环 /）
      gate ─(mixed)─────→ [confirm→] meta_branch → route → budget → rewrite → END

两条实现纪律（写错即静默改变行为）：

1. **禁止图级统一 try/except**——四条 LLM 节点的失败兜底值各不相同
   （`resolve`→原问题、`gate`→整条 yes、`classify`→heuristic chain、`rewrite`→原 query），
   统一兜底等于把某个节点该有的兜底值替换成另一个。异常一律在各节点**内部**消化。
2. **条件边写在边函数里**，不塞进节点（沿用 约定）。

事件出口： 聚合图只需 `stream_mode="custom"`；入口图**必须**同时消费
`values` 流——`interrupt` 不出现在 custom 流，而是以 `values` 流的
`{'__interrupt__': (Interrupt(...),)}` 出现（实测结论 F1）。

依赖方向：与 workflows/intent_gate 相同——顶层 `import chain as chain_mod` 并用属性访问
（运行期查找，monkeypatch 才生效）；chain 在函数内延迟 import 本模块，避免模块级循环依赖。
"""

from __future__ import annotations

import asyncio
import logging
import operator
from collections.abc import AsyncGenerator
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph

from app.agent import chain as chain_mod
from app.agent.graphs import hitl
from app.agent.graphs._common import emit_event, record_event

logger = logging.getLogger(__name__)



RESPLIT_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "retrieval": {"type": "array", "items": {"type": "string"}},
        "non_retrieval": {"type": "array", "items": {"type": "string"}},
        "confidence": {"type": "number"},
        "reason": {"type": "string"},
    },
    "required": ["retrieval", "non_retrieval", "confidence", "reason"],
    "additionalProperties": False,
}


_DECISION_NO = "no"
_DECISION_MIXED = "mixed"


class IntakeGraphState(TypedDict, total=False):
    """入口图状态。

    `context` 是**引用型**输入：节点直接就地写 `use_graph` 等字段，
    因此 chain 消费完事件流后无需再做拷贝（与聚合图 `ws` 的处理方式一致）。
    `events` 既用于单测断言次序（`ainvoke` 场景没有流式写入器），
    也作为 `_emit` 的兜底记录。
    """


    message: str
    context: Any
    chat_history: list[dict] | None
    memories: list[str]

    resolved_question: str
    clause_display: dict[str, str]

    gate_result: Any
    gate_active: bool

    confirm_enabled: bool
    confirm_token: str
    confirm_session_id: str
    confirm_answer: str
    confirm_round: int
    confirm_action: str
    force_retrieve_all: bool

    rejected: bool

    meta_branch: dict[str, Any]
    meta_evidence: list[str]
    meta_citations: list[dict]
    meta_evidence_ids: set[str]
    meta_context_text: str
    finished: bool

    workflow_mode: str
    classification: Any
    plan: dict[str, Any]
    workflow: str

    budget: Any
    rewrite: dict[str, Any] | None
    retrieval_query: str

    synthesis_question: str
    synthesis_resolved: str | None

    events: Annotated[list[dict[str, Any]], operator.add]







def _emit(event: dict[str, Any]) -> None:
    emit_event(event, source="Intake")


def _rec(events: list[dict[str, Any]], event: dict[str, Any]) -> dict[str, Any]:
    return record_event(events, event, source="Intake")







async def _resolve_node(state: IntakeGraphState) -> dict[str, Any]:
    """合成用指代补全 + 逐子句消解；失败/超时回原问题（兜底值 = 原问题，永不破坏意图）。"""
    message = state["message"]



    if chain_mod.detect_injection(message).blocked:
        logger.warning("intake graph: injection blocked before resolve | %r", message[:120])
        return {"rejected": True, "resolved_question": message, "events": []}
    resolved_question, resolved_clauses = await chain_mod._resolve_context_bundle(
        message,
        state.get("chat_history"),
        state["context"].session_summary,
    )
    clause_display: dict[str, str] = {}
    if resolved_clauses:
        from app.agent.intent_gate import split_clauses

        clause_display = dict(zip(split_clauses(message), resolved_clauses, strict=True))
    events: list[dict[str, Any]] = []
    if chain_mod._resolution_meaningfully_changed(message, resolved_question):
        _rec(events, {"type": "context_resolve", "resolved_question": resolved_question, "original": message})
    elif resolved_question != message:
        logger.debug("context resolve cosmetic-only rewrite suppressed: %r -> %r", message, resolved_question)
    return {"resolved_question": resolved_question, "clause_display": clause_display, "events": events}







async def _gate_node(state: IntakeGraphState) -> dict[str, Any]:
    """门控主判 + 规则兜底；`off` 档整段跳过（不调模型、不发事件）。

    兜底值 = 整条按 yes（多查不漏查）。`run_intent_gate` 内部已做异常隔离，
    本节点不再补 try/except（重复兜底会掩盖真实失败率）。
    """
    gate_mode = chain_mod._intent_gate_mode()
    events: list[dict[str, Any]] = []
    gate_result = None
    if state.get("force_retrieve_all"):
        gate_result = hitl.whole_yes_result(
            state["message"],
            reason="确认挂起态已丢失，按 fail-open 整条检索继续作答",
            source="state-lost-fallback",
        )
        _rec(events, {"type": "intent_gate", **gate_result.to_event()})
    elif gate_mode != "off":
        from app.agent.intent_gate import run_intent_gate





        _rec(events, {"type": "tool_start", "tool": "intent_gate", "input": {}})
        gate_result = await run_intent_gate(
            state["message"], state["resolved_question"], state.get("chat_history"), state["context"]
        )
        gate_event = {"type": "intent_gate", **gate_result.to_event()}
        clause_display = state.get("clause_display")
        if clause_display:
            gate_event["clause_display"] = clause_display
        _rec(events, gate_event)
        if gate_result.blocked:

            logger.warning("intake graph: injection blocked at gate | %s", gate_result.block_reason)
            return {"gate_result": gate_result, "gate_active": False, "rejected": True, "events": events}
    gate_active = (
        gate_mode == "active" and chain_mod._workflow_mode() == "active" and gate_result is not None
    )
    return {"gate_result": gate_result, "gate_active": gate_active, "events": events}











async def _confirm_node(state: IntakeGraphState) -> dict[str, Any]:
    """纯挂起节点：`interrupt(确认负载)`。

    **`interrupt()` 之前必须零副作用**（实测 F2：恢复时挂起节点会被重放，
    挂起节点每轮被调用两次）——不得发事件、不得计数、不得写库，
    否则用户会看到重复事件、计数会翻倍。
    """
    from langgraph.types import interrupt

    settings = chain_mod.get_settings()
    payload = hitl.build_confirm_event(
        state["gate_result"],
        round_index=int(state.get("confirm_round") or 0),
        timeout_seconds=int(getattr(settings, "intent_confirm_timeout_seconds", 20) or 20),
        confirm_token=str(state.get("confirm_token") or ""),
        session_id=str(state.get("confirm_session_id") or ""),
        clause_display=state.get("clause_display"),
    )
    answer = interrupt(payload)
    return {"confirm_answer": hitl.normalize_confirm_answer(answer)}


def _confirm_action_for(state: IntakeGraphState) -> str:
    """`confirm_answer` + 轮次 → 动作标签（accepted / timeout / resplit / fallback）。"""
    answer = str(state.get("confirm_answer") or hitl.ANSWER_TIMEOUT)
    if answer == hitl.ANSWER_YES:
        return "accepted"
    if answer == hitl.ANSWER_TIMEOUT:
        return "timeout"
    if int(state.get("confirm_round") or 0) >= hitl.MAX_RESPLIT_ROUNDS:
        return "fallback"
    return "resplit"


async def _confirm_resolved_node(state: IntakeGraphState) -> dict[str, Any]:
    """记录并外发"用户回应已收敛"这一事实（供 retrieval_trace 留档）。

    单独成一个节点而不是塞进边函数：边函数可能被多次求值，**不得有副作用**。
    本节点不在挂起链路上（不含 `interrupt()`），因此每轮只执行一次，不会重复外发。
    """
    action = _confirm_action_for(state)
    events: list[dict[str, Any]] = []
    updates: dict[str, Any] = {"confirm_action": action}
    convergence = ""
    if action == "timeout":
        settings = chain_mod.get_settings()
        convergence = str(
            getattr(settings, "intent_confirm_timeout_action", "keep_gate_decision") or "keep_gate_decision"
        ).strip().lower()
        if convergence == hitl.EXHAUSTED_RETRIEVE_ALL:

            updates["gate_result"] = hitl.whole_yes_result(
                state["message"],
                reason="确认超时且配置为整条检索，按 fail-open 继续作答",
                source="timeout-fallback",
            )
    _rec(
        events,
        {
            "type": "intent_confirm",
            "stage": "resolved",
            "action": action,
            "round": int(state.get("confirm_round") or 0),
            "answer": str(state.get("confirm_answer") or ""),
            "convergence": convergence,
            "confirm_token": str(state.get("confirm_token") or ""),
        },
    )
    updates["events"] = events
    return updates


async def _call_resplit_model(
    message: str,
    previous: Any,
    round_index: int,
    chat_history: list[dict] | None,
    *,
    resolved_question: str | None = None,
) -> tuple[list[str], list[str]] | None:
    """按配置层级（默认 large）跑一次结构化重拆；任何失败一律返回 None。

    提示词固定注入四样增量信息（偏离 1）：上一次分组、用户已否决、本轮必须不同、
    以及与首次分组**同一份**补全句资料块（否则重拆在含"它/该"的裸原句上作答，
    判定质量系统性低于首次分组——2026-09-20 补齐）。
    缺任何一条，重拆就是"在同一分布里重采样"，三次重试的期望收益极低。
    """
    from app.agent import llm as llm_mod
    from app.agent.intent_gate import clause_catalog
    from app.agent.text_utils import extract_json_object
    from app.prompts import INTENT_GATE_GUARD, INTENT_RESPLIT
    from app.prompts.fencing import new_nonce, wrap_data_block
    from app.prompts.registry import PROMPT_REGISTRY

    settings = chain_mod.get_settings()
    try:
        tier = str(getattr(settings, "intent_confirm_resplit_tier", "large") or "large").strip().lower()
        tier_name = llm_mod.TIER_LARGE if tier == "large" else llm_mod.TIER_SMALL
        model = llm_mod.resolve_tier_model(tier_name)
        base = chain_mod.get_langchain_llm(temperature=0.0, model=model, module=llm_mod.MODULE_INTENT_GATE)
        llm = llm_mod.bind_structured_json(
            base, schema_name="IntentResplit", schema=RESPLIT_RESPONSE_SCHEMA
        )
        nonce = new_nonce()
        history_value = wrap_data_block("history", chain_mod._history_text(chat_history) or "（无）", nonce)
        question_value = wrap_data_block("question", message, nonce)
        clauses_value = wrap_data_block("clauses", clause_catalog(message), nonce)
        previous_value = wrap_data_block(
            "previous_split", hitl.resplit_constraint_text(previous, message, round_index), nonce
        )
        resolved_value = wrap_data_block(
            "resolved_question", (resolved_question or message).strip() or message, nonce
        )
        from langchain_core.messages import HumanMessage, SystemMessage

        response = await asyncio.wait_for(
            llm.ainvoke(
                [
                    SystemMessage(content=INTENT_GATE_GUARD.render()),
                    HumanMessage(
                        content=PROMPT_REGISTRY.render(
                            INTENT_RESPLIT.name,
                            previous_split=previous_value,
                            history=history_value,
                            clauses=clauses_value,
                            question=question_value,
                            resolved_question=resolved_value,
                        )
                    ),
                ]
            ),
            timeout=float(getattr(settings, "intent_gate_timeout_seconds", 15) or 15),
        )
        payload = extract_json_object(str(response.content))
        return hitl.parse_resplit_payload(payload, message, previous=previous)
    except Exception:
        logger.debug("intent resplit failed; keeping previous grouping", exc_info=True)
        return None


async def _resplit_node(state: IntakeGraphState) -> dict[str, Any]:
    """大模型重拆，并把轮次计数写在这里。

    计数写在**本节点**（非挂起节点）而非 `confirm` 的返回值里：挂起节点会被重放，
    把 `+1` 写在那里会导致"最多重试 3 次"实测只跑 2 次（实测 F6）。
    """
    message = state["message"]
    previous = state.get("gate_result")
    round_index = int(state.get("confirm_round") or 0) + 1
    groups = await _call_resplit_model(
        message, previous, round_index, state.get("chat_history"),
        resolved_question=state.get("resolved_question"),
    )
    updates: dict[str, Any] = {"confirm_round": round_index}
    if groups is not None:
        retrieval, non_retrieval = groups
        updates["gate_result"] = hitl.result_from_groups(
            message,
            retrieval,
            non_retrieval,
            confidence=float(getattr(previous, "confidence", 0.0) or 0.0),
            reason=f"用户否决后第 {round_index} 次重拆（已通过白名单回填与覆盖校验）",
            source="user-resplit",
        )
    return updates


async def _confirm_fallback_node(state: IntakeGraphState) -> dict[str, Any]:
    """重试耗尽后的终态：默认 `retrieve_all`（整条按检索），备选 `reject_message`。

    默认值刻意取 fail-open 那个：用户输入的是合法问题，系统拆解失败不该由用户承担。
    `reject_message` 仅作为可配置备选保留（原需求话术）。
    """
    settings = chain_mod.get_settings()
    action = str(getattr(settings, "intent_confirm_exhausted_action", "retrieve_all") or "retrieve_all").strip().lower()
    events: list[dict[str, Any]] = []
    if action == hitl.EXHAUSTED_REJECT:
        _rec(events, {"type": "delta", "content": hitl.REJECT_MESSAGE})
        return {"finished": True, "confirm_action": "reject", "events": events}
    gate_result = hitl.whole_yes_result(
        state["message"],
        reason=f"确认重试已用尽 {hitl.MAX_RESPLIT_ROUNDS} 次，按 fail-open 整条检索继续作答",
    )
    return {"gate_result": gate_result, "confirm_action": "fallback", "events": events}










async def _meta_branch_node(state: IntakeGraphState) -> dict[str, Any]:
    """消费 `_stream_meta_branch`：工具事件透传，结果写入状态容器。

    混合题额外做「接管」：把分支证据/引用/可信 ID 提升到图状态。分支答案**一律**
    并入 `meta_context_text` 交合成器（2026-09-20 起，快路径不再中途直出 delta——
    用户口径：检索思考未完成时先显示对话组答案，观感是"没想完就抢答"）。
    **必须在 `route` 之前执行**（C2）：否决后的重拆不得建立在已执行的旧分组上，
    且 `synthesis_question` 要在路由前定型。
    """
    from app.agent.intent_gate import IntentGateResult

    gate_result: IntentGateResult = state["gate_result"]
    message = state["message"]
    context = state["context"]
    captured: dict[str, Any] = {}
    events: list[dict[str, Any]] = []
    async for event in chain_mod._stream_meta_branch(
        gate_result,
        message,
        context,
        state.get("chat_history"),
        captured,
        resolved_question=state.get("resolved_question"),
        memories=state.get("memories") or [],
    ):
        _rec(events, event)
    updates: dict[str, Any] = {"meta_branch": captured, "events": events}
    if gate_result.decision == _DECISION_MIXED:
        meta_evidence = list(captured.get("evidence") or [])
        meta_citations = list(captured.get("citations") or [])
        meta_evidence_ids = set(captured.get("evidence_ids") or [])
        meta_context_text = str(captured.get("answer_text") or "").strip()
        meta_context_text = chain_mod._strip_meta_leak_sentences(meta_context_text)
        if captured.get("finish_path") == "fast" and meta_context_text and not meta_evidence:




            meta_context_text = chain_mod._sanitize_meta_answer(meta_context_text, meta_evidence_ids)
        synthesis_question = "；".join(gate_result.retrieval_subqueries) or message
        updates.update(
            {
                "meta_evidence": meta_evidence,
                "meta_citations": meta_citations,
                "meta_evidence_ids": meta_evidence_ids,
                "meta_context_text": meta_context_text,
                "synthesis_question": synthesis_question,
                "synthesis_resolved": synthesis_question,
            }
        )
    return updates


async def _meta_finish_node(state: IntakeGraphState) -> dict[str, Any]:
    """两档收尾（快路径前缀拼接 / 合成路径统一收尾），产出后请求结束。"""
    events: list[dict[str, Any]] = []
    async for event in chain_mod._finish_meta_only(
        message=state["message"],
        context=state["context"],
        chat_history=state.get("chat_history"),
        memories=state.get("memories") or [],
        resolved_question=state.get("resolved_question") or state["message"],
        branch=state.get("meta_branch") or {},
    ):
        _rec(events, event)
    return {"finished": True, "events": events}


async def _reject_node(state: IntakeGraphState) -> dict[str, Any]:
    """注入命中后的统一拒答出口（零 LLM 调用）。

    直接复用 `chain._stream_rejection`——与手写入口**同一出口**，事件形状逐字一致：
    静态文案 + 快路径收尾，前端与落库无需任何改动（单一事实源，避免两处文案漂移）。
    """
    events: list[dict[str, Any]] = []
    async for event in chain_mod._stream_rejection(
        message=state["message"],
        context=state["context"],
        chat_history=state.get("chat_history"),
        memories=state.get("memories") or [],
        resolved_question=state.get("resolved_question") or state["message"],
    ):
        _rec(events, event)
    return {"finished": True, "events": events}







async def _route_node(state: IntakeGraphState) -> dict[str, Any]:
    """分类器路由（active）或 legacy 工具意图路由（shadow/legacy），产出 plan。

    **事件次序不可倒置**：`tool_start(planner)` 在 LLM 调用**之前**发出，
    随后才是 `plan`，最后是 `classification`。这条次序是前端渲染与
    `test_chat_api.py` 的既有断言，图化后必须逐字保持。
    """
    message = state["message"]
    resolved_question = state["resolved_question"]
    context = state["context"]
    chat_history = state.get("chat_history")
    gate_result = state.get("gate_result")
    gate_active = bool(state.get("gate_active"))
    events: list[dict[str, Any]] = []
    _rec(events, {"type": "tool_start", "tool": "planner", "input": {"query": message}})
    mode = chain_mod._workflow_mode()
    classification = None
    routing_question = resolved_question
    if gate_active and gate_result is not None and gate_result.decision == _DECISION_MIXED:
        routing_question = "；".join(gate_result.retrieval_subqueries) or resolved_question
    if mode != "legacy":




        classification = await chain_mod.classify_question(
            routing_question, chat_history, context_question=resolved_question
        )
        if classification.blocked:

            logger.warning("intake graph: injection blocked at classifier | %s", classification.block_reason)
            return {"workflow_mode": mode, "classification": classification, "rejected": True, "events": events}
    if mode == "active" and classification is not None:
        if gate_active and classification.qtype == "meta":
            classification = classification.model_copy(update={"qtype": "simple"})
        plan = chain_mod._plan_from_classification(classification, routing_question)
    else:
        plan = await chain_mod._plan_tool_intent(message, chat_history)
        if classification is not None:
            chain_mod.log_shadow_comparison(message, classification, plan)



    context.use_graph = (
        classification.needs_graph
        if mode == "active" and classification is not None
        else chain_mod.DEFAULT_USE_GRAPH
    )
    workflow = str(plan.get("workflow") or "chain")



    _rec(
        events,
        {
            "type": "plan",
            **plan,
            "classification": classification.to_event() if classification is not None else None,
        },
    )
    if classification is not None:
        _rec(
            events,
            {
                "type": "classification",
                **classification.to_event(),
                "mode": mode,
                "shadow": mode == "shadow",
            },
        )
    return {
        "workflow_mode": mode,
        "classification": classification,
        "plan": plan,
        "workflow": workflow,
        "events": events,
    }







async def _budget_node(state: IntakeGraphState) -> dict[str, Any]:
    """纯代码节点：按 (研究模式, 问题类型) 解析本次生效预算，仅涉研究模式时发事件。"""
    context = state["context"]
    classification = state.get("classification")
    workflow = state.get("workflow") or "chain"
    events: list[dict[str, Any]] = []
    budget = chain_mod.resolve_tool_budget(
        research=bool(context.research_mode),
        qtype=classification.qtype if classification is not None else workflow,
    )
    if context.research_mode or context.research_denied:
        _rec(
            events,
            {
                "type": "research_mode",
                "enabled": bool(context.research_mode),
                "denied": context.research_denied,
                "tier": budget.tier,
            },
        )
        _rec(events, {"type": "budget", **budget.as_dict()})
    return {"budget": budget, "events": events}







async def _rewrite_node(state: IntakeGraphState) -> dict[str, Any]:
    """召回优化改写（只服务检索）；失败回原 query（检索照常进行）。

    与手写实现（`_run_entry_legacy` 的 E 段）C5 同构：目的都是**提高召回率**，
    不是指代消解（消解归 A 段、自包含子查询归分类器）。

    门控是行为的一部分，不可省：`route in (direct, list_kbs)` 或 工作流时整段跳过；
    事件只在改写真正被采纳后成对发出（`tool_start` + `rewrite` 后置）——闸门未命中、
    no-op（改写前后无实质区别）、保真/置信度否决、调用失败一律静默沿用原词检索，
    前端不出现"改写"阶段（2026-09-20 语义修订：阶段显示 = 真实改写，防有始无终的空阶段）。
    """
    plan = state.get("plan") or {}
    workflow = state.get("workflow") or "chain"
    chat_history = state.get("chat_history")
    events: list[dict[str, Any]] = []
    rewrite: dict[str, Any] | None = None
    retrieval_query = str(plan.get("query") or "")

    if plan.get("route") not in ("direct", "list_kbs") and workflow not in chain_mod.PHASE_D_WORKFLOWS:
        recall_reason = chain_mod._recall_rewrite_reason(retrieval_query, chat_history)
        if recall_reason:
            logger.debug(
                "recall rewrite triggered (%s): %r", recall_reason, retrieval_query
            )
            rewrite = await chain_mod._rewrite_query(
                retrieval_query, chat_history, resolved_question=state.get("resolved_question")
            )
        if rewrite:
            _rec(
                events,
                {"type": "tool_start", "tool": "query_rewrite", "input": {"query": retrieval_query}},
            )
            retrieval_query = rewrite["rewritten_query"]
            _rec(
                events,
                {
                    "type": "rewrite",
                    "rewritten_query": rewrite["rewritten_query"],
                    "search_keywords": rewrite.get("search_keywords", []),
                },
            )
    return {"rewrite": rewrite, "retrieval_query": retrieval_query, "events": events}







def _route_after_resolve(state: IntakeGraphState) -> str:
    """注入在补全之前命中 → 直落拒答出口（绝不把载荷送进任何 LLM）。"""
    if state.get("rejected"):
        return "reject"
    return "gate"


def _route_after_gate(state: IntakeGraphState) -> str:
    """纯非检索直落分支；混合题在满足触发条件时落到确认，否则直接落分支；其余进检索路由。

    **触发条件必须在本边函数判定**：一旦进入 `confirm` 就已经挂起，
    此时再检查"客户端是否支持"为时已晚——旧客户端只会拿到一张无法回应的卡片。
    判定口径统一收敛在 `hitl.should_confirm`（单一事实源）：混合题 **且**
    （`split_uncertain` 为真 **或** 置信度低于阈值）。

    注意 `confidence_threshold` 已经不是唯一判据——实测模型自报置信度恒高于 0.9，
    单靠它会让确认永不触发（详见 `hitl.should_confirm` 的说明）。
    """
    if state.get("rejected"):
        return "reject"
    gate_result = state.get("gate_result")
    if not state.get("gate_active") or gate_result is None:
        return "route"
    if gate_result.decision == _DECISION_NO:
        return "meta_branch"
    if gate_result.decision == _DECISION_MIXED:
        settings = chain_mod.get_settings()
        should_ask = hitl.should_confirm(
            gate_result,
            confidence_threshold=float(getattr(settings, "intent_confirm_confidence_threshold", 0.75) or 0.75),
            gate_active=True,
            client_supported=bool(state.get("confirm_enabled")),
            mode=chain_mod._intent_confirm_mode(),
        )
        return "confirm" if should_ask else "meta_branch"
    return "route"


def _route_after_meta_branch(state: IntakeGraphState) -> str:
    """按终态分组分流：`no` 走向收尾并结束请求（`mixed` 与 `yes` 走向检索路径）。

    注意：确认阶段的重拆可能把分组改成 `yes`/`no`，因此这里读的是**当前**分组，
    而不是门控原始结论——否则"用户否决后整条都要检索"会被错误地赶去收尾。
    """
    gate_result = state.get("gate_result")
    if gate_result is not None and gate_result.decision == _DECISION_NO:
        return "meta_finish"
    return "route"


def _route_after_confirm(state: IntakeGraphState) -> str:
    """确认后的分流：接受/超时 → 跑非检索分支；否决 → 重拆（受上限约束）或兜底。"""
    action = str(state.get("confirm_action") or "accepted")
    if action == "resplit":
        return "resplit"
    if action == "fallback":
        return "confirm_fallback"
    return "meta_branch"


def _route_after_fallback(state: IntakeGraphState) -> str:
    """`reject_message` 档已产出终态文案 → 直接结束；默认档整条检索 → 进非检索分支。

    进 `meta_branch` 而非直接 `route`：`retrieve_all` 只是把检索组改成整句，
    非检索分支的存在与否由**新分组**决定（整句进检索组时非检索组为空，
    分支会以整句为待答文本兜底，与 既有行为一致）。
    """
    if state.get("finished"):
        return "end"
    return "meta_branch"


def _route_after_route(state: IntakeGraphState) -> str:
    """注入在分类器入口命中 → 直落拒答出口；否则照常进预算解析（行为不变）。"""
    if state.get("rejected"):
        return "reject"
    return "budget"







def build_intake_graph(checkpointer: Any = None):
    """装配入口图。

    `checkpointer` 只在启用确认（HITL）时传入——无挂起点时不需要检查点，
    不引入可省一份持久化开销。
    """
    graph = StateGraph(IntakeGraphState)
    graph.add_node("resolve", _resolve_node)
    graph.add_node("gate", _gate_node)
    graph.add_node("confirm", _confirm_node)
    graph.add_node("confirm_resolved", _confirm_resolved_node)
    graph.add_node("resplit", _resplit_node)
    graph.add_node("confirm_fallback", _confirm_fallback_node)
    graph.add_node("meta_branch", _meta_branch_node)
    graph.add_node("meta_finish", _meta_finish_node)
    graph.add_node("route", _route_node)
    graph.add_node("budget", _budget_node)
    graph.add_node("rewrite", _rewrite_node)
    graph.add_node("reject", _reject_node)

    graph.add_edge(START, "resolve")

    graph.add_conditional_edges(
        "resolve",
        _route_after_resolve,
        {"gate": "gate", "reject": "reject"},
    )
    graph.add_conditional_edges(
        "gate",
        _route_after_gate,
        {"meta_branch": "meta_branch", "route": "route", "confirm": "confirm", "reject": "reject"},
    )

    graph.add_edge("confirm", "confirm_resolved")
    graph.add_conditional_edges(
        "confirm_resolved",
        _route_after_confirm,
        {"meta_branch": "meta_branch", "resplit": "resplit", "confirm_fallback": "confirm_fallback"},
    )
    graph.add_edge("resplit", "confirm")
    graph.add_conditional_edges(
        "confirm_fallback",
        _route_after_fallback,
        {"meta_branch": "meta_branch", "end": END},
    )
    graph.add_conditional_edges(
        "meta_branch",
        _route_after_meta_branch,
        {"meta_finish": "meta_finish", "route": "route"},
    )
    graph.add_edge("meta_finish", END)

    graph.add_conditional_edges(
        "route",
        _route_after_route,
        {"budget": "budget", "reject": "reject"},
    )
    graph.add_edge("budget", "rewrite")
    graph.add_edge("rewrite", END)
    graph.add_edge("reject", END)
    return graph.compile(checkpointer=checkpointer)


def initial_intake_state(
    message: str,
    context: Any,
    chat_history: list[dict] | None,
    memories: list[str] | None = None,
    *,
    confirm_enabled: bool = False,
    confirm_token: str = "",
    confirm_session_id: str = "",
    force_retrieve_all: bool = False,
) -> IntakeGraphState:
    return {
        "message": message,
        "context": context,
        "chat_history": chat_history,
        "memories": list(memories or []),
        "resolved_question": message,
        "meta_branch": {},
        "meta_evidence": [],
        "meta_citations": [],
        "meta_evidence_ids": set(),
        "meta_context_text": "",
        "finished": False,
        "synthesis_question": message,
        "synthesis_resolved": None,
        "retrieval_query": "",
        "confirm_enabled": confirm_enabled,
        "confirm_token": confirm_token,
        "confirm_session_id": confirm_session_id,
        "confirm_answer": "",
        "confirm_round": 0,
        "confirm_action": "",
        "force_retrieve_all": force_retrieve_all,
        "events": [],
    }


async def run_intake_graph(
    graph_input: Any,
    *,
    graph: Any = None,
    config: dict[str, Any] | None = None,
) -> AsyncGenerator[Any, None]:
    """流式消费入口图。

    产出三类东西，分别用不同形态区分，避免调用方混淆：

    - **事件字典**（`{"type": ...}`）：来自 `custom` 流，原样转 SSE；
    - `("__interrupt__", payload)`：图在确认点挂起（实测 F1：中断只出现在 `values` 流，
      形态是 `{'__interrupt__': (Interrupt(...),)}`），`payload` 即确认负载；
    - `("__final_state__", state)`：最后一个 values 快照（挂起时为中断前的状态）。
    """
    app = graph or build_intake_graph()
    final_state: dict[str, Any] | None = None
    if config is not None:
        stream = app.astream(graph_input, config, stream_mode=["custom", "values"])
    else:
        stream = app.astream(graph_input, stream_mode=["custom", "values"])
    async for chunk in stream:
        mode, payload = chunk
        if mode == "custom":
            if isinstance(payload, dict) and "type" in payload:
                yield payload
            continue
        if isinstance(payload, dict) and "__interrupt__" in payload:
            interrupts = payload.get("__interrupt__") or ()
            value = getattr(interrupts[0], "value", None) if interrupts else None
            if isinstance(value, dict):
                yield {**value, "stage": "request"}
            yield ("__interrupt__", value)
            continue
        final_state = payload
    if final_state is not None:
        yield ("__final_state__", final_state)

