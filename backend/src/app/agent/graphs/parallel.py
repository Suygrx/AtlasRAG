"""LangGraph 并列型工作流：确定性规划 + 分支执行。

与 `workflows.run_parallel_workflow` 的关系（对齐 `graphs/aggregate.py` /
`graphs/composite.py` 的先例）：

- **对外契约完全一致**：同构的 async 生成器（`WorkflowState → AsyncGenerator[event]`），
  首事件 `sub_queries` 与旧实现**逐字一致**；`tool_start` / `tool_end` /
  `sub_query_start` / `sub_query_end` / `aggregate_progress` / `budget_exhausted`
  事件形状不变，状态回写（evidence / citations / steps / evidence_ids /
  used_tool_calls / escalate_to_chain）逐项对齐，chain 的调度分支可原样替换
  执行器，前端零改动。
- **差异在规划**：规划节点把旧实现内联在执行体里的三类决策**前置并留痕**——
  聚合模式判定（证据级 / 答案级）、预算裁剪（超出额度的子查询可见地被跳过）、
  逃生门前置判定。全部是**确定性规则**，无模型调用。

为什么不做模型规划（与聚合图 / 综合图刻意区分）：
并列型的子问题相互独立、无依赖边，分解计划已由分类器在同一次结构化调用里给出
（合并调用，无额外成本）；模型再规划一遍只会重复分类器的产出并多烧一次调用。
真正的模型规划自由度（能力编排、依赖消解、replan）已由综合图承担——问题一旦
复杂到需要模型规划，分类器会把它归入 composite 而非 parallel。

图结构：

    START → plan ─┬─→ act_evidence → END   （证据级：检索层真并行）
                  ├─→ act_answer ───→ END   （答案级：逐子问题取证 + 子答案）
                  └─→ escalate ─────→ END   （预算已无可执行检索）

逃生门两条（复用既有 `escalate_to_chain` 协议，已取证据保留）：
预算已无可执行检索（plan 前置判定）/ 全部子问题检索零命中（执行后判定）。
缺分解计划的防御在 adapter 内完成（与旧实现同语义、同理由文本）。
"""

from __future__ import annotations

import asyncio
import logging
import operator
from collections.abc import AsyncGenerator
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph

from app.agent import chain as chain_mod
from app.agent.graphs._common import emit_event, make_escalate_node, record_event
from app.agent.classifier import (
    effective_use_graph,
    sub_query_use_graph,
)
from app.agent.workflows import (
    WorkflowState,
    _invoke_search,
    _search_with_hops,
    _synthesize_sub_answer,
    budget_exhausted,
)

logger = logging.getLogger(__name__)



GRAPH_RECURSION_LIMIT = 8







def plan_parallel(ws: WorkflowState) -> dict[str, Any]:
    """把分类器分解计划收敛成可执行形态（纯规则，无模型调用）。

    返回：
    - mode      证据级（全部子问题单跳可答）或答案级（任一子问题需要多跳）
    - sub_queries 分类器分解计划（原序）
    - planned   证据级：预算内可执行的子查询（答案级恒为全量，预算闸在取证原语内）
    - skipped   证据级：因预算被跳过的子查询数
    """
    sub_queries = list(ws.classification.sub_queries or [])
    mode = "answer" if any(sq.qtype == "chain" for sq in sub_queries) else "evidence"
    planned, skipped = sub_queries, 0
    if mode == "evidence":
        allowed = max(0, ws.budget.max_tool_calls - ws.used_tool_calls)
        if len(sub_queries) > allowed:
            planned, skipped = sub_queries[:allowed], len(sub_queries) - allowed
    return {"mode": mode, "sub_queries": sub_queries, "planned": planned, "skipped": skipped}







class ParallelGraphState(TypedDict, total=False):
    """`ws` 是**引用型**输入：节点直接就地累积 `WorkflowState`，chain 消费完
    生成器后无需再做状态拷贝（与聚合图/综合图同一约定）。"""

    ws: Any
    mode: str
    sub_queries: list[Any]
    planned: list[Any]
    skipped: int
    escalate: bool
    escalation_reason: str
    events: Annotated[list[dict[str, Any]], operator.add]


def _emit(event: dict[str, Any]) -> None:
    emit_event(event, source="Parallel")


def _rec(events: list[dict[str, Any]], event: dict[str, Any]) -> dict[str, Any]:
    return record_event(events, event, source="Parallel")







def _plan_node(state: ParallelGraphState) -> dict[str, Any]:
    """聚合模式判定 + 预算裁剪前置 + 规划留痕。无模型调用。"""
    ws: WorkflowState = state["ws"]
    plan = plan_parallel(ws)
    events: list[dict[str, Any]] = []
    _rec(events, {
        "type": "aggregate_progress",
        "stage": "plan",
        "source": "classifier",
        "mode": plan["mode"],
        "sub_queries": len(plan["sub_queries"]),
        "planned": len(plan["planned"]),
        "skipped": plan["skipped"],
        "sub_query_id": None,
    })
    ws.steps.append(
        {
            "tool": "parallel_plan",
            "input": {"question": ws.question},
            "plan": {
                "mode": plan["mode"],
                "sub_queries": [
                    {"id": sq.id, "query": sq.query, "qtype": sq.qtype, "purpose": sq.purpose,
                     "needs_graph": sq.needs_graph}
                    for sq in plan["sub_queries"]
                ],
                "planned": len(plan["planned"]),
                "skipped": plan["skipped"],
            },
        }
    )
    escalate = False
    escalation_reason = ""
    if not plan["planned"]:
        escalate, escalation_reason = True, "并列型工具调用预算已耗尽"
    elif plan["skipped"]:
        _rec(events, {
            "type": "budget_exhausted",
            "used": ws.used_tool_calls,
            "limit": ws.budget.max_tool_calls,
            "skipped": plan["skipped"],
        })
    return {
        "mode": plan["mode"],
        "sub_queries": plan["sub_queries"],
        "planned": plan["planned"],
        "skipped": plan["skipped"],
        "escalate": escalate,
        "escalation_reason": escalation_reason,
        "events": events,
    }


async def _act_evidence_node(state: ParallelGraphState) -> dict[str, Any]:
    """检索层真并行（`asyncio.gather`）+ 首跳零命中的子问题用原问题补一跳。

    事件次序与旧实现逐字一致：全部 tool_start → gather → 按序回填 tool_end → 补跳。
    """
    ws: WorkflowState = state["ws"]
    planned: list[Any] = list(state.get("planned") or [])
    events: list[dict[str, Any]] = []
    inputs: list[tuple[Any, dict[str, Any]]] = []
    for sq in planned:
        tool_input = chain_mod._sanitize_tool_input(
            "search_documents", {"query": sq.query, "top_k": chain_mod.DEFAULT_SEARCH_TOP_K}, sq.query
        )
        inputs.append((sq, tool_input))
        _rec(events, {"type": "tool_start", "tool": "search_documents", "input": tool_input, "sub_query_id": sq.id,
                      "use_graph": effective_use_graph(sq, ws.classification, ws.context)})
    results = await asyncio.gather(
        *[
            chain_mod._invoke_search_tool(
                ws.tools, tool_input, use_graph=sub_query_use_graph(sq, ws.classification)
            )
            for sq, tool_input in inputs
        ]
    )
    hit_total = 0
    zero_hit: list[tuple[Any, dict[str, Any]]] = []
    for (sq, tool_input), outcome in zip(inputs, results):
        output, payload, duration_ms = outcome["output"], outcome["payload"], outcome["duration_ms"]
        chain_mod._collect_payload_ids(payload, ws.evidence_ids)
        hit_count = chain_mod._hit_count_from_payload(payload)
        hit_total += hit_count or 0
        if isinstance(payload.get("citations"), list):
            ws.citations.extend(payload["citations"])
        graph_flag = effective_use_graph(sq, ws.classification, ws.context)
        ws.steps.append({
            "tool": "search_documents",
            "input": tool_input,
            "duration_ms": duration_ms,
            "hit_count": hit_count,
            "sub_query_id": sq.id,
            "use_graph": graph_flag,
            "summary": output[:2000],
        })
        ws.evidence.append(f"[子问题 {sq.id}｜{sq.query}]\n{output}")
        ws.used_tool_calls += 1
        if not hit_count:
            zero_hit.append((sq, tool_input))
        _rec(events, {
            "type": "tool_end",
            "tool": "search_documents",
            "input": tool_input,
            "duration_ms": duration_ms,
            "hit_count": hit_count,
            "use_graph": graph_flag,
            "summary": output[:300],
            "result": chain_mod._tool_result_summary("search_documents", payload),
            "sub_query_id": sq.id,
        })
    for sq, first_input in zero_hit:
        if budget_exhausted(ws):
            break
        fallback = ws.question.strip()
        if not fallback or fallback == str(first_input.get("query") or "").strip():
            continue
        async for event in _invoke_search(ws, query=fallback, sub_query_id=sq.id, hop=2, use_graph=sub_query_use_graph(sq, ws.classification)):
            if "__outcome__" in event:
                hit_total += event["__outcome__"].get("hit_count") or 0
            else:
                _rec(events, event)
    escalate = hit_total == 0
    return {
        "events": events,
        "escalate": escalate,
        "escalation_reason": "并列型全部子问题检索零命中" if escalate else "",
    }


async def _act_answer_node(state: ParallelGraphState) -> dict[str, Any]:
    """逐个子问题 ≤预算跳数取证 + 子答案（Ollama 单机下串行，避免显存争抢）。"""
    ws: WorkflowState = state["ws"]
    sub_queries: list[Any] = list(state.get("sub_queries") or [])
    events: list[dict[str, Any]] = []
    for sq in sub_queries:
        _rec(events, {"type": "sub_query_start", "id": sq.id, "query": sq.query, "qtype": sq.qtype})
        marker = len(ws.evidence)
        async for event in _search_with_hops(
            ws, query=sq.query, fallback_query=ws.question, sub_query_id=sq.id,
            max_hops=ws.budget.sub_query_max_hops,
            use_graph=sub_query_use_graph(sq, ws.classification),
        ):
            if "__hops__" not in event:
                _rec(events, event)
        sub_evidence = ws.evidence[marker:]


        _rec(events, {
            "type": "aggregate_progress",
            "stage": "sub-answer",
            "sub_query_id": sq.id,
        })
        sub_answer = await _synthesize_sub_answer(ws, sub_query_text=sq.query, evidence=sub_evidence)
        if sub_answer:
            ws.evidence.append(


                f"[子问题 {sq.id} 的子结论]（子问题：{sq.query}）\n{sub_answer}"
            )
        _rec(events, {
            "type": "sub_query_end",
            "id": sq.id,
            "hit_count": sum(step.get("hit_count") or 0 for step in ws.steps if step.get("sub_query_id") == sq.id),
            "answer": sub_answer,
        })
    all_zero = not any(step.get("hit_count") for step in ws.steps)
    return {
        "events": events,
        "escalate": all_zero,
        "escalation_reason": "并列型全部子问题检索零命中" if all_zero else "",
    }


_escalate_node = make_escalate_node(
    default_reason="并列型未取得可用证据",
)







def _route_after_plan(state: ParallelGraphState) -> str:
    if state.get("escalate"):
        return "escalate"
    return "act_answer" if state.get("mode") == "answer" else "act_evidence"


def _route_after_act(state: ParallelGraphState) -> str:
    return "escalate" if state.get("escalate") else "END"


def build_parallel_graph():
    graph = StateGraph(ParallelGraphState)
    graph.add_node("plan", _plan_node)
    graph.add_node("act_evidence", _act_evidence_node)
    graph.add_node("act_answer", _act_answer_node)
    graph.add_node("escalate", _escalate_node)

    graph.add_edge(START, "plan")
    graph.add_conditional_edges(
        "plan", _route_after_plan,
        {"act_evidence": "act_evidence", "act_answer": "act_answer", "escalate": "escalate"},
    )
    graph.add_conditional_edges("act_evidence", _route_after_act, {"escalate": "escalate", "END": END})
    graph.add_conditional_edges("act_answer", _route_after_act, {"escalate": "escalate", "END": END})
    graph.add_edge("escalate", END)
    return graph.compile()







def _initial_state(ws: WorkflowState) -> ParallelGraphState:
    return {"ws": ws, "events": []}


async def run_parallel_graph(
    state: WorkflowState,
    *,
    graph: Any = None,
) -> AsyncGenerator[dict[str, Any], None]:
    """LangGraph 版并列型工作流。

    事件形状与既有实现对齐，chain 的调度分支可原样替换执行器。
    逃生门与结果都写回传入的 `WorkflowState`（同一对象引用），chain 无需额外拷贝。
    """
    sub_queries = list(state.classification.sub_queries or [])
    if not sub_queries:
        state.escalate_to_chain = True
        state.escalation_reason = "并列型缺少可用的子查询分解计划"
        return
    answer_level = any(sq.qtype == "chain" for sq in sub_queries)
    mode = "answer" if answer_level else "evidence"
    yield {
        "type": "sub_queries",
        "workflow": "parallel",
        "mode": mode,
        "items": [
            {"id": sq.id, "query": sq.query, "qtype": sq.qtype, "purpose": sq.purpose,
             "needs_graph": sq.needs_graph}
            for sq in sub_queries
        ],
    }
    app = graph or build_parallel_graph()
    async for event in app.astream(
        _initial_state(state),
        config={"recursion_limit": GRAPH_RECURSION_LIMIT},
        stream_mode="custom",
    ):
        if isinstance(event, dict) and "type" in event:
            yield event
