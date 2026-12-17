"""LangGraph 聚合工作流：先规划、再行动。

与 `workflows.run_aggregate_workflow` 的关系：

- **对外契约完全一致**：同构的 async 生成器（`WorkflowState → AsyncGenerator[event]`），
  事件形状（`tool_start` / `tool_end` / `aggregate_progress` / `budget_exhausted`）与
  状态回写（`evidence` / `citations` / `steps` / `evidence_ids` / `used_tool_calls` /
  `escalate_to_chain`）逐项对齐，因此 chain 的调度分支可以原样替换执行器，SSE 契约不变。
- **差异在第一步**：先跑**规划节点**，把"该怎么聚合"落成 `AggregationPlan`
  （有序阶段 + 检索式 + 限制声明），再据此取证与归约——不再从 `synthesis`
  猜单一算子（两段需求会被折叠成一段，排序依据也从未真正被理解）。

图结构：

    START → plan → collect ─┬─→ extract ─┬─→ reduce → verify → END
                            │            │
                            └────────────┴─→ escalate ─────────→ END

三条逃生门（触发即交回链式型，已取证据保留）：
全集收集零命中 / 抽取失败率超过阈值 / 一条有效条目都没有。
"""

from __future__ import annotations

import asyncio
import logging
import operator
from collections.abc import AsyncGenerator
from typing import Annotated, Any, TypedDict

from langchain_core.messages import HumanMessage
from langgraph.graph import END, START, StateGraph

from app.agent import chain as chain_mod
from app.agent.aggregation import (
    AggregateRecord,
    AggregationPlan,
    PlanStage,
    aggregate_plan_records,
    build_aggregation_plan,
    criterion_is_qualitative,
    render_plan_text,
)
from app.agent.graphs._common import (
    emit_event,
    make_escalate_node,
    record_event,
    single_line as _single_line,
)
from app.agent.llm import MODULE_PLANNER, TIER_SMALL, bind_structured_json, get_langchain_llm, resolve_tier_model
from app.agent.text_utils import extract_json_object
from app.agent.workflows import (
    AGGREGATE_MAX_ROUNDS,
    EXTRACT_BATCH_SIZE,
    EXTRACT_FAILURE_CEILING,
    WorkflowState,
    _bare_query,
    _collect_chunks,
    _entity_only_query,
    _extract_batch,
    _map_items,
    budget_exhausted,
)
from app.prompts.agent import AGGREGATION_PLAN
from app.prompts.registry import PROMPT_REGISTRY

logger = logging.getLogger(__name__)

PLAN_OPS: tuple[str, ...] = ("count", "sort_desc", "sort_asc", "max", "min", "list")
RANKING_OPS: tuple[str, ...] = ("sort_desc", "sort_asc", "max", "min")
MAX_PLAN_STAGES = 3
MAX_PLAN_QUERIES = 6



AGGREGATION_PLAN_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "kind": {"type": "string", "enum": ["homogeneous", "heterogeneous"]},
        "universe": {"type": "string"},
        "stages": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "op": {"type": "string", "enum": list(PLAN_OPS)},
                    "criterion": {"type": "string"},
                    "criterion_kind": {
                        "type": "string", "enum": ["numeric", "qualitative", "unspecified"]
                    },
                    "top_n": {"type": "integer"},
                },
                "required": ["op", "criterion", "criterion_kind", "top_n"],
                "additionalProperties": False,
            },
        },
        "queries": {"type": "array", "items": {"type": "string"}},
        "notes": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["kind", "universe", "stages", "queries", "notes"],
    "additionalProperties": False,
}


class AggregateGraphState(TypedDict, total=False):
    """图状态。

    `ws` 与 `planner` 是**引用型**输入：节点直接就地累积 `WorkflowState`，
    因此 chain 消费完生成器后无需再做状态拷贝。
    `events` 既用于单测断言顺序（`ainvoke` 场景没有流式写入器），
    也作为 `_emit` 的兜底记录。
    """

    ws: Any
    planner: Any
    plan: AggregationPlan
    chunks: list[dict[str, Any]]
    records: list[AggregateRecord]
    result: Any
    verification: dict[str, Any]
    escalate: bool
    escalation_reason: str
    events: Annotated[list[dict[str, Any]], operator.add]







def _emit(event: dict[str, Any]) -> None:
    emit_event(event, source="Aggregate")


def _rec(events: list[dict[str, Any]], event: dict[str, Any]) -> dict[str, Any]:
    return record_event(events, event, source="Aggregate")







def _build_plan_llm():
    model = resolve_tier_model(TIER_SMALL)
    base = (
        get_langchain_llm(temperature=0.0, model=model, module=MODULE_PLANNER)
        if model
        else get_langchain_llm(temperature=0.0, module=MODULE_PLANNER)
    )
    return bind_structured_json(base, schema_name="AggregationPlan", schema=AGGREGATION_PLAN_SCHEMA)


def _sanitize_plan(payload: dict[str, Any], baseline: AggregationPlan) -> AggregationPlan | None:
    """把模型产出的计划收敛成可执行形态；任何不可用的产出都返回 None（回落规则版）。

    两条硬防线：
    1. **代码拥有最终否决权**——模型把"价值"这类主观依据填成 numeric 时，由
       `criterion_is_qualitative` 强制改判 qualitative，避免绕过"无数值不得排名"。
    2. **原问题必须回到检索式首位**，保证第 1 轮检索可复现。
    """
    raw_stages = payload.get("stages")
    if not isinstance(raw_stages, list) or not raw_stages:
        return None
    stages: list[PlanStage] = []
    for item in raw_stages[:MAX_PLAN_STAGES]:
        if not isinstance(item, dict):
            continue
        op = str(item.get("op") or "").strip()
        if op not in PLAN_OPS:
            continue
        criterion = _single_line(item.get("criterion"), 20)
        kind = str(item.get("criterion_kind") or "").strip()
        if kind != "qualitative" and criterion_is_qualitative(criterion):
            kind = "qualitative"
        if kind not in ("numeric", "qualitative", "unspecified"):
            kind = "unspecified"
        try:
            raw_top_n = int(item.get("top_n") or 0)
        except (TypeError, ValueError):
            raw_top_n = 0
        top_n = raw_top_n if 1 <= raw_top_n <= 50 else None
        if op == "count":
            criterion, kind, top_n = "", "unspecified", None
        stages.append(
            PlanStage(op=op, criterion=criterion, criterion_kind=kind, top_n=top_n, source="model")
        )
    if not stages:
        return None

    queries = [_single_line(q) for q in (payload.get("queries") or []) if _single_line(q)]
    queries = queries[:MAX_PLAN_QUERIES]
    if baseline.universe and baseline.universe not in queries:
        queries.insert(0, baseline.universe)
    if not queries:
        queries = list(baseline.queries)

    notes = [_single_line(n) for n in (payload.get("notes") or []) if _single_line(n)][:6]
    for stage in stages:
        if stage.blocked and not any(stage.criterion in note for note in notes):
            notes.append(
                f"排序依据「{stage.criterion}」属主观评价，片段中不存在可比较数值字段，"
                "不做排序，也不得给出名次。"
            )
    return AggregationPlan(
        kind="heterogeneous" if len(stages) >= 2 else "homogeneous",
        universe=baseline.universe,
        stages=tuple(stages),
        queries=tuple(queries),
        notes=tuple(notes),
        source="model",
    )


async def _plan_with_model(ws: WorkflowState, baseline: AggregationPlan) -> AggregationPlan | None:
    """跑一次 14B 结构化规划；超时/异常/不可用产出一律返回 None（回落规则版）。"""
    timeout = float(chain_mod.get_settings().classifier_timeout_seconds)
    synthesis = (getattr(ws.classification, "synthesis", None) or "").strip()
    try:
        llm = _build_plan_llm()
        response = await asyncio.wait_for(
            llm.ainvoke(
                [
                    HumanMessage(
                        content=PROMPT_REGISTRY.render(
                            AGGREGATION_PLAN.name,
                            question=ws.question,
                            synthesis=synthesis,
                        )
                    )
                ]
            ),
            timeout=timeout,
        )
        payload = extract_json_object(str(response.content))
        if not isinstance(payload, dict):
            return None
        return _sanitize_plan(payload, baseline)
    except Exception:
        logger.debug("Aggregation planning failed; falling back to rules", exc_info=True)
        return None


async def _default_planner(ws: WorkflowState, baseline: AggregationPlan) -> AggregationPlan:
    """模型优先、规则兜底：模型规划不可用时用 `build_aggregation_plan` 的确定性结果。"""
    return await _plan_with_model(ws, baseline) or baseline


async def _plan_node(state: AggregateGraphState) -> dict[str, Any]:
    """先规划、再行动——这一节点是本次重构的核心增量。"""
    ws: WorkflowState = state["ws"]
    baseline = build_aggregation_plan(
        ws.question,
        getattr(ws.classification, "synthesis", None),
        bare_query_fn=_bare_query,
    )
    planner = state.get("planner") or _default_planner
    plan = await planner(ws, baseline)
    if plan is None:
        plan = baseline
    ws.steps.append(
        {
            "tool": "aggregation_plan",
            "input": {"question": ws.question},
            "plan": {
                "kind": plan.kind,
                "source": plan.source,
                "stages": [
                    {"op": s.op, "criterion": s.criterion, "kind": s.criterion_kind, "top_n": s.top_n}
                    for s in plan.stages
                ],
                "queries": list(plan.queries),
                "notes": list(plan.notes),
            },
        }
    )
    events: list[dict[str, Any]] = []
    _rec(events, {
        "type": "aggregate_progress",
        "stage": "plan",
        "kind": plan.kind,
        "source": plan.source,
        "stages": len(plan.stages),
        "computable": plan.computable,
        "block_ranking": plan.block_ranking,
        "notes": list(plan.notes),
        "sub_query_id": None,
    })
    return {"plan": plan, "events": events}







async def _collect_node(state: AggregateGraphState) -> dict[str, Any]:
    """按**计划给出的检索式**分轮检索。"""
    ws: WorkflowState = state["ws"]
    plan: AggregationPlan = state["plan"]
    queries = list(plan.queries) or [ws.question]
    if ws.budget.aggregate_max_rounds > AGGREGATE_MAX_ROUNDS:
        entity_only = _entity_only_query(queries[-1], queries)
        if entity_only:
            queries.append(entity_only)

    events: list[dict[str, Any]] = []
    outputs: list[str] = []
    for round_index, query in enumerate(queries[: ws.budget.aggregate_max_rounds], start=1):
        if budget_exhausted(ws):
            _rec(events, {
                "type": "budget_exhausted",
                "used": ws.used_tool_calls,
                "limit": ws.budget.max_tool_calls,
                "sub_query_id": None,
            })
            break
        tool_input = chain_mod._sanitize_tool_input(
            "search_documents",
            {"query": query, "top_k": ws.budget.aggregate_top_k},
            query,
            top_k_max=ws.budget.aggregate_top_k,
        )
        _rec(events, {
            "type": "tool_start", "tool": "search_documents", "input": tool_input, "round": round_index,
            "use_graph": bool(getattr(ws.context, "use_graph", False)),
        })
        outcome = await chain_mod._invoke_agent_tool("search_documents", ws.tools, tool_input)
        output, payload, duration_ms = outcome["output"], outcome["payload"], outcome["duration_ms"]
        chain_mod._collect_payload_ids(payload, ws.evidence_ids)
        hit_count = chain_mod._hit_count_from_payload(payload)
        if isinstance(payload.get("citations"), list):
            ws.citations.extend(payload["citations"])
        ws.steps.append({
            "tool": "search_documents",
            "input": tool_input,
            "duration_ms": duration_ms,
            "hit_count": hit_count,
            "sub_query_id": None,
            "round": round_index,
            "use_graph": bool(getattr(ws.context, "use_graph", False)),
            "summary": output[:2000],
        })
        ws.evidence.append(f"[全集收集 第 {round_index} 轮｜{query}]\n{output}")
        ws.used_tool_calls += 1
        outputs.append(output)
        _rec(events, {
            "type": "tool_end",
            "tool": "search_documents",
            "input": tool_input,
            "duration_ms": duration_ms,
            "hit_count": hit_count,
            "use_graph": bool(getattr(ws.context, "use_graph", False)),
            "summary": output[:300],
            "result": chain_mod._tool_result_summary("search_documents", payload),
        })
        if not hit_count:
            break

    chunks = _collect_chunks(outputs, max_chunks=ws.budget.extract_max_chunks)
    _rec(events, {
        "type": "aggregate_progress",
        "stage": "collect",
        "rounds": len(outputs),
        "chunks": len(chunks),
        "planned_queries": len(queries),
        "sub_query_id": None,
    })
    if not chunks:
        return {
            "chunks": [], "escalate": True, "escalation_reason": "聚合型全集收集零命中",
            "events": events,
        }
    return {"chunks": chunks, "events": events}


async def _extract_node(state: AggregateGraphState) -> dict[str, Any]:
    """分批抽数值条目；抽取目标 = 全集描述 + 计划文本（含阶段与限制）。"""
    plan: AggregationPlan = state["plan"]
    chunks = state.get("chunks") or []
    target = "；".join(part for part in (plan.universe, render_plan_text(plan)) if part)
    timeout = float(chain_mod.get_settings().classifier_timeout_seconds)
    batches = [chunks[i:i + EXTRACT_BATCH_SIZE] for i in range(0, len(chunks), EXTRACT_BATCH_SIZE)]

    events: list[dict[str, Any]] = []
    records: list[AggregateRecord] = []
    failed_batches = 0
    for batch_index, batch in enumerate(batches, start=1):
        _rec(events, {
            "type": "aggregate_progress", "stage": "extract", "batch": batch_index,
            "batches": len(batches), "sub_query_id": None,
        })
        items = await _extract_batch(batch, target, timeout)
        if items is None:
            failed_batches += 1
            continue
        mapped, _invalid = _map_items(items, batch)
        records.extend(mapped)

    if batches:
        failure_rate = failed_batches / len(batches)
        if failure_rate > EXTRACT_FAILURE_CEILING:
            return {
                "records": [], "escalate": True,
                "escalation_reason": f"聚合型抽取失败率 {failure_rate:.0%} 超过 {EXTRACT_FAILURE_CEILING:.0%} 阈值",
                "events": events,
            }
    if not records:
        return {
            "records": [], "escalate": True,
            "escalation_reason": "聚合型未抽取到任何可用条目", "events": events,
        }
    return {"records": records, "events": events}







def _reduce_node(state: AggregateGraphState) -> dict[str, Any]:
    """按计划的阶段顺序执行归约。**无任何模型调用**——这是"LLM 不算数"的落点。"""
    ws: WorkflowState = state["ws"]
    plan: AggregationPlan = state["plan"]
    records = state.get("records") or []
    result = aggregate_plan_records(records, plan)
    lines = ["[聚合结果]", render_plan_text(plan), "", result.described, "", result.table]
    if result.warnings:
        lines.append("")
        lines.extend(f"限制：{warning}" for warning in result.warnings)
    if plan.notes:
        lines.extend(f"限制：{note}" for note in plan.notes)
    lines.append("")
    lines.append("引用出处：上述条目对应的原始片段见本对话的「全集收集」证据块。")
    ws.evidence.append("\n".join(lines))

    events: list[dict[str, Any]] = []
    _rec(events, {
        "type": "aggregate_progress",
        "stage": "aggregate",
        "op": result.op,
        "total": result.total,
        "groups": len(result.groups),
        "comparable": result.comparable,
        "warnings": result.warnings,
        "sub_query_id": None,
    })
    return {"result": result, "events": events}


def _anchors(result: Any) -> dict[str, Any]:
    if result is None:
        return {}
    return {"op": result.op, "total": result.total, "comparable": bool(result.comparable)}


def _verify_node(state: AggregateGraphState) -> dict[str, Any]:
    """合成前门校验：可比较性与覆盖。数值一致性需等答案正文，故标为待流式校验。

    V1 覆盖      —— 计划检索式是否都执行完、有没有零命中轮次
    V2 可比较性  —— 计划声明不可排序时，归约绝不能产出已排序分组（本次缺陷的硬闸）
    V3 数值一致性 —— 待合成阶段流式校验（此处只登记锚点）
    """
    ws: WorkflowState = state["ws"]
    plan: AggregationPlan = state["plan"]
    result = state.get("result")
    groups = list(getattr(result, "groups", []) or []) if result is not None else []
    ranked = [group for group in groups if group.sorted_by_value]
    checks: list[dict[str, Any]] = []

    if plan.block_ranking:
        ok = not ranked
        checks.append({
            "id": "V2", "name": "可比较性", "ok": ok,
            "detail": "计划含主观依据阶段；" + (
                "未产出任何排序名次" if ok else f"却产出了 {len(ranked)} 个已排序分组"
            ),
        })
    if result is not None and not result.comparable and any(s.op in RANKING_OPS for s in plan.stages):
        checks.append({
            "id": "V2b", "name": "无数值不出名次", "ok": not ranked,
            "detail": "排序阶段无可比数值，已改为罗列" if not ranked else "仍产出排序分组",
        })

    search_steps = [step for step in ws.steps if step.get("tool") == "search_documents"]
    zero_hits = [step for step in search_steps if not step.get("hit_count")]
    checks.append({
        "id": "V1", "name": "覆盖", "ok": not zero_hits,
        "detail": (
            f"计划检索式 {len(plan.queries)} 条，实际执行 {len(search_steps)} 轮，"
            f"零命中 {len(zero_hits)} 轮"
        ),
    })
    checks.append({
        "id": "V3", "name": "数值一致性", "ok": True, "deferred": True,
        "detail": "待合成阶段校验（锚点数字已登记）",
    })

    report = {
        "plan_kind": plan.kind,
        "block_ranking": plan.block_ranking,
        "checks": checks,
        "anchors": _anchors(result),
        "ok": all(check["ok"] for check in checks),
    }
    ws.steps.append({"tool": "aggregation_verify", "input": {}, "report": report})
    events: list[dict[str, Any]] = []
    _rec(events, {
        "type": "aggregate_progress",
        "stage": "verify",
        "ok": report["ok"],
        "checks": [{"id": c["id"], "name": c["name"], "ok": c["ok"]} for c in checks],
        "sub_query_id": None,
    })
    return {"verification": report, "events": events}


_escalate_node = make_escalate_node(
    default_reason="聚合型未取得可用证据",
)







def _route_after_collect(state: AggregateGraphState) -> str:
    return "escalate" if state.get("escalate") else "extract"


def _route_after_extract(state: AggregateGraphState) -> str:
    return "escalate" if state.get("escalate") else "reduce"


def build_aggregate_graph():
    graph = StateGraph(AggregateGraphState)
    graph.add_node("plan", _plan_node)
    graph.add_node("collect", _collect_node)
    graph.add_node("extract", _extract_node)
    graph.add_node("reduce", _reduce_node)
    graph.add_node("verify", _verify_node)
    graph.add_node("escalate", _escalate_node)

    graph.add_edge(START, "plan")
    graph.add_edge("plan", "collect")
    graph.add_conditional_edges("collect", _route_after_collect, {"extract": "extract", "escalate": "escalate"})
    graph.add_conditional_edges("extract", _route_after_extract, {"reduce": "reduce", "escalate": "escalate"})
    graph.add_edge("reduce", "verify")
    graph.add_edge("verify", END)
    graph.add_edge("escalate", END)
    return graph.compile()


def _initial_state(ws: WorkflowState, planner: Any) -> AggregateGraphState:
    return {"ws": ws, "planner": planner or _default_planner, "events": []}


async def run_aggregate_graph(
    state: WorkflowState,
    *,
    planner: Any = None,
    graph: Any = None,
) -> AsyncGenerator[dict[str, Any], None]:
    """LangGraph 版聚合工作流。

    事件形状与既有工作流对齐，chain 的调度分支可原样替换执行器。
    逃生门与结果都写回传入的 `WorkflowState`（同一对象引用），chain 无需额外拷贝。
    """
    yield {
        "type": "sub_queries",
        "workflow": "aggregate",
        "mode": "aggregate",
        "items": [],
        "synthesis": getattr(state.classification, "synthesis", None) or "",
    }
    app = graph or build_aggregate_graph()
    async for event in app.astream(_initial_state(state, planner), stream_mode="custom"):
        if isinstance(event, dict) and "type" in event:
            yield event
