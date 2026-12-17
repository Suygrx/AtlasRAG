"""LangGraph 综合型工作流：先规划、再行动（plan-act-observe-replan）。

与 `workflows.run_composite_workflow` 的关系（对齐 `graphs/aggregate.py` 的先例）：

- **对外契约完全一致**：同构的 async 生成器（`WorkflowState → AsyncGenerator[event]`），
  首事件 `sub_queries` 与旧实现**逐字一致**；`sub_query_start` / `sub_query_end` /
  `aggregate_progress` / `budget_exhausted` / `workflow_escalation` 事件形状不变，
  状态回写（evidence / citations / steps / evidence_ids / used_tool_calls /
  escalate_to_chain）逐项对齐，chain 的调度分支可原样替换执行器，前端零改动。
- **差异在规划**：旧实现按分类器预编译的子查询清单固定派发，执行期没有 replan；
  本图先让模型对整个问题规划（规划单元 = 既有工作流能力），执行后按证据缺口
  至多 replan 一/两次（常规 1 / 研究模式 2）。

图结构：

    START → plan → act ─┬─→ replan ─┬─→ act（新增步骤） … → END
                        │           └─→ END（无可追加步骤）
                        └─→ escalate → END

三条逃生门（复用既有 `escalate_to_chain` 协议，已取证据保留）：
规划不可用且基线为空 / 子问题级聚合流水线失败 / 全部子问题检索零命中。

能力面板（规划器的最小单元，全部复用既有原语）：
- retrieve  单跳检索（`workflows._invoke_search` 的直接调用形态，可并行）；
- hops      ≤N 跳取证（`workflows._search_with_hops`，首跳零命中才补跳）；
- aggregate 迷你聚合流水线（`workflows._run_aggregation_pipeline`，规则自动解析）。
子结论（sub_answer）与收尾（finish）**不进规划面**：每个取证步骤执行完后系统
自动生成子结论并回灌证据池——"每方面必有子结论"由代码保证，不依赖模型自律。
"""

from __future__ import annotations

import asyncio
import logging
import operator
from collections.abc import AsyncGenerator
from dataclasses import dataclass
from typing import Annotated, Any, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

from app.agent import chain as chain_mod
from app.agent.classifier import (
    SUB_QUERY_MIN_CHARS,
    _coerce_flag,
    _is_near_duplicate,
    _query_bigrams,
    effective_use_graph,
    sub_query_use_graph,
)
from app.agent.graphs._common import (
    emit_event,
    make_escalate_node,
    record_event,
    single_line as _single_line,
)
from app.agent.llm import (
    MODULE_PLANNER,
    TIER_SMALL,
    bind_structured_json,
    get_langchain_llm,
    resolve_tier_model,
)
from app.agent.text_utils import extract_json_object
from app.agent.workflows import (
    WorkflowState,
    _run_aggregation_pipeline,
    _search_with_hops,
    _synthesize_sub_answer,
    budget_exhausted,
)
from app.prompts import COMPOSITE_PLAN, COMPOSITE_PLAN_GUARD
from app.prompts.fencing import new_nonce, wrap_data_block
from app.prompts.registry import PROMPT_REGISTRY

logger = logging.getLogger(__name__)


CAPABILITIES: tuple[str, ...] = ("retrieve", "hops", "aggregate")

_CAPABILITY_FOR_QTYPE: dict[str, str] = {
    "simple": "retrieve",
    "chain": "hops",
    "parallel": "hops",
    "aggregate": "aggregate",
}
MAX_PLAN_STEPS = 6



NEAR_DUP_OVERLAP = 0.95
REPLAN_LIMIT_NORMAL = 1
REPLAN_LIMIT_RESEARCH = 2

GRAPH_RECURSION_LIMIT = 50



COMPOSITE_PLAN_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "steps": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "capability": {"type": "string", "enum": list(CAPABILITIES)},
                    "query": {"type": "string"},
                    "purpose": {"type": "string"},
                    "depends_on": {"type": "array", "items": {"type": "integer"}},
                    "aggregate_rule": {"type": "string"},


                    "needs_graph": {"type": "boolean"},
                },
                "required": ["id", "capability", "query", "purpose", "depends_on", "aggregate_rule"],
                "additionalProperties": False,
            },
        },
        "coverage_notes": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["steps", "coverage_notes"],
    "additionalProperties": False,
}


@dataclass
class PlanStep:
    id: int
    capability: str
    query: str
    purpose: str = ""
    depends_on: tuple[int, ...] = ()
    aggregate_rule: str = ""


    needs_graph: bool | None = None


@dataclass
class CompositePlan:
    source: str
    steps: tuple[PlanStep, ...]
    coverage_notes: tuple[str, ...] = ()







def build_composite_baseline(classification: Any) -> CompositePlan:
    """把分类器的子查询分解计划直译为基线：模型规划失败时**行为恰退化为现状**。

    每条子查询按其 qtype 映射能力（simple→retrieve / chain·parallel→hops /
    aggregate→aggregate），依赖恒为空（现状无依赖边）；分类器 synthesis 字段
    转为覆盖声明。
    """
    steps: list[PlanStep] = []
    for sq in list(getattr(classification, "sub_queries", None) or []):
        capability = _CAPABILITY_FOR_QTYPE.get(str(getattr(sq, "qtype", "") or ""), "hops")
        steps.append(
            PlanStep(
                id=len(steps) + 1,
                capability=capability,
                query=str(getattr(sq, "query", "") or "").strip(),
                purpose=str(getattr(sq, "purpose", "") or "").strip(),
                needs_graph=getattr(sq, "needs_graph", None),
            )
        )
    synthesis = str(getattr(classification, "synthesis", None) or "").strip()
    coverage = (synthesis,) if synthesis else ()
    return CompositePlan(source="classifier", steps=tuple(steps), coverage_notes=coverage)


def _render_plan_text(plan: CompositePlan) -> str:
    lines = []
    for step in plan.steps:
        deps = f"（依赖步骤 {'、'.join(str(d) for d in step.depends_on)}）" if step.depends_on else ""
        rule = f"｜聚合规则：{step.aggregate_rule}" if step.aggregate_rule else ""
        lines.append(f"{step.id}. [{step.capability}] {step.query}{rule}{deps} —— {step.purpose}")
    for note in plan.coverage_notes:
        lines.append(f"覆盖声明：{note}")
    return "\n".join(lines)


def _valid_step_from_payload(
    item: Any,
    *,
    existing_ids: set[int],
    seen_grams: list[frozenset[str]],
) -> PlanStep | None:
    """逐字段校验模型步骤；任何不可用形态返回 None（只损失该条，不整单失败）。

    防线（平移分类器与聚合图的代码否决权）：
    - capability 白名单外丢弃；
    - query 残句过滤（<4 字，同分类器口径）+ 近重复硬闸（对称 bigram 0.9，对照 seen_grams）；
    - depends_on 只允许引用**已存在**的步骤（前序或基线），自引用/前向引用清空。
    """
    if not isinstance(item, dict):
        return None
    capability = str(item.get("capability") or "").strip().lower()
    if capability not in CAPABILITIES:
        return None
    query = _single_line(item.get("query"))
    if len(query) < SUB_QUERY_MIN_CHARS:
        return None
    grams = _query_bigrams(query)
    if _is_near_duplicate(query, grams, seen_grams):
        return None
    depends: list[int] = []
    for raw in item.get("depends_on") or []:
        try:
            dep = int(raw)
        except (TypeError, ValueError):
            continue
        if dep in existing_ids and dep not in depends:
            depends.append(dep)
    return PlanStep(
        id=0,
        capability=capability,
        query=query,
        purpose=_single_line(item.get("purpose")),
        depends_on=tuple(depends),
        aggregate_rule=_single_line(item.get("aggregate_rule")) if capability == "aggregate" else "",
        needs_graph=(
            None if item.get("needs_graph") is None
            else _coerce_flag(item.get("needs_graph"), default=True)
        ),
    )


def _sanitize_plan(payload: Any, baseline: CompositePlan) -> CompositePlan | None:
    """把模型产出的计划收敛成可执行形态；任何不可用的产出返回 None（回落基线）。

    原问题不必强制入检索式首位（与聚合图不同）：综合型每个步骤本就是自包含问句，
    基线第 1 步已承担"可复现起点"的角色。近重复硬闸只在**模型新步骤之间**生效——
    模型复用基线查询是合法且常见的（基线本就来自分类器归一化），不得误杀。
    """
    raw_steps = payload.get("steps") if isinstance(payload, dict) else None
    if not isinstance(raw_steps, list) or not raw_steps:
        return None
    existing_ids = {step.id for step in baseline.steps}
    seen_grams: list[frozenset[str]] = []
    steps: list[PlanStep] = []
    for item in raw_steps[:MAX_PLAN_STEPS]:
        step = _valid_step_from_payload(item, existing_ids=existing_ids, seen_grams=seen_grams)
        if step is None:
            continue
        steps.append(step)
        existing_ids.add(len(steps))
        seen_grams.append(_query_bigrams(step.query))
    if not steps:
        return None


    raw_notes = payload.get("coverage_notes")
    if isinstance(raw_notes, str) and raw_notes.strip():
        raw_notes = [raw_notes]
    elif not isinstance(raw_notes, list):
        raw_notes = []
    notes = [n for n in (_single_line(x) for x in raw_notes) if len(n) >= 4][:6]
    return CompositePlan(
        source="model",
        steps=tuple(PlanStep(id=index + 1, **{k: v for k, v in vars(step).items() if k != "id"}) for index, step in enumerate(steps)),
        coverage_notes=tuple(notes),
    )


def _sanitize_replan(
    payload: Any,
    plan: CompositePlan,
) -> list[PlanStep]:
    """把 replan 模型产出收敛为**追加**步骤：id 接续、近重复对照全部既有查询。

    replan 不允许替换或删除既有步骤（已收集证据不可撤回），只允许追加；
    依赖只允许引用既有步骤（含本轮新增前的全部步骤）。
    """
    raw_steps = payload.get("steps") if isinstance(payload, dict) else None
    if not isinstance(raw_steps, list) or not raw_steps:
        return []
    existing_ids = {step.id for step in plan.steps}
    existing_queries: list[tuple[str, frozenset[str]]] = [
        (step.query, _query_bigrams(step.query)) for step in plan.steps
    ]
    appended: list[PlanStep] = []
    next_id = max((step.id for step in plan.steps), default=0) + 1
    for item in raw_steps:
        if len(plan.steps) + len(appended) >= MAX_PLAN_STEPS:
            break
        step = _valid_step_from_payload(
            item, existing_ids=existing_ids,
            seen_grams=[kept for _, kept in existing_queries],
        )
        if step is None:
            continue
        appended.append(PlanStep(id=next_id, capability=step.capability, query=step.query,
                                 purpose=step.purpose, depends_on=step.depends_on,
                                 aggregate_rule=step.aggregate_rule,
                                 needs_graph=step.needs_graph))
        next_id += 1
        existing_ids.add(step.id)
        existing_queries.append((step.query, _query_bigrams(step.query)))
    return appended







def _build_plan_llm():
    model = resolve_tier_model(TIER_SMALL)
    base = (
        get_langchain_llm(temperature=0.0, model=model, module=MODULE_PLANNER)
        if model
        else get_langchain_llm(temperature=0.0, module=MODULE_PLANNER)
    )
    return bind_structured_json(base, schema_name="CompositePlan", schema=COMPOSITE_PLAN_SCHEMA)


def _replan_context(done: list[PlanStep], answers: dict[int, str], hits: dict[int, int]) -> str:
    """已完成步骤 + 命中数 + 子结论（截断），供模型判断证据缺口。"""
    if not done:
        return "（无）"
    lines = []
    for step in done:
        answer = _single_line(answers.get(step.id), 160)
        lines.append(f"步骤 {step.id} [{step.capability}] {step.query} —— 命中 {hits.get(step.id, 0)} 条；子结论：{answer or '（无）'}")
    return "\n".join(lines)


async def _invoke_plan_model(
    ws: WorkflowState,
    *,
    baseline: CompositePlan,
    replan_context: str = "",
) -> dict[str, Any] | None:
    """模型优先：结构化规划；超时/异常/不可解析一律返回 None（调用方兜底）。"""
    nonce = new_nonce()
    try:
        llm = _build_plan_llm()
        response = await asyncio.wait_for(
            llm.ainvoke(
                [
                    SystemMessage(content=COMPOSITE_PLAN_GUARD.render()),
                    HumanMessage(
                        content=PROMPT_REGISTRY.render(
                            COMPOSITE_PLAN.name,
                            question=wrap_data_block("question", ws.question, nonce),
                            context_question=wrap_data_block(
                                "context_question", (getattr(ws, "resolved_question", "") or "").strip() or ws.question, nonce
                            ),
                            baseline=wrap_data_block("baseline", _render_plan_text(baseline) or "（无）", nonce),
                            replan_context=wrap_data_block("replan_context", replan_context or "（无）", nonce),
                        )
                    ),
                ]
            ),
            timeout=float(chain_mod.get_settings().classifier_timeout_seconds),
        )
        parsed = extract_json_object(str(response.content))
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        logger.debug("Composite planning failed; falling back", exc_info=True)
        return None


async def _default_planner(ws: WorkflowState, baseline: CompositePlan) -> CompositePlan:
    """模型优先、基线兜底：模型规划不可用时用分类器分解计划的直译结果。"""
    payload = await _invoke_plan_model(ws, baseline=baseline)
    return _sanitize_plan(payload, baseline) or baseline







class CompositeGraphState(TypedDict, total=False):
    """`ws` 与 `planner` 是**引用型**输入：节点直接就地累积 `WorkflowState`，
    chain 消费完生成器后无需再做状态拷贝（与聚合图同一约定）。"""

    ws: Any
    planner: Any
    replanner: Any
    plan: CompositePlan
    done: list[int]
    step_evidence: dict[int, list[str]]
    answers: dict[int, str]
    replans: int
    replan_limit: int
    escalate: bool
    escalation_reason: str
    events: Annotated[list[dict[str, Any]], operator.add]


def _emit(event: dict[str, Any]) -> None:
    emit_event(event, source="Composite")


def _rec(events: list[dict[str, Any]], event: dict[str, Any]) -> dict[str, Any]:
    return record_event(events, event, source="Composite")


def _topological_waves(steps: list[PlanStep]) -> list[list[PlanStep]]:
    """把步骤按依赖关系分成若干波：波内无依赖可并行，波间串行。

    依赖环防御：某轮切不出任何可执行步骤时（成环），剩余步骤按原序一次性串行执行，
    绝不死循环——模型的依赖声明不可信，执行必须总能终止。
    """
    by_id = {step.id: step for step in steps}
    deps = {
        step.id: {d for d in step.depends_on if d in by_id and d != step.id} for step in steps
    }
    waves: list[list[PlanStep]] = []
    placed: set[int] = set()
    remaining = list(steps)
    while remaining:
        wave = [step for step in remaining if deps[step.id] <= placed]
        if not wave:
            wave = remaining[:]
        waves.append(wave)
        placed |= {step.id for step in wave}
        remaining = [step for step in remaining if step.id not in placed]
    return waves







def _step_use_graph(ws: WorkflowState, step: PlanStep) -> bool | None:
    """PlanStep 与 SubQuery 共用三态语义（classifier.sub_query_use_graph 同构）：
    步骤显式判定优先；未判（None）沿用分类器顶层判定；顶层也无（None）→ 返回 None
    回落 context.use_graph（请求级判定），行为与重构前等价。"""
    return sub_query_use_graph(step, ws.classification)


async def _plan_node(state: CompositeGraphState) -> dict[str, Any]:
    """先规划、再行动——模型对整个问题产出能力编排计划，基线兜底。"""
    ws: WorkflowState = state["ws"]
    baseline = build_composite_baseline(ws.classification)
    planner = state.get("planner") or _default_planner
    plan = await planner(ws, baseline)
    if plan is None or not plan.steps:
        plan = plan or baseline
    ws.steps.append(
        {
            "tool": "composite_plan",
            "input": {"question": ws.question},
            "plan": {
                "source": plan.source,
                "steps": [
                    {"id": s.id, "capability": s.capability, "query": s.query,
                     "depends_on": list(s.depends_on), "purpose": s.purpose,
                     "needs_graph": s.needs_graph}
                    for s in plan.steps
                ],
                "coverage_notes": list(plan.coverage_notes),
            },
        }
    )
    events: list[dict[str, Any]] = []
    _rec(events, {
        "type": "aggregate_progress",
        "stage": "plan",
        "source": plan.source,
        "steps": len(plan.steps),
        "capabilities": [s.capability for s in plan.steps],
        "dep_edges": sum(len(s.depends_on) for s in plan.steps),
        "replan_limit": state.get("replan_limit", REPLAN_LIMIT_NORMAL),


        "steps_detail": [
            {"id": s.id, "capability": s.capability, "query": s.query,
             "purpose": s.purpose, "depends_on": list(s.depends_on)}
            for s in plan.steps
        ],
        "sub_query_id": None,
    })
    return {"plan": plan, "events": events}


async def _act_node(state: CompositeGraphState) -> dict[str, Any]:
    """按计划拓扑序执行取证步骤；无依赖的 retrieve 步骤并行（与并列型同法）。

    每个取证步骤执行完后自动生成子结论并回灌证据池（"每方面必有子结论"由代码保证）。
    预算是硬闸：耗尽即发既有 budget_exhausted 事件并停止取证，已有证据照常进合成。
    """
    ws: WorkflowState = state["ws"]
    plan: CompositePlan = state["plan"]
    done: set[int] = set(state.get("done") or ())
    step_evidence: dict[int, list[str]] = dict(state.get("step_evidence") or {})
    answers: dict[int, str] = dict(state.get("answers") or {})
    events: list[dict[str, Any]] = []
    pending = [step for step in plan.steps if step.id not in done]
    for wave in _topological_waves(pending):

        executable: list[PlanStep] = []
        remaining = ws.budget.max_tool_calls - ws.used_tool_calls
        for step in wave:
            if remaining <= 0:
                _rec(events, {
                    "type": "budget_exhausted",
                    "used": ws.used_tool_calls,
                    "limit": ws.budget.max_tool_calls,
                    "sub_query_id": step.id,
                })
                continue
            executable.append(step)
            remaining -= 1
        if not executable:
            break
        for step in executable:
            _rec(events, {"type": "sub_query_start", "id": step.id, "query": step.query, "qtype": step.capability})

        retrieves = [step for step in executable if step.capability == "retrieve"]
        inputs: list[tuple[PlanStep, dict[str, Any]]] = []
        for step in retrieves:
            tool_input = chain_mod._sanitize_tool_input(
                "search_documents", {"query": step.query, "top_k": chain_mod.DEFAULT_SEARCH_TOP_K}, step.query
            )
            inputs.append((step, tool_input))
            _rec(events, {"type": "tool_start", "tool": "search_documents", "input": tool_input, "sub_query_id": step.id,
                          "use_graph": effective_use_graph(step, ws.classification, ws.context)})
        if inputs:
            results = await asyncio.gather(
                *[
                    chain_mod._invoke_search_tool(
                        ws.tools, tool_input, use_graph=_step_use_graph(ws, step)
                    )
                    for step, tool_input in inputs
                ]
            )
            for (step, tool_input), outcome in zip(inputs, results):
                output = outcome["output"]
                payload = outcome["payload"]
                chain_mod._collect_payload_ids(payload, ws.evidence_ids)
                hit_count = chain_mod._hit_count_from_payload(payload)
                if isinstance(payload.get("citations"), list):
                    ws.citations.extend(payload["citations"])
                graph_flag = effective_use_graph(step, ws.classification, ws.context)
                ws.steps.append({
                    "tool": "search_documents",
                    "input": tool_input,
                    "duration_ms": outcome["duration_ms"],
                    "hit_count": hit_count,
                    "sub_query_id": step.id,
                    "use_graph": graph_flag,
                    "summary": output[:2000],
                })
                ws.evidence.append(f"[子问题 {step.id}｜{step.query}｜第 1 跳]\n{output}")
                ws.used_tool_calls += 1
                step_evidence[step.id] = [output]
                end_event = {
                    "type": "tool_end",
                    "tool": "search_documents",
                    "input": tool_input,
                    "duration_ms": outcome["duration_ms"],
                    "hit_count": hit_count,
                    "use_graph": graph_flag,
                    "summary": output[:300],
                    "result": chain_mod._tool_result_summary("search_documents", payload),
                    "sub_query_id": step.id,
                }
                _rec(events, end_event)

        for step in executable:
            if step.capability == "retrieve":
                continue
            if budget_exhausted(ws):
                _rec(events, {
                    "type": "budget_exhausted",
                    "used": ws.used_tool_calls,
                    "limit": ws.budget.max_tool_calls,
                    "sub_query_id": step.id,
                })
                continue
            marker = len(ws.evidence)
            if step.capability == "hops":
                async for event in _search_with_hops(
                    ws, query=step.query, fallback_query=ws.question,
                    sub_query_id=step.id, max_hops=ws.budget.sub_query_max_hops,
                    use_graph=_step_use_graph(ws, step),
                ):
                    if "__hops__" not in event:
                        _rec(events, event)
            elif step.capability == "aggregate":
                async for event in _run_aggregation_pipeline(
                    ws, question=step.query,
                    synthesis=step.aggregate_rule or None, sub_query_id=step.id,
                    use_graph=_step_use_graph(ws, step),
                ):
                    _rec(events, event)
            step_evidence[step.id] = ws.evidence[marker:]

        for step in sorted(executable, key=lambda s: s.id):
            _rec(events, {
                "type": "aggregate_progress",
                "stage": "sub-answer",
                "sub_query_id": step.id,
            })
            sub_answer = await _synthesize_sub_answer(
                ws, sub_query_text=step.query, evidence=step_evidence.get(step.id) or []
            )
            if sub_answer:
                ws.evidence.append(f"[子问题 {step.id} 的子结论]\n{sub_answer}")
            answers[step.id] = sub_answer
            done.add(step.id)
            _rec(events, {
                "type": "sub_query_end",
                "id": step.id,
                "hit_count": sum(
                    (s.get("hit_count") or 0) for s in ws.steps if s.get("sub_query_id") == step.id
                ),
                "answer": sub_answer,
            })

    search_steps = [s for s in ws.steps if s.get("tool") == "search_documents"]
    all_zero = bool(search_steps) and not any((s.get("hit_count") or 0) for s in search_steps)
    return {
        "done": sorted(done),
        "step_evidence": step_evidence,
        "answers": answers,
        "events": events,
        "escalate": all_zero,
    }


async def _default_replan(
    ws: WorkflowState,
    plan: CompositePlan,
    done_ids: set[int],
    answers: dict[int, str],
    hits: dict[int, int],
) -> list[PlanStep]:
    """模型 replan：基于已完成步骤的子结论与命中数提出追加步骤；失败返回空清单。"""
    payload = await _invoke_plan_model(
        ws, baseline=plan,
        replan_context=_replan_context(done_ids, answers, hits),
    )
    return _sanitize_replan(payload, plan)


async def _replan_node(state: CompositeGraphState) -> dict[str, Any]:
    """观察证据缺口并至多追加一轮步骤；不替换、不删除既有步骤（证据不可撤回）。

    触发条件（规则判定，不烧模型调用）：
    - 存在零命中的检索步骤（换检索式有第二价值），或
    - 存在已执行的 aggregate 步骤（聚合结果可能点名需要追问的新对象）；
    且 replan 次数未达上限（常规 1 / 研究模式 2）、预算仍有剩余。
    """
    ws: WorkflowState = state["ws"]
    plan: CompositePlan = state["plan"]
    done_ids = set(state.get("done") or ())
    answers: dict[int, str] = dict(state.get("answers") or {})
    replans = int(state.get("replans") or 0)
    replan_limit = int(state.get("replan_limit") or REPLAN_LIMIT_NORMAL)
    events: list[dict[str, Any]] = []
    done_steps = [step for step in plan.steps if step.id in done_ids]
    hits = {
        step_id: sum(
            (s.get("hit_count") or 0) for s in ws.steps if s.get("sub_query_id") == step_id
        )
        for step_id in done_ids
    }
    zero_hit = any(count == 0 for count in hits.values())
    had_aggregate = any(step.capability == "aggregate" for step in done_steps)
    can_replan = (
        replans < replan_limit
        and not budget_exhausted(ws)
        and (zero_hit or had_aggregate)
        and len(plan.steps) < MAX_PLAN_STEPS
    )
    if not can_replan:
        return {"events": events}
    replanner = state.get("replanner") or _default_replan
    appended: list[PlanStep] = []
    try:
        appended = list(await replanner(ws, plan, done_ids, answers, hits))
    except Exception:
        logger.debug("Composite replan failed", exc_info=True)
    if not appended:
        return {"events": events}
    new_plan = CompositePlan(
        source=plan.source,
        steps=(*plan.steps, *appended),
        coverage_notes=plan.coverage_notes,
    )
    ws.steps.append({
        "tool": "composite_replan",
        "input": {"replans": replans + 1},
        "appended": [
            {"id": s.id, "capability": s.capability, "query": s.query, "depends_on": list(s.depends_on)}
            for s in appended
        ],
    })
    _rec(events, {
        "type": "aggregate_progress",
        "stage": "replan",
        "round": replans + 1,
        "appended": len(appended),

        "appended_steps": [
            {"id": s.id, "capability": s.capability, "query": s.query}
            for s in appended
        ],
        "sub_query_id": None,
    })
    return {"plan": new_plan, "replans": replans + 1, "events": events}


_escalate_node = make_escalate_node(
    default_reason="综合型全部子问题检索零命中", preserve_existing=True,
)







def _route_after_act(state: CompositeGraphState) -> str:
    ws: WorkflowState = state["ws"]
    if ws.escalate_to_chain:
        return "escalate"
    if state.get("escalate") and int(state.get("replans") or 0) < int(state.get("replan_limit") or 1):
        return "replan"
    if state.get("escalate"):
        return "escalate"
    return "replan"


def _route_after_replan(state: CompositeGraphState) -> str:
    ws: WorkflowState = state["ws"]
    plan: CompositePlan = state["plan"]
    done = set(state.get("done") or ())


    if any(step.id not in done for step in plan.steps) and not budget_exhausted(ws):
        return "act"
    if state.get("escalate"):
        return "escalate"
    return "END"


def build_composite_graph():
    graph = StateGraph(CompositeGraphState)
    graph.add_node("plan", _plan_node)
    graph.add_node("act", _act_node)
    graph.add_node("replan", _replan_node)
    graph.add_node("escalate", _escalate_node)

    graph.add_edge(START, "plan")
    graph.add_edge("plan", "act")
    graph.add_conditional_edges("act", _route_after_act, {"replan": "replan", "escalate": "escalate"})
    graph.add_conditional_edges("replan", _route_after_replan, {"act": "act", "escalate": "escalate", "END": END})
    graph.add_edge("escalate", END)
    return graph.compile()







def _initial_state(ws: WorkflowState, planner: Any, replanner: Any) -> CompositeGraphState:
    return {
        "ws": ws,
        "planner": planner or _default_planner,
        "replanner": replanner,
        "events": [],
        "done": [],
        "step_evidence": {},
        "answers": {},
        "replans": 0,
        "replan_limit": REPLAN_LIMIT_RESEARCH if ws.budget.research else REPLAN_LIMIT_NORMAL,
    }


async def run_composite_graph(
    state: WorkflowState,
    *,
    planner: Any = None,
    replanner: Any = None,
    graph: Any = None,
) -> AsyncGenerator[dict[str, Any], None]:
    """LangGraph 版综合型工作流。

    事件形状与既有实现对齐，chain 的调度分支可原样替换执行器。
    逃生门与结果都写回传入的 `WorkflowState`（同一对象引用），chain 无需额外拷贝。
    """
    sub_queries = list(state.classification.sub_queries or [])
    if not sub_queries:
        state.escalate_to_chain = True
        state.escalation_reason = "综合型缺少可用的子查询分解计划"
        return
    yield {
        "type": "sub_queries",
        "workflow": "composite",
        "mode": "answer",
        "depth": state.depth,
        "items": [
            {"id": sq.id, "query": sq.query, "qtype": sq.qtype, "purpose": sq.purpose,
             "needs_graph": sq.needs_graph}
            for sq in sub_queries
        ],
    }
    app = graph or build_composite_graph()
    async for event in app.astream(
        _initial_state(state, planner, replanner),
        config={"recursion_limit": GRAPH_RECURSION_LIMIT},
        stream_mode="custom",
    ):
        if isinstance(event, dict) and "type" in event:
            yield event
