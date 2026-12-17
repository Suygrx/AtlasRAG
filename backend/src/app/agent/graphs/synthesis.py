"""合成阶段的 LangGraph 反思子图：草稿 → 结构化评审 → 定向修订 → 保真闸。

与 `reflection.py` 的分工
------------------------
`reflection.py` 只做「触发门控 / 提示词调用 / 确定性判据」，不依赖 LangGraph；
本模块只做编排：节点改状态、边函数只做纯判定（沿用入口图的两条实现纪律）。
因此全部判据都能脱离图单独单测，图本身也能被 `ainvoke` 直测。

为什么值得图化（而不是内联在 chain 里）
--------------------------------------
1. **轮次闭环是天然的图**：`critique → revise → guard → critique` 的收敛判定
   属于控制流，用条件边表达比用 `while` + 一堆状态变量可读得多；
2. **可观测**：`history` 按轮累加，`round_index` / `rejected` / `stop_reason`
   直接进 SSE 事件，线上抽检不必读日志；
3. **可回退**：`off` 档不进图，chain 走原来的单次流式合成，行为逐字不变。

图结构::

    START → draft
      draft ─(早退)──────────────────────────────→ finalize → END
      draft ─(需评审)→ critique
      critique ─(不修)────────────────────────────→ finalize → END
      critique ─(要修)→ revise → guard
      guard ─(保真闸拒绝)─────────────────────────→ finalize → END
      guard ─(采纳/影子)──→ critique            # 第二轮收敛判定在 critique 之后
      guard ─(达轮次上限)────────────────────────→ finalize → END

事件出口：`stream_mode="custom"`。本图**没有挂起点**，因此不需要 `values` 流里的
中断通道；但对外适配器仍沿用入口图的 `("__final_state__", state)` 约定，
让 chain 用同一套写法消费两个图。
"""

from __future__ import annotations

import logging
import operator
import time
from collections.abc import AsyncGenerator
from dataclasses import replace as _dc_replace
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph

from app.agent import chain as chain_mod
from app.agent import reflection, route_error, structure_validator

logger = logging.getLogger(__name__)


def structure_gate_enabled() -> bool:
    try:
        from app.core.config import get_settings

        return bool(getattr(get_settings(), "agent_structure_gate_enabled", True))
    except Exception:
        return False


_ROUTE_CRITIQUE = "critique"
_ROUTE_REVISE = "revise"
_ROUTE_FINALIZE = "finalize"
_ROUTE_GUARD = "guard"
_ROUTE_RECHECK = "recheck"

TOOL_REFLECTION = "reflection"


class SynthesisGraphState(TypedDict, total=False):
    """反思子图状态。

    `source` 是 `reflection.ReflectionInput`（frozen dataclass，图内只读）。
    `current` 的语义是**"将被下发给用户的定稿"**（收尾阶段以它为准重播答案）：
    保真闸拒绝时它保持不变，因此"回退草稿"与"回退上一版修订"是同一套机制，不需要额外备份字段；
    影子档**不得**把它改成修订稿，否则影子会把修订当成答案推出去。
    """


    messages: list[Any]
    source: Any
    max_rounds: int

    draft: str
    current: str
    revision: str

    early_exit: str
    critique: Any
    continue_revision: bool
    prev_high: int
    round_index: int
    reflection_started_at: float
    rejected: int
    accepted: int
    pushed: int
    stop_reason: str

    recheck: dict[str, Any]
    recheck_citations: list[dict[str, Any]]

    history: Annotated[list[dict[str, Any]], operator.add]
    events: Annotated[list[dict[str, Any]], operator.add]







def _emit(event: dict[str, Any]) -> None:
    """写入 `stream_mode="custom"` 流；非流式调用（如单测 `ainvoke`）时静默跳过。"""
    try:
        from langgraph.config import get_stream_writer

        writer = get_stream_writer()
        if writer is not None:
            writer(event)
    except Exception:
        logger.debug("Synthesis graph event emit failed", exc_info=True)


def _rec(events: list[dict[str, Any]], event: dict[str, Any]) -> dict[str, Any]:
    events.append(event)
    _emit(event)
    return event







async def _draft_node(state: SynthesisGraphState) -> dict[str, Any]:
    """流式生成草稿，并以 `answer_draft` 事件推送到**思考区**（浅色小字），不占答案区。

    时序（2026-09-21 调整）：草稿不再作为答案直接下发。答案区在复核定稿后由收尾阶段
    逐字重播（`delta`），因此答案区**只会出现最终版本**，不会先给一版再整段替换。
    代价是答案区要多等"草稿流式 + 评审 + 重播"；这也是「答案复核」进度条步骤必须
    开在草稿**之前**的原因——否则草稿流式的那段时间里，思考区什么都看不到。
    """
    source: reflection.ReflectionInput = state["source"]
    parts: list[str] = []
    events: list[dict[str, Any]] = []
    started_at = time.monotonic()
    _rec(events, {"type": "tool_start", "tool": TOOL_REFLECTION, "input": {"stage": "draft"}})
    async for delta in chain_mod._stream_final_answer(
        state["messages"], canary=source.canary, known_ids=source.known_ids
    ):
        parts.append(delta)
        _rec(events, {"type": "answer_draft", "content": delta})
    draft = "".join(parts)
    early_exit = reflection.early_exit_reason(draft, source) or ""
    if early_exit:
        logger.info(
            "Synthesis reflection skipped: %s (draft=%d chars, trigger=%s)",
            early_exit, len(draft), source.trigger,
        )
    return {
        "draft": draft,
        "current": draft,
        "early_exit": early_exit,
        "round_index": 0,
        "prev_high": 0,
        "rejected": 0,
        "accepted": 0,
        "pushed": 0,
        "stop_reason": "",
        "reflection_started_at": started_at,
        "history": [],
        "events": events,
    }


def _route_after_draft(state: SynthesisGraphState) -> str:
    if state.get("early_exit"):
        return _ROUTE_FINALIZE
    return _ROUTE_CRITIQUE







async def _critique_node(state: SynthesisGraphState) -> dict[str, Any]:
    """对 `current` 做评审，产出问题清单，并就地算出"还要不要改"。

    收敛判定是**纯确定性整数比较**（`reflection.should_continue_revision`），
    在节点里算出结论、由边函数取用——与 `_draft_node` 的早退判据同一形态：
    节点产出可留痕的判定数据，边函数只负责把它映射成路由。
    这样 `stop_reason` 才能进状态、进最终事件（否则"评审没问题"与"不收敛停手"
    在产出上不可区分，评测无法对账）。
    """
    source: reflection.ReflectionInput = state["source"]
    round_index = int(state.get("round_index") or 0)
    events: list[dict[str, Any]] = []

    result = await reflection.run_critique(source, state["current"], round_index=round_index)



    structure_violations: list[str] = []
    if structure_gate_enabled() and getattr(source, "skeleton", ""):
        structure_violations = structure_validator.validate_structure(state["current"], source.skeleton)
        if structure_violations:
            result = reflection.merge_structure_issues(result, structure_violations)
            logger.warning(
                "Structure gate flagged %d violation(s) (skeleton=%s, round=%d)",
                len(structure_violations), source.skeleton, round_index,
            )
    _rec(events, result.as_event(round_index=round_index))
    keep, reason = reflection.should_continue_revision(
        round_index,
        result,
        previous_high=int(state.get("prev_high") or 0),
        max_rounds=int(state.get("max_rounds") or 0),
        must_fix_only=bool(getattr(source.settings, "must_fix_only", True)),
    )
    if not keep and reason not in ("no-issues", "max-rounds", reflection.STOP_NO_MUST_FIX):


        logger.info(
            "Synthesis reflection stopped revising: %s (round=%d, high=%d, prev_high=%d, degraded=%s)",
            reason, round_index, result.high_count, state.get("prev_high"), result.degraded,
        )
    return {
        "critique": result,
        "continue_revision": keep,
        "stop_reason": "" if keep else reason,
        "events": events,
    }


def _recheck_applicable(state: SynthesisGraphState) -> bool:
    """双条件（评审有 coverage_missing + 存在零命中子题）且补检回调已注入。

    判据全在 `route_error.recheck_targets`（确定性、零 LLM 调用），边函数只做映射。
    检测为常开逻辑（2026-09-30 定案：不设部署开关）——hook 由 chain 在检索路径
    注入，非检索路径恒为 None，天然不进补检节点。
    """
    source: reflection.ReflectionInput = state["source"]
    if getattr(source, "recheck_hook", None) is None:
        return False
    issues = getattr(state.get("critique"), "issues", ()) or ()
    return bool(
        route_error.recheck_targets(issues, getattr(source, "zero_hit_sub_queries", ()))
    )


def _route_after_critique(state: SynthesisGraphState) -> str:
    if not state.get("continue_revision"):
        return _ROUTE_FINALIZE
    if _recheck_applicable(state):
        return _ROUTE_RECHECK
    return _ROUTE_REVISE







async def _recheck_node(state: SynthesisGraphState) -> dict[str, Any]:
    """对补检目标逐个执行一次检索重试，新证据并入修订素材。

    代价上界三重：目标 ≤ `MAX_RECHECK_TARGETS`（2 个）、每目标至多 1 次检索、
    hook 内部自带工具调用超时。任何失败形态（检索失败 / 重试仍零命中）
    都 fail-open 到原修订路径——补检是增益环节，绝不允许它拖垮收尾（有界超时红线）。

    刻意**不新增 SSE 事件类型**：结果进 `history` 与 tool_end.result.recheck，
    规避"新增正文参与型事件漏改三个累积点"的红线。
    """
    source: reflection.ReflectionInput = state["source"]
    issues = getattr(state.get("critique"), "issues", ()) or ()
    targets = route_error.recheck_targets(issues, getattr(source, "zero_hit_sub_queries", ()))
    events: list[dict[str, Any]] = []
    if not targets:
        return {"recheck": {"fired": False, "reason": "no-targets"}, "events": events}
    hook = getattr(source, "recheck_hook", None)
    if hook is None:
        logger.info(
            "Route-error recheck suppressed (hook-missing, targets=%d)",
            len(targets),
        )
        return {
            "recheck": {"fired": False, "reason": "hook-missing", "targets": len(targets)},
            "events": events,
        }
    blocks: list[str] = []
    new_citations: list[dict[str, Any]] = []
    new_ids: set[str] = set()
    for target in targets:
        try:
            result = await hook(target)
        except Exception:
            logger.warning("Route-error recheck retrieval failed (sub_query=%d)", target.sub_id, exc_info=True)
            continue
        if not result:
            continue
        blocks.extend(result.get("evidence") or [])
        new_citations.extend(result.get("citations") or [])
        new_ids.update(result.get("evidence_ids") or set())
    if not blocks:
        logger.info("Route-error recheck produced no evidence (targets=%d)", len(targets))
        return {
            "recheck": {"fired": False, "reason": "no-new-evidence", "targets": len(targets)},
            "events": events,
        }
    merged_citations = [*source.citations_raw, *new_citations]
    numbered = chain_mod._assign_citation_markers(
        chain_mod._dedupe_citations(merged_citations)
    )
    merged_evidence = "\n\n".join([source.evidence_text, *blocks])
    updated_source = _dc_replace(
        source,
        evidence_text=merged_evidence,
        citation_index=chain_mod._citation_index_for(merged_citations),
        citation_markers=frozenset(
            int(item["marker"]) for item in numbered if item.get("marker") is not None
        ),
        known_ids=frozenset({*new_ids, *(source.known_ids or ())}),
    )
    entry = {
        "stage": "recheck",
        "targets": len(targets),
        "sub_ids": [target.sub_id for target in targets],
        "new_blocks": len(blocks),
        "new_citations": len(new_citations),
    }
    logger.info(
        "Route-error recheck fired: targets=%d new_blocks=%d new_citations=%d",
        len(targets), len(blocks), len(new_citations),
    )
    return {
        "source": updated_source,
        "recheck": {"fired": True, **entry},
        "recheck_citations": new_citations,
        "history": [entry],
        "events": events,
    }







async def _revise_node(state: SynthesisGraphState) -> dict[str, Any]:
    """按问题清单定向修订，产物经输出过滤器清洗后交给保真闸（清洗在此做，闸看的是用户实际会看到的文本）。"""
    source: reflection.ReflectionInput = state["source"]
    round_index = int(state.get("round_index") or 0)
    raw = await reflection.run_revision(source, state["current"], state["critique"], round_index=round_index)
    revision = reflection.filter_candidate(raw, source) if raw else ""
    return {"revision": revision}







async def _guard_node(state: SynthesisGraphState) -> dict[str, Any]:
    """四条零假阳性判据；通过则采纳为当前版本。

    `current` 既是"采纳结果"也是"回退目标"：闸拒绝时它保持上一版，
    所以第一轮被拒等于回退草稿、第二轮被拒等于回退第一版修订——不需要额外备份字段。

    **两档差别只在"是否把修订稿写成 `current`"**（`current` 会被收尾阶段当定稿下发）：
    生效档写、影子档不写。影子档若也写，修订稿会被直接推给用户，"影子"名存实亡。
    """
    source: reflection.ReflectionInput = state["source"]
    mode = source.settings.mode
    round_index = int(state.get("round_index") or 0)
    base = state["current"]
    revision = state.get("revision") or ""
    events: list[dict[str, Any]] = []
    if not revision:
        ok, reason = False, "revision-unavailable"
    else:
        ok, reason = reflection.revision_fidelity(
            revision, base,
            allowed_markers=source.citation_markers,
            min_ratio=source.settings.min_revision_ratio,
        )
    entry = {
        "round": round_index + 1,
        "verdict": getattr(state["critique"], "verdict", ""),
        "issues": len(getattr(state["critique"], "issues", ())),
        "high": getattr(state["critique"], "high_count", 0),
        "accepted": bool(ok),
        "pushed": bool(ok) and mode == reflection.MODE_ACTIVE,
        "reason": reason,
        "base_chars": len(base),
        "revision_chars": len(revision),
    }
    if not ok:
        logger.warning(
            "Revision rejected by fidelity guard (round=%d): %s (base=%d chars, revision=%d chars)",
            round_index + 1, reason, len(base), len(revision),
        )
        return {
            "rejected": int(state.get("rejected") or 0) + 1,
            "stop_reason": reason,
            "history": [entry],
            "events": events,
        }
    updates: dict[str, Any] = {}
    if mode == reflection.MODE_ACTIVE:
        updates = {"current": revision, "pushed": int(state.get("pushed") or 0) + 1}
    else:
        logger.info(
            "Revision accepted but not pushed (mode=%s, round=%d, base=%d chars, revision=%d chars)",
            mode, round_index + 1, len(base), len(revision),
        )
    return {
        **updates,
        "revision": "",
        "round_index": round_index + 1,
        "prev_high": getattr(state["critique"], "high_count", 0),
        "accepted": int(state.get("accepted") or 0) + 1,
        "history": [entry],
        "events": events,
    }


def _route_after_guard(state: SynthesisGraphState) -> str:
    """拒绝 → 收尾（采用上一版）；采纳且未达轮次上限 → 回到评审做下一轮收敛判定。"""
    if state.get("stop_reason"):
        return _ROUTE_FINALIZE
    if int(state.get("round_index") or 0) >= int(state.get("max_rounds") or 0):
        return _ROUTE_FINALIZE
    return _ROUTE_CRITIQUE







async def _finalize_node(state: SynthesisGraphState) -> dict[str, Any]:
    source: reflection.ReflectionInput = state["source"]
    events: list[dict[str, Any]] = []
    started_at = state.get("reflection_started_at") or 0.0
    duration_ms = int((time.monotonic() - float(started_at)) * 1000) if started_at else 0


    _rec(events, {
        "type": "tool_end",
        "tool": TOOL_REFLECTION,
        "duration_ms": duration_ms,
        "hit_count": int(state.get("pushed") or 0),
        "summary": _summary_text(state),
        "result": {
            "rounds": int(state.get("round_index") or 0),
            "accepted": int(state.get("accepted") or 0),
            "pushed": int(state.get("pushed") or 0),
            "rejected": int(state.get("rejected") or 0),
            "early_exit": state.get("early_exit") or "",
            "stop_reason": state.get("stop_reason") or "",
            "trigger": source.trigger,
            "mode": source.settings.mode,
            "recheck": dict(state.get("recheck") or {}),
            "history": list(state.get("history") or []),
        },
    })
    return {"events": events}



_EARLY_EXIT_SUMMARY: dict[str, str] = {
    "empty-draft": "草稿为空，未复核",
    "draft-too-short": "回答过短，未复核",
    "no-grounding": "无证据可对照，未复核",
}


def _summary_text(state: SynthesisGraphState) -> str:
    early_exit = str(state.get("early_exit") or "")
    if early_exit:
        return _EARLY_EXIT_SUMMARY.get(early_exit, f"未复核（{early_exit}）")
    stop_reason = str(state.get("stop_reason") or "")
    mode = getattr(getattr(state.get("source"), "settings", None), "mode", "")
    accepted = int(state.get("accepted") or 0)
    pushed = int(state.get("pushed") or 0)
    rejected = int(state.get("rejected") or 0)
    recheck = dict(state.get("recheck") or {})
    if stop_reason == reflection.STOP_NO_MUST_FIX:

        count = len(getattr(state.get("critique"), "issues", ()) or ())
        return f"复核发现 {count} 处标注/格式类问题（未达修订门槛）"
    if recheck.get("fired"):
        summary = (
            f"复核补检 {recheck.get('targets', 0)} 项零命中子题（新增 {recheck.get('new_blocks', 0)} 块证据）"
        )
        if pushed and rejected:
            return f"{summary}、{pushed} 轮采纳、{rejected} 轮回退"
        if pushed:
            return f"{summary}、采纳 {pushed} 轮修订"
        return summary
    if mode == reflection.MODE_SHADOW:
        if accepted and rejected:
            return f"影子档：{accepted} 轮可采纳、{rejected} 轮回退（未下发）"
        if accepted:
            return f"影子档：{accepted} 轮可采纳（未下发）"
        if rejected:
            return f"影子档：{rejected} 轮回退"
        return "影子档：未发现问题"
    if pushed and rejected:
        return f"复核 {pushed} 轮采纳、{rejected} 轮回退"
    if pushed:
        return f"复核采纳 {pushed} 轮修订"
    if rejected:
        return f"复核回退 {rejected} 轮修订"
    return "复核未发现问题"







def build_synthesis_graph():
    """无检查点：本图没有挂起点，引入持久化只会白付一份开销。"""
    graph = StateGraph(SynthesisGraphState)
    graph.add_node("draft", _draft_node)
    graph.add_node("critique", _critique_node)
    graph.add_node("recheck", _recheck_node)
    graph.add_node("revise", _revise_node)
    graph.add_node("guard", _guard_node)
    graph.add_node("finalize", _finalize_node)

    graph.add_edge(START, "draft")
    graph.add_conditional_edges(
        "draft", _route_after_draft, {_ROUTE_CRITIQUE: "critique", _ROUTE_FINALIZE: "finalize"}
    )
    graph.add_conditional_edges(
        "critique", _route_after_critique,
        {_ROUTE_RECHECK: "recheck", _ROUTE_REVISE: "revise", _ROUTE_FINALIZE: "finalize"},
    )
    graph.add_edge("recheck", "revise")
    graph.add_edge("revise", "guard")
    graph.add_conditional_edges(
        "guard", _route_after_guard, {_ROUTE_CRITIQUE: "critique", _ROUTE_FINALIZE: "finalize"}
    )
    graph.add_edge("finalize", END)
    return graph.compile()


def initial_synthesis_state(
    messages: list[Any],
    source: Any,
) -> SynthesisGraphState:
    return {
        "messages": messages,
        "source": source,
        "max_rounds": int(getattr(source.settings, "max_rounds", 0) or 0),
        "draft": "",
        "current": "",
        "revision": "",
        "early_exit": "",
        "continue_revision": False,
        "prev_high": 0,
        "round_index": 0,
        "reflection_started_at": 0.0,
        "rejected": 0,
        "accepted": 0,
        "pushed": 0,
        "stop_reason": "",
        "recheck": {"fired": False},
        "recheck_citations": [],
        "history": [],
        "events": [],
    }


async def run_synthesis_graph(
    graph_input: SynthesisGraphState,
    *,
    graph: Any = None,
) -> AsyncGenerator[Any, None]:
    """流式消费反思子图，产出与入口图同构的两类东西：

    - **事件字典**（`{"type": ...}`）：`answer_draft`（草稿，前端渲染进思考区）/ `reflection`
      （单轮评审结论）/ 进度事件，由 chain 原样转 SSE。**本图不产出答案增量**——
      定稿（`current`）由 chain 在终态之后逐字重播，答案区因此只会出现最终版本；
    - `("__final_state__", state)`：终态快照，chain 从中取 `current` 作为最终正文
      （引用筛选必须基于它，否则草稿用过的编号会被带进引用区）。
    """
    app = graph or build_synthesis_graph()
    final_state: dict[str, Any] | None = None
    async for chunk in app.astream(graph_input, stream_mode=["custom", "values"]):
        mode, payload = chunk
        if mode == "custom":
            if isinstance(payload, dict) and "type" in payload:
                yield payload
            continue
        if isinstance(payload, dict):
            final_state = payload
    if final_state is not None:
        yield ("__final_state__", final_state)
