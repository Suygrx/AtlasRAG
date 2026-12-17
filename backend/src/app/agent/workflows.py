""" 复杂工作流：并列型 / 聚合型 / 综合型。

三个工作流都是**证据生产者**：产出过程事件、把证据与引用写进 `WorkflowState`，
最终答案合成一律交回 chain 的 `_stream_final_answer` 完成。这样做是为了保证
四条硬约束（能力卡、引用强制、越界拒答、证据分级表述）
在所有工作流下完全一致——合成器只有一处实现。

与 chain 的依赖方向（重要）：

- chain 在**函数内部**延迟导入本模块（`from app.agent.workflows import ...`）；
- 本模块在顶层 `from app.agent import chain as chain_mod`。

因此不存在模块级循环导入。同时，本模块一律通过 `chain_mod.xxx` 做属性访问，
而不是 `from app.agent.chain import xxx`——属性查找发生在运行期，
所以测试对 `chain_mod._invoke_agent_tool` 等函数做的 monkeypatch 能正常命中。
**请勿在 chain.py 顶层导入本模块**，否则会破坏这个不变式。

与方案的偏差（已记入 docs/agent-refactor-phaseD-implementation.md）：
1. 未引入 LangGraph 子图，改用 async 生成器 + `asyncio.gather`。现有编排是
   事件流而非状态图，子图需要重构整条事件链；功能上"独立预算 + 共享工具与权限 + 检索层并行"
   均可等价实现，且改动面小得多。
2. 聚合抽取按批（≤5 片段/次）调用，而非逐片段调用。逐片段在 20 条候选下就是 20 次
   14B 调用，本地串行代价过高；分批仍满足"结构化抽取"与"LLM 不参与算数"两条原则。
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from collections.abc import AsyncGenerator
from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import (
    HumanMessage,
    SystemMessage,
)

from app.agent import chain as chain_mod
from app.agent.aggregation import (
    AggregateRecord,
    aggregate_records,
    parse_aggregation_rule,
)
from app.agent.budget import NORMAL_BUDGET, ToolBudget
from app.agent.classifier import (
    effective_use_graph,
    sub_query_use_graph,
)
from app.agent.llm import (
    MODULE_FINAL_ANSWER,
    MODULE_PLANNER,
    TIER_LARGE,
    TIER_SMALL,
    bind_structured_json,
    get_langchain_llm,
    resolve_tier_model,
)
from app.agent.text_utils import extract_json_object
from app.prompts import AGGREGATE_EXTRACT, AGGREGATE_EXTRACT_GUARD
from app.prompts.fencing import new_nonce, wrap_data_block
from app.prompts.registry import PROMPT_REGISTRY

logger = logging.getLogger(__name__)

MAX_RECURSION_DEPTH = 2


SUB_QUERY_MAX_HOPS = 2
AGGREGATE_MAX_ROUNDS = 3
AGGREGATE_TOOL_TOP_K = 20
EXTRACT_BATCH_SIZE = 5
EXTRACT_MAX_CHUNKS = 20
EXTRACT_FAILURE_CEILING = 0.3
CHUNK_CONTENT_CHARS = 600



AGGREGATE_EXTRACT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "index": {"type": "integer"},
                    "object": {"type": "string"},
                    "field": {"type": "string"},
                    "value": {"type": "number"},
                    "unit": {"type": "string"},
                    "note": {"type": "string"},
                },
                "required": ["index", "object", "field", "value", "unit", "note"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["items"],
    "additionalProperties": False,
}


@dataclass
class WorkflowState:
    """输入 + 累积输出。

    三个工作流共享同一份状态：输入字段由 chain 填充，输出字段（evidence /
    citations / steps / evidence_ids）由工作流边取证边追加，chain 读回后做统一合成。
    """

    question: str
    context: Any
    chat_history: list[dict] | None
    tools: dict[str, Any]
    classification: Any
    retrieval_query: str
    resolved_question: str
    depth: int = 0
    budget: ToolBudget = NORMAL_BUDGET

    evidence: list[str] = field(default_factory=list)
    citations: list[dict] = field(default_factory=list)
    steps: list[dict] = field(default_factory=list)
    evidence_ids: set[str] = field(default_factory=set)
    used_tool_calls: int = 0
    escalate_to_chain: bool = False
    escalation_reason: str = ""







def budget_exhausted(state: WorkflowState) -> bool:
    """本次请求的工具调用次数是否已达预算上限。

    预算是**硬闸**：耗尽后工作流必须停止取证并交回 chain 合成已有证据，
    而不是继续检索把上下文撑爆。常规档 6 次、研究模式最高 15 次。
    """
    return state.used_tool_calls >= state.budget.max_tool_calls


async def _invoke_search(
    state: WorkflowState,
    *,
    query: str,
    top_k: int | None = None,
    sub_query_id: int | None = None,
    hop: int = 1,
    use_graph: bool | None = None,
) -> dict[str, Any]:
    """执行一次 search_documents 并回填 evidence/citations/steps/evidence_ids。"""
    if top_k is None:
        top_k = chain_mod.DEFAULT_SEARCH_TOP_K
    if budget_exhausted(state):
        yield {"type": "budget_exhausted", "used": state.used_tool_calls, "limit": state.budget.max_tool_calls}
        yield {
            "__outcome__": {"output": "", "payload": {"results": []}, "hit_count": 0, "exhausted": True}
        }
        return
    tool_name = "search_documents"
    tool_input = chain_mod._sanitize_tool_input(
        tool_name,
        {"query": query, "top_k": top_k},
        query,
        top_k_max=max(top_k, 12),
    )
    head = (
        f"[子问题 {sub_query_id}｜{query}｜第 {hop} 跳]" if sub_query_id is not None
        else f"[{tool_name} {json.dumps(tool_input, ensure_ascii=False, default=str)}]"
    )
    graph_flag = (
        bool(use_graph) if use_graph is not None
        else bool(getattr(state.context, "use_graph", False))
    )
    yield_event = {"type": "tool_start", "tool": tool_name, "input": tool_input, "use_graph": graph_flag}
    if sub_query_id is not None:
        yield_event["sub_query_id"] = sub_query_id
    yield yield_event
    outcome = await chain_mod._invoke_search_tool(state.tools, tool_input, use_graph=use_graph)
    output, payload, duration_ms = outcome["output"], outcome["payload"], outcome["duration_ms"]
    chain_mod._collect_payload_ids(payload, state.evidence_ids)
    hit_count = chain_mod._hit_count_from_payload(payload)
    if isinstance(payload.get("citations"), list):
        state.citations.extend(payload["citations"])
    state.steps.append({
        "tool": tool_name,
        "input": tool_input,
        "duration_ms": duration_ms,
        "hit_count": hit_count,
        "sub_query_id": sub_query_id,
        "use_graph": graph_flag,
        "summary": output[:2000],
    })
    state.evidence.append(f"{head}\n{output}")
    state.used_tool_calls += 1
    end_event = {
        "type": "tool_end",
        "tool": tool_name,
        "input": tool_input,
        "duration_ms": duration_ms,
        "hit_count": hit_count,
        "use_graph": graph_flag,
        "summary": output[:300],
        "result": chain_mod._tool_result_summary(tool_name, payload),
    }
    if sub_query_id is not None:
        end_event["sub_query_id"] = sub_query_id
    yield end_event
    yield {
        "__outcome__": {"output": output, "payload": payload, "hit_count": hit_count}
    }


async def _search_with_hops(
    state: WorkflowState,
    *,
    query: str,
    fallback_query: str,
    sub_query_id: int | None = None,
    max_hops: int = SUB_QUERY_MAX_HOPS,
    use_graph: bool | None = None,
) -> AsyncGenerator[dict[str, Any], None]:
    """轻量多跳取证。

    第 1 跳用 `query`；仅当首跳**零命中**时才用 `fallback_query` 补第 2 跳。
    与链式型（现有 ReAct 循环，后一跳依赖前一跳结果）不同，这里是"换检索式重试"的
    简化形态——用于并列型/综合型的子问题取证，真正的链式推理仍由 chain 工作流承担。
    """
    attempted: set[str] = set()
    hit_total = 0
    for hop in range(1, max_hops + 1):
        current = query if hop == 1 else fallback_query
        if not current or current in attempted:
            break
        attempted.add(current)
        outcome: dict[str, Any] | None = None
        async for event in _invoke_search(state, query=current, sub_query_id=sub_query_id, hop=hop, use_graph=use_graph):
            if "__outcome__" in event:
                outcome = event["__outcome__"]
            else:
                yield event
        if outcome is None:
            break
        hit_total += outcome["hit_count"] or 0
        if (outcome["hit_count"] or 0) > 0:
            break
    yield {"__hops__": hit_total}


async def _synthesize_sub_answer(
    state: WorkflowState,
    *,
    sub_query_text: str,
    evidence: list[str],
) -> str:
    """用统一合成器为单个子问题生成一段短答案。

    子答案只作为**证据**进入最终聚合合成，不直接展示给用户；
    引用仍由各子检索的原始 payload 承载，因此不存在"引用二跳穿透"问题。
    """
    canary = chain_mod.new_canary()
    messages = chain_mod._final_messages(
        sub_query_text,
        evidence,
        state.context.agent_code,
        state.chat_history,
        session_summary=state.context.session_summary,
        resolved_question=sub_query_text,
        canary=canary,
        capability_card=chain_mod.STATIC_CAPABILITY_CARD,
    )
    tier_model = resolve_tier_model(TIER_LARGE)
    llm = (
        get_langchain_llm(model=tier_model, module=MODULE_FINAL_ANSWER)
        if tier_model
        else get_langchain_llm(module=MODULE_FINAL_ANSWER)
    )
    try:
        response = await llm.ainvoke(messages)
    except Exception:
        logger.exception("Sub-answer synthesis failed for sub-query: %.60s", sub_query_text)
        return ""
    return chain_mod._clean_summary(str(response.content))







async def run_parallel_workflow(state: WorkflowState) -> AsyncGenerator[dict[str, Any], None]:
    """规划分解 + 并行取证。

    分类器已给出 ≥2 条子查询（合并调用，无额外成本）。聚合模式选择规则：

    - **证据级（默认）**：全部子问题各自单跳可答（qtype=simple）→ 并行检索后按
      sub_query_id 分组，单次合成。省 N-1 次 LLM 调用，引用直接挂 chunk。
    - **答案级**：任一子问题自身需要多跳（qtype=chain）→ 每个子问题各自 ≤2 跳取证并
      生成子答案，再做聚合合成。调用次数为 N+1，但每次调用专注度更高。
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

    if mode == "evidence":
        allowed = max(0, state.budget.max_tool_calls - state.used_tool_calls)
        planned = sub_queries[:allowed] if len(sub_queries) > allowed else sub_queries
        if not planned:
            state.escalate_to_chain = True
            state.escalation_reason = "并列型工具调用预算已耗尽"
            return
        if len(planned) < len(sub_queries):
            yield {
                "type": "budget_exhausted",
                "used": state.used_tool_calls,
                "limit": state.budget.max_tool_calls,
                "skipped": len(sub_queries) - len(planned),
            }
        inputs: list[tuple[Any, dict[str, Any]]] = []
        for sq in planned:
            tool_input = chain_mod._sanitize_tool_input(
                "search_documents", {"query": sq.query, "top_k": chain_mod.DEFAULT_SEARCH_TOP_K}, sq.query
            )
            inputs.append((sq, tool_input))
            yield {"type": "tool_start", "tool": "search_documents", "input": tool_input, "sub_query_id": sq.id,
                   "use_graph": effective_use_graph(sq, state.classification, state.context)}
        results = await asyncio.gather(
            *[
                chain_mod._invoke_search_tool(
                    state.tools, tool_input, use_graph=sub_query_use_graph(sq, state.classification)
                )
                for sq, tool_input in inputs
            ]
        )
        hit_total = 0
        zero_hit: list[tuple[Any, dict[str, Any]]] = []
        for (sq, tool_input), outcome in zip(inputs, results):
            output, payload, duration_ms = outcome["output"], outcome["payload"], outcome["duration_ms"]
            chain_mod._collect_payload_ids(payload, state.evidence_ids)
            hit_count = chain_mod._hit_count_from_payload(payload)
            hit_total += hit_count or 0
            if isinstance(payload.get("citations"), list):
                state.citations.extend(payload["citations"])
            graph_flag = effective_use_graph(sq, state.classification, state.context)
            state.steps.append({
                "tool": "search_documents",
                "input": tool_input,
                "duration_ms": duration_ms,
                "hit_count": hit_count,
                "sub_query_id": sq.id,
                "use_graph": graph_flag,
                "summary": output[:2000],
            })
            state.evidence.append(f"[子问题 {sq.id}｜{sq.query}]\n{output}")
            state.used_tool_calls += 1
            if not hit_count:
                zero_hit.append((sq, tool_input))
            yield {
                "type": "tool_end",
                "tool": "search_documents",
                "input": tool_input,
                "duration_ms": duration_ms,
                "hit_count": hit_count,
                "use_graph": graph_flag,
                "summary": output[:300],
                "result": chain_mod._tool_result_summary("search_documents", payload),
                "sub_query_id": sq.id,
            }
        for sq, first_input in zero_hit:
            if budget_exhausted(state):
                break
            fallback = state.question.strip()
            if not fallback or fallback == str(first_input.get("query") or "").strip():
                continue
            async for event in _invoke_search(state, query=fallback, sub_query_id=sq.id, hop=2, use_graph=sub_query_use_graph(sq, state.classification)):
                if "__outcome__" in event:
                    hit_total += event["__outcome__"].get("hit_count") or 0
                else:
                    yield event
        if hit_total == 0:
            state.escalate_to_chain = True
            state.escalation_reason = "并列型全部子问题检索零命中"
        return


    for sq in sub_queries:
        yield {"type": "sub_query_start", "id": sq.id, "query": sq.query, "qtype": sq.qtype}
        marker = len(state.evidence)
        async for event in _search_with_hops(
            state, query=sq.query, fallback_query=state.question, sub_query_id=sq.id,
            max_hops=state.budget.sub_query_max_hops,
            use_graph=sub_query_use_graph(sq, state.classification),
        ):
            if "__hops__" not in event:
                yield event
        sub_evidence = state.evidence[marker:]


        yield {
            "type": "aggregate_progress",
            "stage": "sub-answer",
            "sub_query_id": sq.id,
        }
        sub_answer = await _synthesize_sub_answer(state, sub_query_text=sq.query, evidence=sub_evidence)
        if sub_answer:
            state.evidence.append(


                f"[子问题 {sq.id} 的子结论]（子问题：{sq.query}）\n{sub_answer}"
            )
        yield {
            "type": "sub_query_end",
            "id": sq.id,
            "hit_count": sum(step.get("hit_count") or 0 for step in state.steps if step.get("sub_query_id") == sq.id),
            "answer": sub_answer,
        }
    if not any(step.get("hit_count") for step in state.steps):
        state.escalate_to_chain = True
        state.escalation_reason = "并列型全部子问题检索零命中"







_AGG_STOPWORDS: tuple[str, ...] = (
    "最大", "最小", "最多", "最少", "最高", "最短", "最深", "最重", "最厚", "最宽", "最早", "最晚",
    "排名", "排序", "降序", "升序", "前几名", "分别", "请问", "请列出", "列出",
    "几座", "几件", "几处", "几个", "多少座", "多少件", "多少处", "多少个", "多少",
    "哪座", "哪件", "哪处", "哪个", "哪些", "哪一", "一共", "总共", "合计", "总计", "共",
    "是", "的", "了", "吗", "呢", "和", "与", "及", "以及", "有", "包含", "包括",
    "？", "?", "，", ",", "。", ".",
)

_QUANTIFIER_RE = re.compile(
    r"[一二三四五六七八九十两0-9]+\s*(?:件|座|处|个|条|种|项|篇|批|名|位|次)"
)


def _bare_query(question: str) -> str:
    """把"尺寸最大的三件样品有哪些"压成"尺寸 样品"这类枚举友好检索式。

    第 2 轮全集收集用它扩大覆盖面（第 1 轮是原问题，两轮检索式不同才有意义）。
    纯规则实现，不额外消耗 LLM 调用。
    """
    text = question or ""
    text = _QUANTIFIER_RE.sub(" ", text)
    for word in _AGG_STOPWORDS:
        text = text.replace(word, " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text if len(text.replace(" ", "")) >= 2 else ""


def _entity_only_query(bare: str, existing: list[str]) -> str:
    """把"尺寸 样品"压成"样品"。

    研究模式放宽了聚合轮次（3 → 5），但去聚合词后只有两条检索式，多出的轮次是空的。
    这里再补一条**只留枚举对象**的更宽检索式，让加出来的预算真正换成召回覆盖面。
    纯规则实现，不额外消耗 LLM 调用；已出现过或词太短时返回空串（表示无新检索式）。
    """
    tokens = [token for token in (bare or "").split() if token]
    if len(tokens) < 2:
        return ""
    candidate = tokens[-1]
    if candidate in existing or len(candidate) < 2:
        return ""
    return candidate


def _collect_chunks(outputs: list[str], *, max_chunks: int = EXTRACT_MAX_CHUNKS) -> list[dict[str, Any]]:
    """按 chunk_id 去重、按 score 降序排列，产出参与抽取的片段清单。"""
    merged: dict[str, dict[str, Any]] = {}
    for output in outputs:
        payload = extract_json_object(output) or {}
        for item in payload.get("results") or []:
            if not isinstance(item, dict):
                continue
            chunk_id = str(item.get("chunk_id") or "")
            content = str(item.get("content") or "").strip()
            if not chunk_id or not content:
                continue
            if chunk_id in merged:
                continue
            merged[chunk_id] = {
                "chunk_id": chunk_id,
                "score": item.get("score") or 0.0,
                "content": content[:CHUNK_CONTENT_CHARS],
            }
    return sorted(merged.values(), key=lambda row: row["score"], reverse=True)[:max_chunks]


def _render_chunks(batch: list[dict[str, Any]]) -> str:
    return "\n\n".join(
        f"[{index}] {chunk['content']}" for index, chunk in enumerate(batch, start=1)
    )


def _build_extract_llm():
    model = resolve_tier_model(TIER_SMALL)
    base = (
        get_langchain_llm(temperature=0.0, model=model, module=MODULE_PLANNER)
        if model
        else get_langchain_llm(temperature=0.0, module=MODULE_PLANNER)
    )

    return bind_structured_json(
        base,
        schema_name="AggregateExtraction",
        schema=AGGREGATE_EXTRACT_SCHEMA,
    )


async def _extract_batch(batch: list[dict[str, Any]], target: str, timeout: float) -> list[dict[str, Any]] | None:
    """抽取一批片段。返回条目列表；返回 None 表示**技术失败**（异常或不可解析）。

    真实 chunk_id 由调用方按 index 映射回 batch —— 抽取模型只回序号，
    因此模型无法把编造的分块/文档 ID 带进引用链。
    """
    nonce = new_nonce()
    try:
        llm = _build_extract_llm()
        response = await asyncio.wait_for(
            llm.ainvoke(
                [
                    SystemMessage(content=AGGREGATE_EXTRACT_GUARD.render()),
                    HumanMessage(
                        content=PROMPT_REGISTRY.render(
                            AGGREGATE_EXTRACT.name,
                            target=wrap_data_block("target", target, nonce),
                            chunks=wrap_data_block("chunks", _render_chunks(batch), nonce),
                        )
                    ),
                ]
            ),
            timeout=timeout,
        )
        parsed = extract_json_object(str(response.content))
        if not parsed or not isinstance(parsed.get("items"), list):
            return None
        return parsed["items"]
    except Exception:
        logger.debug("Aggregate extraction failed for a batch", exc_info=True)
        return None


def _map_items(items: list[dict[str, Any]], batch: list[dict[str, Any]]) -> tuple[list[AggregateRecord], int]:
    """把抽取条目映射为契约对象；返回 (有效条目, 无效条目数)。

    index 越界、非数字、条目非字典一律计为无效（丢弃），
    这样模型编造序号只会损失该条，不会污染引用链。
    """
    records: list[AggregateRecord] = []
    invalid = 0
    for item in items:
        if not isinstance(item, dict):
            invalid += 1
            continue
        try:
            index = int(item.get("index"))
        except (TypeError, ValueError):
            invalid += 1
            continue
        if index < 1 or index > len(batch):
            invalid += 1
            continue
        raw_value = item.get("value")
        value: float | None = None
        try:
            value = float(raw_value) if raw_value is not None else None
        except (TypeError, ValueError):
            value = None
        records.append(
            AggregateRecord(
                chunk_id=str(batch[index - 1]["chunk_id"]),
                object=str(item.get("object") or "").strip(),
                field_name=str(item.get("field") or "").strip(),
                value=value,
                unit=str(item.get("unit") or "").strip(),
                note=str(item.get("note") or "").strip(),
            )
        )
    return records, invalid


async def _run_aggregation_pipeline(
    state: WorkflowState,
    *,
    question: str,
    synthesis: str | None,
    sub_query_id: int | None = None,
    use_graph: bool | None = None,
) -> AsyncGenerator[dict[str, Any], None]:
    """四段流水线：① 全集收集 ② 结构化抽取 ③ 确定性聚合 ④（合成由 chain 统一做）。"""

    queries = [question]
    bare = _bare_query(question)
    if bare and bare != question:
        queries.append(bare)
    if state.budget.aggregate_max_rounds > AGGREGATE_MAX_ROUNDS:
        entity_only = _entity_only_query(bare, queries)
        if entity_only:
            queries.append(entity_only)
    outputs: list[str] = []
    for round_index, query in enumerate(queries[:state.budget.aggregate_max_rounds], start=1):
        if budget_exhausted(state):
            yield {"type": "budget_exhausted", "used": state.used_tool_calls, "limit": state.budget.max_tool_calls,
                   "sub_query_id": sub_query_id}
            break
        tool_input = chain_mod._sanitize_tool_input(
            "search_documents",
            {"query": query, "top_k": state.budget.aggregate_top_k},
            query,
            top_k_max=state.budget.aggregate_top_k,
        )
        graph_flag = (
            bool(use_graph) if use_graph is not None
            else bool(getattr(state.context, "use_graph", False))
        )
        start_event = {"type": "tool_start", "tool": "search_documents", "input": tool_input, "round": round_index,
                       "use_graph": graph_flag}
        if sub_query_id is not None:
            start_event["sub_query_id"] = sub_query_id
        yield start_event
        outcome = await chain_mod._invoke_search_tool(state.tools, tool_input, use_graph=use_graph)
        output, payload, duration_ms = outcome["output"], outcome["payload"], outcome["duration_ms"]
        chain_mod._collect_payload_ids(payload, state.evidence_ids)
        hit_count = chain_mod._hit_count_from_payload(payload)
        if isinstance(payload.get("citations"), list):
            state.citations.extend(payload["citations"])
        state.steps.append({
            "tool": "search_documents",
            "input": tool_input,
            "duration_ms": duration_ms,
            "hit_count": hit_count,
            "sub_query_id": sub_query_id,
            "round": round_index,
            "use_graph": graph_flag,
            "summary": output[:2000],
        })
        state.evidence.append(f"[全集收集 第 {round_index} 轮｜{query}]\n{output}")
        state.used_tool_calls += 1
        outputs.append(output)
        end_event = {
            "type": "tool_end",
            "tool": "search_documents",
            "input": tool_input,
            "duration_ms": duration_ms,
            "hit_count": hit_count,
            "use_graph": graph_flag,
            "summary": output[:300],
            "result": chain_mod._tool_result_summary("search_documents", payload),
        }
        if sub_query_id is not None:
            end_event["sub_query_id"] = sub_query_id
        yield end_event
        if not hit_count:
            break

    chunks = _collect_chunks(outputs, max_chunks=state.budget.extract_max_chunks)
    yield {
        "type": "aggregate_progress",
        "stage": "collect",
        "rounds": len(outputs),
        "chunks": len(chunks),
        "sub_query_id": sub_query_id,
    }
    if not chunks:
        state.escalate_to_chain = True
        state.escalation_reason = "聚合型全集收集零命中"
        return


    rule = parse_aggregation_rule(synthesis, question)
    target = "；".join(part for part in (question, synthesis or "") if part)
    timeout = float(chain_mod.get_settings().classifier_timeout_seconds)
    batches = [chunks[i:i + EXTRACT_BATCH_SIZE] for i in range(0, len(chunks), EXTRACT_BATCH_SIZE)]
    records: list[AggregateRecord] = []
    invalid_total = 0
    failed_batches = 0
    for batch_index, batch in enumerate(batches, start=1):
        yield {"type": "aggregate_progress", "stage": "extract", "batch": batch_index, "batches": len(batches),
               "sub_query_id": sub_query_id}
        items = await _extract_batch(batch, target, timeout)
        if items is None:
            failed_batches += 1
            continue
        mapped, invalid = _map_items(items, batch)
        records.extend(mapped)
        invalid_total += invalid
    failure_rate = failed_batches / len(batches) if batches else 1.0
    yield {
        "type": "aggregate_progress",
        "stage": "extract-done",
        "records": len(records),
        "invalid": invalid_total,
        "failed_batches": failed_batches,
        "failure_rate": round(failure_rate, 3),
        "sub_query_id": sub_query_id,
    }

    if failure_rate > EXTRACT_FAILURE_CEILING:
        state.escalate_to_chain = True
        state.escalation_reason = f"聚合型抽取失败率 {failure_rate:.0%} 超过 {EXTRACT_FAILURE_CEILING:.0%} 阈值"
        return

    if not records:
        state.escalate_to_chain = True
        state.escalation_reason = "聚合型未抽取到任何可用条目"
        return


    result = aggregate_records(records, rule)
    yield {
        "type": "aggregate_progress",
        "stage": "aggregate",
        "op": result.op,
        "total": result.total,
        "groups": len(result.groups),
        "comparable": result.comparable,
        "warnings": result.warnings,
        "sub_query_id": sub_query_id,
    }
    header = f"[聚合结果｜子问题 {sub_query_id}]" if sub_query_id is not None else "[聚合结果]"
    lines = [header, result.described, "", result.table]
    if result.warnings:
        lines.append("")
        lines.extend(f"限制：{warning}" for warning in result.warnings)
    lines.append("")
    lines.append("引用出处：上述名次对应的原始片段见本对话的「全集收集」证据块。")
    state.evidence.append("\n".join(lines))


async def run_aggregate_workflow(state: WorkflowState) -> AsyncGenerator[dict[str, Any], None]:
    """聚合型入口：用原问题与分类器的 synthesis 规则驱动聚合流水线。"""
    yield {"type": "sub_queries", "workflow": "aggregate", "mode": "aggregate",
           "items": [], "synthesis": state.classification.synthesis or ""}
    async for event in _run_aggregation_pipeline(
        state,
        question=state.question,
        synthesis=state.classification.synthesis,
    ):
        yield event







async def _run_sub_query(
    state: WorkflowState,
    sub_query: Any,
    *,
    depth: int,
) -> AsyncGenerator[dict[str, Any], None]:
    """层级分发的最小实现。

    子问题类型 → 取证方式：
    - simple：单跳检索；
    - chain：≤2 跳取证（换检索式重试）；
    - parallel：没有自身分解计划，按 chain 处理；
    - aggregate：走迷你聚合流水线（问题级规则解析）。

    `depth >= MAX_RECURSION_DEPTH` 时一律按 chain 处理，保证递归深度 ≤2。
    """
    qtype = sub_query.qtype if depth < MAX_RECURSION_DEPTH else "chain"
    sub_graph_flag = sub_query_use_graph(sub_query, state.classification)
    if qtype == "aggregate":
        async for event in _run_aggregation_pipeline(
            state,
            question=sub_query.query,
            synthesis=None,
            sub_query_id=sub_query.id,
            use_graph=sub_graph_flag,
        ):
            yield event
        return
    max_hops = 1 if qtype == "simple" else state.budget.sub_query_max_hops
    async for event in _search_with_hops(
        state,
        query=sub_query.query,
        fallback_query=state.question,
        sub_query_id=sub_query.id,
        max_hops=max_hops,
        use_graph=sub_graph_flag,
    ):
        if "__hops__" not in event:
            yield event


async def run_composite_workflow(state: WorkflowState) -> AsyncGenerator[dict[str, Any], None]:
    """层级分发：子问题各带 qtype 进对应取证子流程，必然做答案级聚合。"""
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
    for sub_query in sub_queries:
        yield {"type": "sub_query_start", "id": sub_query.id, "query": sub_query.query, "qtype": sub_query.qtype}
        marker = len(state.evidence)
        async for event in _run_sub_query(state, sub_query, depth=state.depth + 1):
            yield event
        sub_evidence = state.evidence[marker:]
        yield {
            "type": "aggregate_progress",
            "stage": "sub-answer",
            "sub_query_id": sub_query.id,
        }
        sub_answer = await _synthesize_sub_answer(state, sub_query_text=sub_query.query, evidence=sub_evidence)
        if sub_answer:

            state.evidence.append(f"[子问题 {sub_query.id} 的子结论]（子问题：{sub_query.query}）\n{sub_answer}")
        yield {
            "type": "sub_query_end",
            "id": sub_query.id,
            "hit_count": sum(step.get("hit_count") or 0 for step in state.steps if step.get("sub_query_id") == sub_query.id),
            "answer": sub_answer,
        }
    if not any(step.get("hit_count") for step in state.steps):
        state.escalate_to_chain = True
        state.escalation_reason = "综合型全部子问题检索零命中"
