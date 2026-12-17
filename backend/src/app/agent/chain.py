"""Agentic RAG 编排：LangGraph ReAct 多跳取证。"""

from __future__ import (
    annotations,
)

import asyncio
import contextvars
from contextvars import ContextVar
import json
import logging
import re
import time
from collections.abc import (
    AsyncGenerator,
    Iterable,
)
from typing import Any, Literal

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
)
from pydantic import (
    BaseModel,
    Field,
)

from app.agent.budget import (
    ToolBudget,
    resolve_tool_budget,
)
from app.agent.classifier import (
    DEPTH_BRIEF,
    DEPTH_DETAILED,
    Classification,
    classify_question,
    effective_route,
    log_shadow_comparison,
    sub_query_use_graph,
)
from app.agent.context import (
    DEFAULT_USE_GRAPH,
    AgentContext,
)
from app.agent.evidence_pool import (
    EvidencePool,
)
from app.agent.gate_misroute import (
    run_gate_misroute_check,
)
from app.agent.history_requirements import (
    resolve_requirements_block,
    start_requirements_task,
)
from app.agent.injection_guard import (
    REJECTION_ANSWER,
    detect_injection,
)
from app.agent.llm import (
    MODULE_CONTEXT_RESOLVE,
    MODULE_FINAL_ANSWER,
    MODULE_LIGHT_GATE,
    MODULE_QUALITY_GATE,
    MODULE_QUERY_REWRITE,
    TIER_LARGE,
    TIER_SMALL,
    bind_structured_json,
    get_langchain_llm,
    resolve_tier_model,
)
from app.agent.llm_fallback import (
    MODEL_UNAVAILABLE_MESSAGE,
    ModelUnavailableError,
    ainvoke_with_fallback,
    astream_with_fallback,
)
from app.agent.role_contracts import (
    ROLE_CONTRACTS,
    get_role_contract,
)
from app.agent.route_error import (
    RecheckTarget,
    execution_recheck_targets,
    zero_hit_sub_queries,
)
from app.agent.route_error import (
    alt_query_for as route_error_alt_query,
)
from app.agent.structure_validator import (
    SKELETON_CHAIN,
    determine_skeleton,
    validate_structure,
)
from app.agent.text_utils import (
    extract_json_object,
    format_history_text,
)
from app.agent.tools import (
    engine_use_graph_override,
    get_agent_tools,
)
from app.agent.workflow_misroute import (
    run_workflow_misroute_check,
)
from app.core.config import get_settings
from app.core.observability import (
    current_trace_id,
    observe,
    observe_stream,
    trace_workflow_event,
    update_trace_attributes,
    set_trace_metadata,
)
from app.prompts import (
    CONTEXT_RESOLVE,
    FINAL_ANSWER,
    LIGHT_GATE,
    LIGHT_GATE_GUARD,
    QUALITY_GATE,
    QUALITY_GATE_GUARD,
    QUERY_REWRITE,
    REWRITE_VERIFY,
    TOOL_INTENT,
)
from app.prompts.fencing import (
    CANARY_GUARD_LINE,
    OUTPUT_STRIP_TOKENS,
    new_canary,
    new_nonce,
    sanitize_untrusted_text,
    wrap_data_block,
)
from app.prompts.registry import PROMPT_REGISTRY
from app.agent.skills.renderer import (
    OutputSkillContext,
    apply_output_skills,
    prepare_output_skills,
    route_output_skills,
)
from app.agent.skills.resolver import resolve_skills

logger = logging.getLogger(__name__)


class QualityGateDecision(BaseModel):
    """质量门控的结构化输出契约。"""

    sufficient: bool
    quality: float
    next_tool: Literal[
        "finish", "search_documents", "open_document", "find_in_document",
        "graph_query", "image_search",
    ]
    next_input: dict[str, Any] = Field(default_factory=dict)
    reason: str


class LightGateDecision(BaseModel):
    """简单型快路径的轻量门控契约：只判相关性 + 放行/拦截。"""

    sufficient: bool = False
    quality: float = 0.0
    reason: str = ""


MAX_TOOL_CALLS = 6


_CONVERSATION_META_QUESTION_RE = re.compile(
    r"上一个问题|上一条消息|上一轮对话|最后一次提问"
    r"|我(?:刚才|刚刚|之前|上次|前面)?(?:问|提|说)[了过]什么|我(?:问|提|说)过什么"
    r"|我们(?:刚才|刚刚|之前|前面)?(?:聊|说|讨论)了什么"
    r"|你(?:刚才|刚刚|之前|上次)?(?:说|回答)了什么"
    r"|(?:重复|再说|复述)(?:一遍|一下|一次)?我(?:刚才|刚刚|上次)?(?:问|说)的"
)


def _is_conversation_meta_question(question: str) -> bool:
    """判断是否为询问对话本身的元问题（上一个问题/聊了什么/重复提问等）。"""
    return bool(question) and bool(_CONVERSATION_META_QUESTION_RE.search(question))


def _is_pure_conversation_meta_question(question: str) -> bool:
    """判断是否为"纯"元问题：整句除元问题片段外无实质内容。

    守卫粒度（2026-09-20 改造，见 docs/agent-context-resolve-mixed-meta-guard.md）：
    混合问题（元问题片段 + 检索/指代子句）不再整体跳过补全——剥离元问题片段后，
    残留含专业实体词或指代/省略线索即视为混合句，交由补全器正常消解；
    元问题子句的剥离由门控分组负责（INTENT_GATE 判定边界第 2 条，现状能力）。
    取向是"只放开明确含实质信号的句子"，其余保持现状行为（跳过）——最小改动、零回归。
    """
    text = (question or "").strip()
    if not _is_conversation_meta_question(text):
        return False
    residue = _CONVERSATION_META_QUESTION_RE.sub("", text)
    residue = residue.strip("，,、。！!？?；;：: \t\n\r")
    if not residue:
        return True
    has_substantive_signal = any(
        term in residue for term in (*_DOMAIN_EVIDENCE_TERMS, *_COREFERENCE_CUES)
    )
    return not has_substantive_signal





_RESOURCE_SCOPE_META_QUESTION_RE = re.compile(
    r"有哪些(?:资料|文献|内容|知识库|数据库|库)|有什么(?:资料|文献|内容|知识库|数据库|库)"
    r"|(?:资料|语料|数据|文献|收录)(?:的)?范围"
    r"|能查(?:什么|哪些|些什么)|可以查(?:什么|哪些)|可查(?:什么|哪些)"
    r"|能(?:检索|搜|翻)(?:什么|哪些)|支持(?:查|检索|查询)(?:什么|哪些)"
    r"|(?:一共|总共|都)?有(?:哪些|几个|多少)(?:个)?(?:知识库|文献库|数据库|库)"
    r"|你(?:这里|这儿|们)(?:都)?(?:有|能|可以|支持)(?:什么|哪些|做什么)"
    r"|你(?:能|可以)(?:帮(?:我|你)?)?做(?:什么|哪些)"
)


_DOMAIN_EVIDENCE_TERMS = (
    "项目A", "专题", "重点项目", "专业", "项目", "建筑", "设施", "金属",
    "材料", "制品", "文献", "页码", "分期", "测年", "区域甲", "手工业", "车间",
)



_DIRECT_ALLOWED_RE = re.compile(
    r"[\s\W]*(?:你好|您好|hi|hello|嗨|哈喽|在吗|早上好|下午好|晚上好"
    r"|你是谁|你叫什么(?:名字)?|介绍一下你自己|自我介绍"
    r"|怎么用|怎么使用|使用说明|使用帮助|帮助|谢谢|感谢|多谢|再见|拜拜)"
    r"[\s\W]*",
    flags=re.IGNORECASE,
)


def _is_resource_scope_meta_question(question: str) -> bool:
    """判断是否为询问系统资料范围与能力的元问题。"""
    return bool(question) and bool(_RESOURCE_SCOPE_META_QUESTION_RE.search(question))


def _requires_corpus_evidence(question: str) -> bool:
    """判断问题是否必须走语料检索取证。

    仅以下三种情形允许免检索（direct）：
    1. 整句只是问候/身份/使用帮助/致谢告别；
    2. 询问"对话本身"的元问题（答案在历史消息里）；
    3. 命中不了任何领域关键词的通用问题（由最终合成的能力卡负责拒答）。

    其余问题——尤其是命中领域关键词却被误判成 direct 的——必须检索。
    """
    text = (question or "").strip()
    if not text:
        return False
    if _is_conversation_meta_question(text):
        return False
    if _is_resource_scope_meta_question(text):
        return False
    if _DIRECT_ALLOWED_RE.fullmatch(text):
        return False
    return any(term in text for term in _DOMAIN_EVIDENCE_TERMS)


def _apply_direct_guard(plan: dict[str, Any], question: str) -> dict[str, Any]:
    """direct 不再是不可撤销的终态：误判的 direct 升级为检索路由。

    只改路由与来源标记，不改写用户问题，改动对 SSE 事件流可见（source=direct-guard），
    便于线上观察守卫触发率。
    """
    if plan.get("route") != "direct" or not _requires_corpus_evidence(question):
        return plan
    guarded = dict(plan)
    guarded["route"] = "search_documents"
    guarded["query"] = str(plan.get("query") or question).strip() or question
    guarded["reason"] = (
        f"direct 守卫：该问题需要语料证据，已升级为文献检索（原判：{plan.get('reason') or '未给出理由'}）"
    )
    guarded["confidence"] = max(float(plan.get("confidence") or 0.0), 0.6)
    guarded["source"] = "direct-guard"
    return guarded




INTENT_TIMEOUT_SECONDS = 30
CONTEXT_RESOLVE_TIMEOUT_SECONDS = 25
REWRITE_TIMEOUT_SECONDS = 20
REWRITE_VERIFY_TIMEOUT_SECONDS = 15


WORKFLOW_MODES = ("legacy", "shadow", "active")

PHASE_D_WORKFLOWS = ("parallel", "aggregate", "composite")




def _workflow_mode() -> str:
    mode = str(get_settings().agent_workflow_mode or "legacy").strip().lower()
    return mode if mode in WORKFLOW_MODES else "legacy"




INTENT_GATE_MODES = ("off", "shadow", "active")


def _intent_gate_mode() -> str:
    gate = str(getattr(get_settings(), "agent_intent_gate", "off") or "off").strip().lower()
    return gate if gate in INTENT_GATE_MODES else "off"





AGGREGATE_GRAPH_MODES = ("off", "shadow", "active")


def _aggregate_graph_mode() -> str:
    mode = str(getattr(get_settings(), "agent_aggregate_graph_mode", "off") or "off").strip().lower()
    return mode if mode in AGGREGATE_GRAPH_MODES else "off"







COMPOSITE_GRAPH_MODES = ("off", "shadow", "active")


def _composite_graph_mode() -> str:
    mode = str(getattr(get_settings(), "agent_composite_graph_mode", "off") or "off").strip().lower()
    return mode if mode in COMPOSITE_GRAPH_MODES else "off"








PARALLEL_GRAPH_MODES = ("off", "shadow", "active")


def _parallel_graph_mode() -> str:
    mode = str(getattr(get_settings(), "agent_parallel_graph_mode", "off") or "off").strip().lower()
    return mode if mode in PARALLEL_GRAPH_MODES else "off"




INTAKE_GRAPH_MODES = ("off", "shadow", "active")


def _intake_graph_mode() -> str:
    mode = str(getattr(get_settings(), "agent_intake_graph_mode", "off") or "off").strip().lower()
    return mode if mode in INTAKE_GRAPH_MODES else "off"







INTENT_CONFIRM_MODES = ("off", "shadow", "active")


def _intent_confirm_mode() -> str:
    mode = str(getattr(get_settings(), "agent_intent_confirm_mode", "off") or "off").strip().lower()
    return mode if mode in INTENT_CONFIRM_MODES else "off"




GATE_CONFIDENCE_FLOOR_REF = 0.6


def _shadow_intent_confirm_stats(
    message: str,
    gate_result: Any,
    gate_active: bool,
) -> None:
    """统计"若开启确认，这次会不会打断用户"。

    **这是阶段 2 的强制前置**，也是踩过坑的地方：原判据（`confidence < 阈值`）
    被实测证伪——模型自报置信度只取 0.9/0.95/0.98/0.99，恒高于阈值，功能因此
    "请求正常、日志无错、永不触发"。现在判据是 `split_uncertain`（或低置信），
    本函数必须与 `hitl.should_confirm` 保持同口径，否则影子数据会给出误导性的
    "零触发"结论，把已经修好的功能再次误判为死代码。

    子句数刻意改用与门控同源的 `split_clauses`：此前用 `message.split("？")`
    近似，日志里的子句数与门控实际看到的清单可以不一致。
    """
    try:
        from app.agent.intent_gate import (
            split_clauses,
        )

        threshold = float(getattr(get_settings(), "intent_confirm_confidence_threshold", 0.75) or 0.75)
        decision = str(getattr(gate_result, "decision", "") or "")
        confidence = float(getattr(gate_result, "confidence", 0.0) or 0.0)
        uncertain = bool(getattr(gate_result, "split_uncertain", False))
        would_confirm = bool(
            gate_active and decision == "mixed" and (uncertain or confidence < threshold)
        )




        suppressed_uncertain = bool(gate_active and uncertain and decision != "mixed")
        logger.info(
            "intent confirm shadow | would_confirm=%s | uncertain=%s | suppressed_uncertain=%s "
            "| decision=%s conf=%.3f | threshold=%.2f floor=%.2f | uncertain_clauses=%s "
            "| clauses=%d | question=%.60s",
            would_confirm,
            uncertain,
            suppressed_uncertain,
            decision or "none",
            confidence,
            threshold,
            GATE_CONFIDENCE_FLOOR_REF,
            list(getattr(gate_result, "uncertain_clauses", None) or []),
            len(split_clauses(message)),
            str(message or ""),
        )
    except Exception:
        logger.debug("intent confirm shadow stats failed", exc_info=True)


FIRST_TOOL_ROUTES = {"direct", "list_kbs", "search_documents", "graph_query", "image_search"}



FOLLOWUP_TOOL_ROUTES = {"search_documents", "open_document", "find_in_document", "graph_query", "image_search"}
TOOL_INPUT_FIELDS = {
    "list_kbs": set(),
    "search_documents": {
        "query", "kb_id", "material_type", "year_from", "year_to", "mode",
        "fusion_strategy", "rerank_top_k", "top_k",




    },
    "open_document": {"document_id", "line", "window_size"},
    "find_in_document": {"document_id", "patterns", "use_regex", "case_sensitive", "max_windows", "window_size", "from_line"},
    "graph_query": {"query", "kb_id", "top_k"},
    "image_search": {"query"},
}



STATIC_CAPABILITY_CARD = (
    '本系统"AtlasRAG"是基于用户文档的知识问答系统，'
    "资料范围为专业调查报告、调查简报、研究论著与相关资料。"
    "服务范围仅限当前知识库涵盖的主题。"
    "本次未能取得实时资料清单，因此不得编造知识库名称、数量或文献范围；"
    '用户若询问有哪些资料，可提示其重新询问"你这里有哪些资料"。'
)


TOOL_INTENT_PROMPT = TOOL_INTENT.template
QUALITY_GATE_PROMPT = QUALITY_GATE.template
FINAL_ANSWER_PROMPT = FINAL_ANSWER.template
REWRITE_PROMPT = QUERY_REWRITE.template
CONTEXT_RESOLVE_PROMPT = CONTEXT_RESOLVE.template

ROLE_INSTRUCTIONS = {
    agent_code: contract.response_style
    for agent_code, contract in ROLE_CONTRACTS.items()
}

def _history_text(chat_history: list[dict] | None, limit: int = 6) -> str:

    return format_history_text(chat_history, limit)



_extract_json_object = extract_json_object


def _heuristic_tool_intent(question: str) -> dict[str, Any]:
    """LLM 路由失败时的保守兜底，对应参考项目的 heuristic fallback。"""
    query = question.strip()
    if _is_resource_scope_meta_question(query):
        return {
            "route": "list_kbs",
            "query": query,
            "reason": "询问系统资料范围，需读取实时知识库清单",
            "confidence": 0.95,
            "source": "heuristic",
        }
    if any(
        keyword in query
        for keyword in ("图片", "图像", "照片", "外观", "纹样", "视觉材料")
    ):
        return {
            "route": "image_search",
            "query": query,
            "reason": "问题明确需要视觉材料",
            "confidence": 0.75,
            "source": "heuristic",
        }
    if any(term in query for term in _DOMAIN_EVIDENCE_TERMS):
        return {
            "route": "search_documents",
            "query": query,
            "reason": "问题涉及本项目专业语料事实",
            "confidence": 0.9,
            "source": "heuristic",
        }
    if _DIRECT_ALLOWED_RE.fullmatch(query):
        return {
            "route": "direct",
            "query": query,
            "reason": "问候或身份介绍不需要语料证据",
            "confidence": 0.9,
            "source": "heuristic",
        }
    return {
        "route": "direct",
        "query": query,
        "reason": "未识别出必须使用本项目工具的语料证据需求",
        "confidence": 0.55,
        "source": "heuristic",
    }


async def _plan_tool_intent(
    question: str,
    chat_history: list[dict] | None,
) -> dict[str, Any]:
    """第一层 LLM 工具路由；超时或失败时使用规则兜底。

    两条确定性前置守卫（零 LLM 成本，先于模型判定）：
    1. 资料范围类元问题 → 直接短路到 list_kbs，不再依赖四路分类；
    2. direct 可撤销 → 领域问题被误判为 direct 时强制升级为检索。
    """
    if _is_resource_scope_meta_question(question):
        return {
            "route": "list_kbs",
            "query": question,
            "reason": "询问系统资料范围，需读取实时知识库清单",
            "confidence": 1.0,
            "source": "meta-regex",
        }
    try:
        intent_prompt = PROMPT_REGISTRY.render(
            TOOL_INTENT.name,
            history=_history_text(chat_history) or "（无）",
            question=question,
        )
        intent_prompt = await _mount_stage_skills("retrieve_route", question, intent_prompt, slot="tool_intent")
        response = await ainvoke_with_fallback(
            intent_prompt,
            builder=get_langchain_llm,
            stage="tool_intent",
            temperature=0.0,
            per_attempt_timeout=INTENT_TIMEOUT_SECONDS,
        )
        parsed = _extract_json_object(str(response.content))
        route = str(parsed.get("route", "")).strip() if parsed else ""
        if route not in FIRST_TOOL_ROUTES:
            raise ValueError(f"invalid route: {route}")
        query = str(parsed.get("query") or question).strip() or question
        try:
            confidence = max(0.0, min(float(parsed.get("confidence", 0.5)), 1.0))
        except (TypeError, ValueError):
            confidence = 0.5
        return _apply_direct_guard({
            "route": route,
            "query": query,
            "reason": str(parsed.get("reason") or "已完成工具意图路由").strip(),
            "confidence": confidence,
            "source": "llm",
        }, question)
    except asyncio.TimeoutError:
        logger.warning(
            "Tool intent routing timed out after %ss (LLM endpoint too slow), falling back to heuristic",
            INTENT_TIMEOUT_SECONDS,
        )
        return _apply_direct_guard(_heuristic_tool_intent(question), question)
    except Exception:
        logger.debug("Tool intent routing failed, falling back to heuristic", exc_info=True)
        return _apply_direct_guard(_heuristic_tool_intent(question), question)


def _plan_from_classification(classification: Classification, question: str) -> dict[str, Any]:
    """把六类工作流分类结果翻译成既有的 plan 结构，供下游流程无缝复用。

    meta 进一步区分：问候/身份类走 direct（静态 FAQ，零检索），
    资料范围类走 list_kbs（实时库清单）——与 的元对话口径一致。
    其余类型（simple / chain，以及 尚未交付的复杂型）统一从
    search_documents 起步，never-direct 原则不变。
    """
    qtype = classification.qtype
    query = str(classification.sub_queries[0].query).strip() if classification.sub_queries else question
    if qtype == "meta":
        if _DIRECT_ALLOWED_RE.fullmatch(question.strip()):
            route = "direct"
            reason = classification.reason or "问候或身份类问题，无需检索专业语料"
        else:
            route = "list_kbs"
            reason = classification.reason or "询问系统资料范围，读取实时知识库清单"
        query = question
    else:
        route = effective_route(classification)
        reason = classification.reason or "按工作流类型选择检索入口"
    return {
        "route": route,
        "query": query,
        "reason": reason,
        "confidence": classification.confidence,
        "source": "classifier",
        "workflow": qtype,
    }






DEFAULT_SEARCH_TOP_K = 10


def _sanitize_tool_input(tool_name: str, raw_input: Any, fallback_query: str, top_k_max: int = 12) -> dict[str, Any]:
    if not isinstance(raw_input, dict):
        raw_input = {}
    allowed = TOOL_INPUT_FIELDS.get(tool_name, set())
    clean = {key: value for key, value in raw_input.items() if key in allowed and value is not None}
    if "query" in allowed:
        query = str(clean.get("query") or fallback_query).strip() or fallback_query
        clean["query"] = query
    if tool_name == "search_documents":
        try:



            clean["top_k"] = max(1, min(int(clean.get("top_k", DEFAULT_SEARCH_TOP_K)), max(1, top_k_max)))
        except (TypeError, ValueError):
            clean["top_k"] = DEFAULT_SEARCH_TOP_K
    if tool_name == "graph_query":
        try:
            clean["top_k"] = max(1, min(int(clean.get("top_k", 8)), 12))
        except (TypeError, ValueError):
            clean["top_k"] = 8
    return clean


def _tool_signature(tool_name: str, tool_input: dict[str, Any]) -> str:
    return f"{tool_name}:{json.dumps(tool_input, ensure_ascii=False, sort_keys=True, default=str)}"


def _slim_tool_output_for_evidence(output: str, payload: dict[str, Any]) -> str:
    """检索类工具输出的瘦身视图（2026-10-26 上下文压缩）。

    两刀，都只砍"对模型零信息"的部分：
    1. 每条检索结果剔除值为 None 的字段——检索 payload 是全字段序列化，文档分块
       的图谱/佐证字段几乎恒为 None，15+ 个 `"key": null` × top_k=10 纯属 JSON 噪声；
    2. 顶层 citations 数组移出证据文本——引用的编号映射由系统提示的 citation_index
       单独承担（逐条 marker 清单），证据里再带一份**无编号** citations 属纯重复
       （模型无法把无编号条目映射到正文 [N] 标记）。

    只作用于**喂给模型与证据链的文本**；`payload`（完整版）单独返回，引用抽取、
    可信 ID 收集、tool_end 事件摘要全部不受影响。解析失败/非检索形态原样返回。
    """
    if not isinstance(payload, dict) or not isinstance(payload.get("results"), list):
        return output
    slim_results: list[Any] = []
    for item in payload["results"]:
        if isinstance(item, dict):
            slim_results.append({key: value for key, value in item.items() if value is not None})
        else:
            slim_results.append(item)
    slim = {key: value for key, value in payload.items() if key != "citations"}
    if "citations" in payload:
        slim["citations_moved_to_index"] = len(payload["citations"]) if isinstance(payload["citations"], list) else True
    slim["results"] = slim_results
    return json.dumps(slim, ensure_ascii=False, default=str)


async def _invoke_agent_tool(tool_name: str, tools: dict[str, Any], tool_input: dict[str, Any]) -> dict[str, Any]:
    """执行一次工具调用，返回 {output, payload, duration_ms}。

    工具失败时降级为错误 JSON 输出——该输出仍会喂给门控与证据链，
    使流程可以据此判断"是否需要换一条检索式"，而不是直接中断请求。
    `output`（喂给门控与证据链）经瘦身视图处理；`payload`（完整版）供引用抽取
    与可信 ID 收集，两者从同一份原始输出分叉（2026-10-26 上下文压缩）。
    """
    started = time.monotonic()
    try:
        output = str(await tools[tool_name].ainvoke(tool_input))
    except Exception as exc:
        logger.exception("Agent tool %s failed", tool_name)
        output = json.dumps({"error": str(exc)}, ensure_ascii=False)
    duration_ms = int((time.monotonic() - started) * 1000)
    payload = _extract_json_object(output) or {}
    if not payload and output.lstrip().startswith("{"):



        logger.warning(
            "Agent tool %s output looks like JSON but failed to parse "
            "(%d chars; head=%.100r; tail=%.100r): citations/hit_count/trusted-ids lost",
            tool_name, len(output), output[:100], output[-100:],
        )
    if payload and bool(getattr(get_settings(), "evidence_payload_slim", True)):
        output = _slim_tool_output_for_evidence(output, payload)
    return {"output": output, "payload": payload, "duration_ms": duration_ms}


async def _invoke_search_tool(
    tools: dict[str, Any],
    tool_input: dict[str, Any],
    *,
    use_graph: bool | None = None,
) -> dict[str, Any]:
    """执行一次 search_documents，可按子查询粒度覆盖图谱通道开关（2026-10-04 重构）。

    覆盖经 ContextVar 传入工具闭包（tools.engine_use_graph_override），**不改
    `_invoke_agent_tool` 签名**——测试对它的 monkeypatch 不受影响；asyncio.gather
    并发下各任务持有独立上下文副本，覆盖互不串扰。收权语义不变：开关由工作流代码
    按分类器子查询判定（sub_queries[].needs_graph）传入，模型不可见、不可改写。
    use_graph=None 时与 `_invoke_agent_tool("search_documents", ...)` 逐字等价。
    """
    if use_graph is None:
        return await _invoke_agent_tool("search_documents", tools, tool_input)
    with engine_use_graph_override(use_graph):
        return await _invoke_agent_tool("search_documents", tools, tool_input)


def _dedupe_citations(citations: list[dict]) -> list[dict]:
    seen: set[str] = set()
    unique: list[dict] = []
    for item in citations:
        key = str(item.get("triple_id") or item.get("chunk_id") or item.get("document_id") or item)
        if key not in seen:
            seen.add(key)
            unique.append(item)
    return unique




CITATION_INDEX_MAX = 40
CITATION_INDEX_SNIPPET_CHARS = 60
_CITATION_MARKER_RE = re.compile(r"\[(\d{1,3})\]")


def _assign_citation_markers(citations: list[dict]) -> list[dict]:
    """给引用条目挂上 1-based marker。次序即 `_dedupe_citations` 的结果次序。

    marker 是正文 `[N]` 与引用区条目之间唯一的绑定键。两侧都在去重后的同一份
    列表上计算，因此合成侧与过滤侧必然得到同一套编号。
    """
    return [{**item, "marker": index} for index, item in enumerate(citations, start=1)]


def _citation_index_text(citations: list[dict]) -> str:
    """把引用条目渲染成"编号. 标题｜章节｜片段摘要"的单行清单。

    只给模型看得懂的溯源线索（标题/章节/片段），不给内部 ID——正文禁止出现 ID，
    编号是唯一允许的引用标识。
    """
    lines: list[str] = []
    for item in citations[:CITATION_INDEX_MAX]:
        title = str(item.get("title") or "").strip() or "未知来源"
        if item.get("candidate_type") == "graph_triple":
            title = f"图谱关系：{str(item.get('triple_statement') or title).strip()}"
        section = str(item.get("section") or "").strip()
        snippet = str(item.get("matched_content") or item.get("content") or "")
        snippet = " ".join(snippet.split())[:CITATION_INDEX_SNIPPET_CHARS]
        parts = [title]
        if section and section != title:
            parts.append(section)
        if snippet:
            parts.append(snippet)
        lines.append(f"{item.get('marker')}. " + "｜".join(parts))
    return "\n".join(lines)


def _dedupe_citations_by_document(citations: list[dict]) -> list[dict]:
    """视图层降维：同一 document_id 的多分块只留首次出现的那条（次序不变）。

    只用于 fail-open 兜底——正轨路径的编号绑定必须在逐 chunk 粒度上成立，
    此处合并的是"用户看到的条目数"，不是底层去重键（`_dedupe_citations` 键仍为 chunk_id）。
    """
    seen: set[str] = set()
    unique: list[dict] = []
    for item in citations:
        key = str(item.get("document_id") or item.get("title") or item.get("chunk_id") or item)
        if key not in seen:
            seen.add(key)
            unique.append(item)
    return unique


CITATION_FAILOPEN_MAX = 6


def _select_cited_citations(citations: list[dict], answer: str) -> list[dict]:
    """按答案正文中的 `[N]` 标记，保留被真正引用过的条目。

    **fail-open（带降级与告警）**：正文没有任何标记、或标记全部越界（模型伪造编号）时，
    不再原样倒出全量清单，而是降级为「文档级去重 + 前 N 条」——宁可少而可信，
    也不把 10 条同文档分块当引用区倒给用户。降级必然伴随 WARNING：
    fail-open 与"一切正常"在产出上不可区分，日志是唯一的失效可见性来源（审计 B3）。
    """
    used = {int(match) for match in _CITATION_MARKER_RE.findall(answer or "")}
    if used:
        selected = [item for item in citations if item.get("marker") in used]
        if selected:
            return selected
        logger.warning(
            "Citation fail-open (all %d markers out of range, list size %d): "
            "falling back to document-level top %d",
            len(used), len(citations), CITATION_FAILOPEN_MAX,
        )
    else:
        logger.warning(
            "Citation fail-open (no [N] markers in answer of %d chars, list size %d): "
            "falling back to document-level top %d",
            len(answer or ""), len(citations), CITATION_FAILOPEN_MAX,
        )
    fallback = _dedupe_citations_by_document(citations)
    return fallback[:CITATION_FAILOPEN_MAX]

_REWRITE_MIN_CHARS = 8






_COREFERENCE_CUES = (
    "它", "他们", "这个", "那个", "这些", "那些", "该", "此", "其", "上述",
    "上面提到", "之前提到", "刚才", "前者", "后者", "还有吗", "还有什么",
    "呢", "这里", "那里", "这样的", "这处", "那处", "后续", "接下来", "为什么",
)


def _needs_context_rewrite(question: str, chat_history: list[dict] | None) -> bool:
    """判定本次检索词是否需要做上下文（指代）改写（A2）。

    改造前的条件是 `有历史 or 问题过短`——**只要有历史就改写**，不判当前问句是否自包含。
    实测后果：追问「详细介绍项目A是如何被发现的？」已是完整问句，却被带着上一轮
    助手回答送进改写器，把上一轮的结论（"某团队首次提出"）回填进检索词，形成确认偏误，
    检索面反而变窄（见 docs/多轮对话与需求升级失效审计-20260913.md §2.2）。

    现在的口径：
    - 问题过短（<8 字符）→ 改写（很可能省略了主语）；
    - 无历史且够长 → 不改写（与改造前逐字一致）；
    - 有历史且够长 → 只有出现指代/省略线索才改写，自包含问句直接沿用原句。
    """
    text = (question or "").strip()
    if len(text) < _REWRITE_MIN_CHARS:
        return True
    if not chat_history:
        return False
    return any(cue in text for cue in _COREFERENCE_CUES)


async def _rewrite_query(
    question: str,
    chat_history: list[dict] | None,
    *,
    resolved_question: str | None = None,
) -> dict[str, Any] | None:
    """召回优化改写：把检索词改成「容易检索但不改变用户本意」的形态。

    **本层目的是提高召回率，不是指代消解**——消解归上游 A 段（`resolved_question`），
    拆自包含子查询归分类器。本层做的是：口语→术语对齐、去寒暄与疑问语气、
    超长复合句提炼主题；含指代的检索词也仍会被补全（legacy/shadow 档的唯一兜底）。

    `resolved_question` 是**语义参照**而非改写对象：active 档的检索词可能是分类器拆出的
    **子查询片段**，只看片段改写容易丢语义（整句在问"用途"，片段只剩"产品B"）。
    注入整句语义后，提示词要求改写结果与整句语义、外延保持一致。

    短路与调用方闸门同源（`_needs_recall_rewrite`），被单独调用时也不会多花一次 LLM。
    改写结果要过三道验收：保真校验（三重防线）→ 正向性置信度（确定性信号加权，阈值 0.8，
    语义余弦 <0.8 一票否决）→ **边界带二值复核**（复合分不足但余弦达标 / 向量不可用时，
    schema 显式问"是否存疑"，15s 超时，存疑即取消）——**未被证明忠于本意即舍弃**，
    任何失败或否决一律返回 None，由调用方沿用原检索词——
    **改写永远不能成为链路故障点，也永远不能改变用户本意**。
    """
    if not _needs_recall_rewrite(question, chat_history):
        return None
    history = chat_history or []
    reference = (resolved_question or "").strip()
    try:
        history_text = "\n".join(
            f"{'用户' if msg['role'] == 'user' else '助手'}: {msg['content']}"
            for msg in history[-6:]
        )
        rewrite_prompt = PROMPT_REGISTRY.render(
            QUERY_REWRITE.name,
            history=history_text or "（无）",
            question=question,
            resolved_question=reference or question,
        )
        rewrite_prompt = await _mount_stage_skills("retrieve_route", question, rewrite_prompt, slot="query_rewrite")
        response = await ainvoke_with_fallback(
            rewrite_prompt,
            builder=get_langchain_llm,
            module=MODULE_QUERY_REWRITE,
            stage="query_rewrite",
            temperature=0.0,
            per_attempt_timeout=REWRITE_TIMEOUT_SECONDS,
        )
        content = str(response.content).strip()

        if content.startswith("```"):
            content = content.strip("`").lstrip("json\n").rstrip("\n")
        parsed = json.loads(content)
        if isinstance(parsed, dict) and parsed.get("rewritten_query"):
            rewritten = str(parsed["rewritten_query"]).strip()
            violation = _violates_recall_fidelity(
                question, rewritten, reference or None
            )
            if violation:
                logger.info(
                    "recall rewrite: fidelity violation (%s); falling back. question=%r rewritten=%r reference=%r",
                    violation, question, rewritten, reference or None,
                )
                return None
            score, reject = await _rewrite_confidence(
                question, rewritten, history
            )
            if reject:
                if reject in (
                    _REWRITE_REJECT_EMPTY,
                    _REWRITE_REJECT_NOOP,
                    _REWRITE_REJECT_SIGNAL,
                ) or reject.startswith(_REWRITE_REJECT_DRIFT_PREFIX):
                    logger.info(
                        "recall rewrite: confidence %.2f rejected (%s); falling back. question=%r rewritten=%r",
                        score, reject, question, rewritten,
                    )
                    return None

                uncertain, vreason = await _rewrite_fidelity_check(question, rewritten, reference or None)
                if uncertain:
                    logger.info(
                        "recall rewrite: cancelled by fidelity verification (%s). question=%r rewritten=%r",
                        vreason, question, rewritten,
                    )
                    return None
                logger.info(
                    "recall rewrite: accepted via fidelity verification (confidence %.2f, prior reject=%s)",
                    score, reject,
                )
            return {
                "rewritten_query": rewritten,
                "search_keywords": [str(k) for k in parsed.get("search_keywords") or []],
            }
    except asyncio.TimeoutError:
        logger.warning("Query rewrite timed out after %ss, using original query", REWRITE_TIMEOUT_SECONDS)
    except Exception:
        logger.debug("Query rewrite failed, falling back to original", exc_info=True)
    return None


_PRESERVE_CONSTRAINT_CUES = (
    "先别", "先不", "不要", "不用", "别查", "别管", "无需", "暂不",
)


def _violates_resolution_fidelity(question: str, resolved: str) -> str | None:
    """补全保真校验（P3）：约束片段与元问题片段必须在补全句中逐字保留。

    实测案例（docs/agent-mixed-intent-anaphora-diagnosis.md P3）：
    "先别查资料，项目A是重点项目吗？顺便说下它的年代范围。"被补全成
    "项目A是重点项目吗？顺便说下项目A的年代范围。"——丢掉用户约束"先别查资料"，
    违反 CONTEXT_RESOLVE 规则 1"不改变用户意图"。违例即回退原句（安全侧：
    宁可少一次补全，不可改变用户意图）。
    2026-09-20 解耦防线：原句中的口语词（复用 E 段 `_COLLOQUIAL_RECALL_CUES` 词表，
    定义在本函数之后、调用时已可用）必须原样保留——A 段只做指代补全，口语转书面
    （"干啥"→"干什么"）是越界做检索优化的措辞变更，违例即回退原句（口语规范化
    归下游 E 段召回改写，见 docs/agent-recall-rewrite-phase-b.md）。
    """
    for cue in _PRESERVE_CONSTRAINT_CUES:
        if cue in question and cue not in resolved:
            return f"constraint cue dropped: {cue}"
    for match in _CONVERSATION_META_QUESTION_RE.finditer(question):
        fragment = match.group()
        if fragment not in resolved:
            return f"meta fragment rewritten: {fragment}"
    for cue in _COLLOQUIAL_RECALL_CUES:
        if cue in question and cue not in resolved:
            return f"colloquial cue rewritten: {cue}"
    return None


_RESOLUTION_PREFIX_TOKENS = (
    "请问", "请问一下", "我想请问", "帮我", "帮忙", "麻烦",
    "我想知道", "我想了解", "告诉我", "回答我", "一下",
)


def _resolution_meaningfully_changed(original: str, resolved: str) -> bool:
    """判断补全是否实质改变了问题——「只有实质补全才显示」的单一判定源。

    模型偶发对已完整的问题做化妆级微调（增删标点、加"请问"等引导词）——那不是
    补全：事件不发、思考框不显示、留档不留。判定方式：剥离全部非文字字符
    （``\\W`` 在 Unicode 下恰好保留汉字/字母/数字，标点与空白全剥）与开头引导词
    后逐字比较；内容级差异（指代被替换为实体名等）必然不相等。

    本判定**只**门控 `context_resolve` 展示事件——`resolved_question` 照常供
    门控/分类/合成使用，不受影响。
    """
    if not resolved or resolved == original:
        return False
    stripped_original = re.sub(r"[\W_]+", "", original)
    stripped_resolved = re.sub(r"[\W_]+", "", resolved)
    for token in _RESOLUTION_PREFIX_TOKENS:
        while stripped_original.startswith(token):
            stripped_original = stripped_original[len(token):]
        while stripped_resolved.startswith(token):
            stripped_resolved = stripped_resolved[len(token):]
    return stripped_original != stripped_resolved


















_COLLOQUIAL_RECALL_CUES = (
    "干啥", "干吗", "干嘛", "咋", "啥", "咋回事", "干啥用", "啥用",
    "挖出来", "挖出", "弄出来", "整出来", "搞出来",
    "那玩意儿", "这玩意儿", "玩意儿", "那个东西", "这个东西",
    "是不是真的", "到底", "竟然", "居然",
    "瞅瞅", "瞧瞧", "说说", "讲讲", "唠",
)




_POLITE_REDUNDANCY_CUES = (
    "请问", "麻烦问一下", "麻烦问下", "想问一下", "问一下",
    "想请教", "请教一下", "能不能告诉", "可不可以告诉",
)

_RECALL_OVERLONG_CHARS = 60
_RECALL_COMPOUND_CHARS = 35
_RECALL_COMPOUND_MARKS = 3
_RECALL_COMPOUND_CHARSET = "，,；;、"


def _recall_rewrite_reason(
    question: str,
    chat_history: list[dict] | None = None,
) -> str | None:
    """召回友好度判据：返回需要改写的原因标签，不需要则 None。

    四个信号（任一命中即改写），取向是「只在明确不利召回时触发」——
    放宽闸门会带来每轮一次 LLM 往返的固定成本，故不做「什么都改写」：

    1. `anaphora`：含指代/省略/过短（复用 A2 判据 `_needs_context_rewrite`）——
       漏判会让追问拿原句去检索，直接 0 命中。active 档少见（分类器子查询已
       自包含），legacy/shadow 档是唯一兜底。
    2. `colloquial`：口语化/非术语表达——词表与资料不对齐。
    3. `polite`：纯礼貌寒暄——对检索零贡献。
    4. `compound`：超长复合句——多主题稀释召回，需提炼核心检索主题。
    """
    text = (question or "").strip()
    if not text:
        return None
    if _needs_context_rewrite(text, chat_history):
        return "anaphora"
    if any(cue in text for cue in _COLLOQUIAL_RECALL_CUES):
        return "colloquial"
    if any(cue in text for cue in _POLITE_REDUNDANCY_CUES):
        return "polite"
    marks = sum(1 for char in text if char in _RECALL_COMPOUND_CHARSET)
    if len(text) >= _RECALL_OVERLONG_CHARS or (
        len(text) >= _RECALL_COMPOUND_CHARS and marks >= _RECALL_COMPOUND_MARKS
    ):
        return "compound"
    return None


def _needs_recall_rewrite(
    question: str,
    chat_history: list[dict] | None = None,
) -> bool:
    """`_recall_rewrite_reason` 的布尔包装（供调用点与测试使用）。"""
    return _recall_rewrite_reason(question, chat_history) is not None


_DIGIT_RE = re.compile(r"\d+")

_RECALL_LENGTH_RATIO_MIN = 0.4
_RECALL_LENGTH_RATIO_MAX = 3.0


def _violates_recall_fidelity(
    question: str,
    rewritten: str,
    reference: str | None = None,
) -> str | None:
    """召回改写保真校验：三重防线，任意违例即回退原检索词。

    「一定不得修改用户本意」是硬约束，提示词规则之外必须有代码兜底——
    模型违规时不能让错误检索词上线（安全侧：宁可少一次优化，不可改本意）。

    1. **约束线索逐字保留**（复用 `_PRESERVE_CONSTRAINT_CUES`）：原句的
       "先别查/不要展开"是用户意图的一部分，丢了就改变本意。
    2. **数字集合必须一致**：丢失 = 漏掉年代/数值锚点（召回面变窄）；
       新增 = 出现了原句与消解句都没有的数字，是**结论回填/幻觉**的高危形态
       （A2 事故正是把上一答的"某年"写进检索词），直接判违例。
    3. **长度比在 [0.4, 3.0]**：过短说明把语义压缩掉了，过长说明在扩写。
    """
    for cue in _PRESERVE_CONSTRAINT_CUES:
        if cue in question and cue not in rewritten:
            return f"constraint cue dropped: {cue}"
    expected_digits = set(_DIGIT_RE.findall(question))
    if reference:
        expected_digits |= set(_DIGIT_RE.findall(reference))
    got_digits = set(_DIGIT_RE.findall(rewritten))
    dropped = expected_digits - got_digits
    if dropped:
        return f"digits dropped: {sorted(dropped)}"
    invented = got_digits - expected_digits
    if invented:
        return f"digits invented (possible conclusion backfill): {sorted(invented)}"
    stripped_question = re.sub(r"\W", "", question)
    stripped_rewritten = re.sub(r"\W", "", rewritten)
    if not stripped_rewritten:
        return "empty rewrite"
    ratio = len(stripped_rewritten) / max(len(stripped_question), 1)
    if ratio < _RECALL_LENGTH_RATIO_MIN:
        return f"shrank too much: {ratio:.2f}"
    if ratio > _RECALL_LENGTH_RATIO_MAX:
        return f"expanded too much: {ratio:.2f}"
    return None









_REWRITE_ADOPT_THRESHOLD = 0.8
_REWRITE_SIM_FLOOR = 0.8


_REWRITE_REJECT_EMPTY = "empty rewrite"
_REWRITE_REJECT_NOOP = "no-op rewrite (zero gain)"
_REWRITE_REJECT_SIGNAL = "trigger signal persists (no positive gain)"
_REWRITE_REJECT_SIM_UNAVAILABLE = "similarity unavailable"
_REWRITE_REJECT_DRIFT_PREFIX = "semantic drift"


def _cosine_similarity(left: list[float], right: list[float]) -> float:
    """余弦相似度；任一为零向量时返回 0.0（无法证明相似即视为不相似）。"""
    dot = sum(a * b for a, b in zip(left, right))
    norm_left = sum(a * a for a in left) ** 0.5
    norm_right = sum(b * b for b in right) ** 0.5
    if norm_left == 0.0 or norm_right == 0.0:
        return 0.0
    return dot / (norm_left * norm_right)


async def _rewrite_semantic_similarity(question: str, rewritten: str) -> float | None:
    """改写前后的语义相似度（bge-m3 余弦，单次批量嵌入）。

    向量服务不可用时返回 None——**无法证明语义保真即视为未证明**，
    调用方按安全侧舍弃改写（fail-closed on fidelity）。
    """
    try:
        from app.services.embedding_service import (
            EmbeddingService,
        )
        vectors = await EmbeddingService().embed_documents([question, rewritten], timeout=10)
        if len(vectors) != 2:
            return None
        return _cosine_similarity(vectors[0], vectors[1])
    except Exception:
        logger.warning("rewrite similarity check unavailable; rejecting rewrite", exc_info=True)
        return None


async def _rewrite_confidence(
    question: str,
    rewritten: str,
    chat_history: list[dict] | None,
) -> tuple[float, str | None]:
    """判定改写是否正向优化：score = 0.5×信号消除 + 0.3×相似度分 + 0.2×实质变更。

    - **信号消除**（0.5）：改写后再跑 `_recall_rewrite_reason` 不再命中——
      召回判据确认它已是友好形态，这是"正向"的确定性证明；未消除时注定
      不达标（最高 0.5 < 0.8），提前短路省一次向量调用。
    - **相似度分**（0.3）：bge-m3 余弦线性映射（0.8 → 0 分，1.0 → 满分）；
      余弦 < 0.8 一票否决——语义偏移嫌疑，改得再"友好"也不能要。
    - **实质变更**（0.2）：剥离标点后与原文不同；原样返回＝零增益，
      直接舍弃（还省一个 rewrite 事件）。

    采纳阈值 0.8；任何否决都返回原分数便于日志观测。
    """
    stripped_question = re.sub(r"[\W_]+", "", question)
    stripped_rewritten = re.sub(r"[\W_]+", "", rewritten)
    if not stripped_rewritten:
        return 0.0, _REWRITE_REJECT_EMPTY
    if stripped_question == stripped_rewritten:
        return 0.0, _REWRITE_REJECT_NOOP
    if _recall_rewrite_reason(rewritten, chat_history) is not None:
        return 0.0, _REWRITE_REJECT_SIGNAL
    similarity = await _rewrite_semantic_similarity(question, rewritten)
    if similarity is None:
        return 0.0, _REWRITE_REJECT_SIM_UNAVAILABLE
    if similarity < _REWRITE_SIM_FLOOR:
        return similarity, f"{_REWRITE_REJECT_DRIFT_PREFIX}: cosine={similarity:.3f} < {_REWRITE_SIM_FLOOR}"
    similarity_score = max(0.0, min(1.0, (similarity - _REWRITE_SIM_FLOOR) / (1.0 - _REWRITE_SIM_FLOOR)))
    score = 0.5 + 0.3 * similarity_score + 0.2
    if score < _REWRITE_ADOPT_THRESHOLD:
        return score, f"confidence={score:.2f} < {_REWRITE_ADOPT_THRESHOLD}"
    return score, None


async def _rewrite_fidelity_check(
    question: str,
    rewritten: str,
    resolved_question: str | None = None,
) -> tuple[bool, str]:
    """置信度边界带的第二道闸：schema 强制二值，不做数值自报。

    只在确定性置信度给出「边界带」否决（复合分不足但语义余弦达标 / 向量不可用）时调用。
    模型不报 0~1 分数——自报值挤在 0.9/0.95/0.98/0.99，无区分度（HITL 教训）；
    这里只给 {uncertain: true/false} 强制二选一，分辨率远高于自报分数，且模型做的是
    「对照参照审核候选」的判定任务，不是对自身能力的内省，可靠性量级不同。
    复核本身失败视为存疑：无法证明保真即视为未证明。
    """
    try:
        llm = get_langchain_llm(temperature=0.0, module=MODULE_QUERY_REWRITE)
        response = await asyncio.wait_for(
            llm.ainvoke(
                PROMPT_REGISTRY.render(
                    REWRITE_VERIFY.name,
                    question=question,
                    rewritten=rewritten,
                    resolved_question=(resolved_question or "").strip() or question,
                )
            ),
            timeout=REWRITE_VERIFY_TIMEOUT_SECONDS,
        )
        content = str(response.content).strip()
        if content.startswith("```"):
            content = content.strip("`").lstrip("json\n").rstrip("\n")
        parsed = json.loads(content)
        if isinstance(parsed, dict) and isinstance(parsed.get("uncertain"), bool):
            return parsed["uncertain"], str(parsed.get("reason") or "")
        return True, "malformed verification response"
    except asyncio.TimeoutError:
        logger.warning("Rewrite fidelity verification timed out after %ss", REWRITE_VERIFY_TIMEOUT_SECONDS)
        return True, "verification timeout"
    except Exception:
        logger.debug("Rewrite fidelity verification failed", exc_info=True)
        return True, "verification unavailable"


async def _resolve_context_question(
    question: str,
    chat_history: list[dict] | None,
    session_summary: str | None = None,
) -> str:
    """多轮指代补全：返回能脱离上下文独立理解的一句完整用户问题。

    该补全只用于最终答案合成，让 LLM 在"它为什么重要""这个呢""还有吗"
    这类含指代/省略的追问上仍能正确理解用户意图。

    触发条件：有会话历史或会话摘要（存在可消解的上下文）时才调用 LLM；
    无任何上下文时没有可消解的指代，直接返回原问题。调用失败一律回退原问题，
    保证永不破坏意图。

    元问题守卫（纯句粒度）：整句为元问题（上一个问题/聊了什么等）时不做补全——
    答案在历史消息原文里，改写只会造成提问归属错误，且省一次 LLM 调用；
    混合问题（元问题片段 + 检索子句）正常补全，元问题子句由门控分组剥离。
    """
    resolved, _clauses = await _resolve_context_bundle(question, chat_history, session_summary)
    return resolved


async def _resolve_context_bundle(
    question: str,
    chat_history: list[dict] | None,
    session_summary: str | None = None,
) -> tuple[str, list[str]]:
    """整句补全 + 逐子句消解（供确认卡片/检索词展示"消解后的问题"）。

    逐子句口径：`split_clauses()` 切出的原子句清单随提示词下发，模型逐条补全指代
    （条数/顺序不变，只改写子句内部文字）。**校验失败一律丢弃**（返回空列表），
    消费方回退原文——展示层宁缺毋错，绝不拿模型幻觉文本冒充用户的话。

    短路口径：元问题守卫为**纯句粒度**（`_is_pure_conversation_meta_question`——
    仅整句均为元问题子句时跳过；混合句正常补全，元问题子句由门控分组剥离，
    见 docs/agent-context-resolve-mixed-meta-guard.md）；无历史且单子句（没有可消解的
    上下文与句内指代来源）时直接返回原句。**多子句题即使无历史也要调模型**——句内指代
    （首句主语 → 后续子句的"它"）不依赖对话历史（2026-09-20 真机需求：确认卡片要显示
    "你怎么看产品B的用途"而不是"你怎么看它的用途"）。
    """
    from app.agent.intent_gate import (
        split_clauses,
    )

    if _is_pure_conversation_meta_question(question):
        return question, []
    original_clauses = split_clauses(question)
    history = chat_history or []
    if not history and not session_summary and len(original_clauses) <= 1:
        return question, []
    try:
        llm = get_langchain_llm(temperature=0.0, module=MODULE_CONTEXT_RESOLVE)
        clause_list_text = "\n".join(
            f"{index}. {clause}" for index, clause in enumerate(original_clauses, start=1)
        ) or "（无）"
        response = await asyncio.wait_for(
            llm.ainvoke(
                PROMPT_REGISTRY.render(
                    CONTEXT_RESOLVE.name,
                    history=_history_text(chat_history, limit=8) or "（无）",
                    question=question,
                    session_summary=session_summary or "（无）",
                    clause_list=clause_list_text,
                )
            ),
            timeout=CONTEXT_RESOLVE_TIMEOUT_SECONDS,
        )
        parsed = _extract_json_object(str(response.content))
        resolved = str(parsed.get("resolved_question") or "").strip() if parsed else ""
        if not resolved:
            return question, []
        violation = _violates_resolution_fidelity(question, resolved)
        if violation:
            logger.info(
                "context resolve: fidelity violation (%s); falling back. question=%r resolved=%r",
                violation,
                question,
                resolved,
            )
            return question, []
        resolved_clauses: list[str] = []
        raw_clauses = parsed.get("resolved_clauses") if isinstance(parsed, dict) else None
        if isinstance(raw_clauses, list) and len(raw_clauses) == len(original_clauses):
            cleaned = [str(item or "").strip() for item in raw_clauses]
            if all(cleaned):
                resolved_clauses = cleaned
        if not resolved_clauses:
            logger.info(
                "context resolve: clause rewrite invalid (count=%s, expect=%s), falling back to raw clauses",
                len(raw_clauses) if isinstance(raw_clauses, list) else "missing",
                len(original_clauses),
            )
        return resolved, resolved_clauses
    except asyncio.TimeoutError:
        logger.warning(
            "Context resolution timed out after %ss, falling back to original question",
            CONTEXT_RESOLVE_TIMEOUT_SECONDS,
        )
    except Exception:
        logger.debug("Context resolution failed, falling back to original question", exc_info=True)
    return question, []


def _to_messages(chat_history: list[dict] | None) -> list:
    """把 [{role, content}] 历史转成 LangChain 消息（含合成档截断，2026-10-26）。

    截断策略（上下文压缩）：最近 `synthesis_history_full_tail` 条消息保留全文
    （覆盖元问题追问"刚才说了什么"——答案就在最近一条助手消息原文里）；更早的
    消息按 `synthesis_history_per_msg_chars` 截断并显式标注。此前 20 条历史全文
    无截断注入，长导览回答单条数千字，会打破证据预算的"少量历史"余量假设，
    在 32k num_ctx 下触发 Ollama 头部静默截断（系统提示先丢）。
    """
    settings = get_settings()
    raw_per = getattr(settings, "synthesis_history_per_msg_chars", 600)
    per_msg_chars = max(int(600 if raw_per is None else raw_per), 0)
    raw_tail = getattr(settings, "synthesis_history_full_tail", 4)
    full_tail = max(int(4 if raw_tail is None else raw_tail), 0)
    messages = []
    history = [msg for msg in (chat_history or []) if msg.get("role") in ("user", "assistant")]
    total = len(history)
    for index, msg in enumerate(history):
        content = str(msg.get("content") or "")
        if per_msg_chars and index < total - full_tail and len(content) > per_msg_chars:
            content = content[:per_msg_chars] + "…（历史消息已截断）"
        if msg.get("role") == "user":
            messages.append(HumanMessage(content=content))
        elif msg.get("role") == "assistant":
            messages.append(AIMessage(content=content))
    return messages


def _synthesis_history_chars(chat_history: list[dict] | None) -> int:
    """按 `_to_messages` 同一截断口径估算将注入合成 prompt 的历史字符数。

    作为证据池预算扣减的输入：证据全池上限按"超出历史基线的部分"等额收缩，
    保证"证据 + 历史"总量不突破生成空间保证线（见 evidence_pool.effective_total_cap）。
    """
    return sum(len(str(msg.content or "")) for msg in _to_messages(chat_history))


def _answer_from(messages: list) -> str:
    """取最后一条非工具调用的 AI 消息作为答案。"""
    for msg in reversed(messages):
        if isinstance(msg, AIMessage) and not getattr(msg, "tool_calls", None):
            return str(msg.content or "")
    return ""


_EVIDENCE_PREAMBLES = (
    "根据提供的信息，",
    "根据提供的资料，",
    "根据检索结果，",
    "根据检索到的资料，",
    "从检索结果看，",
    "根据检索到的文献，",
    "根据相关文献，",
)


def _strip_evidence_preamble(text: str) -> str:
    """去掉文献导向开场，让回答从结论本身开始。"""
    for preamble in _EVIDENCE_PREAMBLES:
        if text.startswith(preamble):
            return text[len(preamble):].lstrip()
    return text


def _is_bibliography_line(text: str) -> bool:
    """识别文献条目、来源元数据或原始工具协议行。

    不能把所有编号列表都视为文献目录；最终分析也经常使用编号点。
    """
    stripped = text.strip()
    bibliography_header = re.match(
        r"^(相关文献|参考文献|引用文献|文献列表)(?::|：|$)"
        r"|^以下(?:是|为).{0,20}?(相关文献|参考文献|引用来源|文献列表|学术研究摘要)(?::|：|$)"
        r"|^引用来源(?::|：|$)",
        stripped,
    )
    citation_entry = re.match(
        r"^(?:\d+[.、)]|[-*])\s*(?:\*\*)?《[^》]+》",
        stripped,
    )
    citation_metadata = re.search(
        r"《[^》]+》.{0,80}(作者|研究者|来源|页码|摘要|内容概述|document_id|chunk_id)"
        r"|(?:作者|研究者|来源|页码|document_id|chunk_id)\s*[:：]",
        stripped,
    )
    return bool(
        bibliography_header
        or citation_entry
        or citation_metadata
        or stripped.startswith(("<tool_call>", "<|im_start|>", "<tool_response>"))
    )


def _may_be_bibliography_prefix(text: str) -> bool:
    """判断行首片段是否可能发展成需要过滤的目录/协议行。"""
    stripped = text.strip()
    if not stripped:
        return True
    if stripped.startswith("#"):
        return True
    if stripped.startswith("<") and any(
        marker.startswith(stripped) or stripped.startswith(marker)
        for marker in ("<tool_call>", "<|im_start|>", "<tool_response>")
    ):
        return True
    if any(
        header.startswith(stripped)
    for header in ("相关文献", "参考文献", "引用文献", "引用来源", "文献列表")
    ):
        return True
    if stripped == "以" or (stripped.startswith("以下") and len(stripped) <= 32):
        return True
    if re.fullmatch(r"(?:\d{1,3}|[-*])[.、)]?\s*(?:\*\*)?(?:《[^》]*)?", stripped):
        return True
    if any(
        label.startswith(stripped)
        for label in ("作者", "研究者", "来源", "页码", "document_id", "chunk_id")
    ):
        return True
    return stripped.startswith("《")





_CITATION_ID_RE = re.compile(r"(?<![0-9A-Za-z_])[a-z]{2,12}_[0-9a-f]{32}(?![0-9a-f])")

_MAX_ID_MATCH_CHARS = 12 + 1 + 32


_PARTIAL_ID_TAIL_RE = re.compile(r"[a-z]{1,12}|[a-z]{0,12}_[0-9a-f]{0,32}")


def _collect_payload_ids(node: Any, out: set[str]) -> None:
    """从工具 payload 的结构化 ID 字段收集可信证据 ID 集合。

    只按键名收集（``*_id`` 字符串字段 / ``*_ids`` 列表字段），不解析自由
    文本值——工具 payload 的键结构由服务端代码构造，是可信的 ID 来源；
    而文档正文里的伪造 ID 不会进入证据集合，输出侧据此剥离。递归遍历
    嵌套 dict/list，覆盖各工具不同的返回结构（results/citations/kbs…）。
    """
    if isinstance(node, dict):
        for key, value in node.items():
            lowered = str(key).lower()
            if lowered.endswith("_id") and isinstance(value, str):
                if _CITATION_ID_RE.fullmatch(value):
                    out.add(value)
            elif lowered.endswith("_ids") and isinstance(value, list):
                for item in value:
                    if isinstance(item, str) and _CITATION_ID_RE.fullmatch(item):
                        out.add(item)
            else:
                _collect_payload_ids(value, out)
    elif isinstance(node, list):
        for item in node:
            _collect_payload_ids(item, out)


class _StreamingNeedleFilter:
    """流式多字面量剥离：canary / 角色伪标记 / 伪造 fence 片段 / 越权引用 ID。

    跨 chunk 边界安全：每次 feed 后扣留尾部“仍在形成中的 needle/ID 前缀”
    （动态风险窗口），干净文本零延迟直通，任何 needle/ID 被任意切分
    也不会提前泄漏到输出。
    """

    def __init__(
        self,
        needles: list[str] | tuple[str, ...] = (),
        *,
        canary: str | None = None,
        known_ids: set[str] | frozenset[str] | None = None,
        extra_canaries: tuple[str, ...] = (),
    ):
        self.canary = canary or ""
        self.skill_canaries: frozenset[str] = frozenset(c for c in extra_canaries if c)
        self.needles: list[str] = [n for n in needles if n]
        if self.canary:
            self.needles.append(self.canary)
        self.needles.extend(sorted(self.skill_canaries - {self.canary}))


        self.known_ids = None if known_ids is None else frozenset(known_ids)
        self._max_needle_len = max((len(n) for n in self.needles), default=0)
        self.carry = ""
        self.leak_detected = False
        self.skill_leak_detected = False
        self.citation_violation = False
        self.stripped_count = 0

    def _strip_foreign_ids(self, text: str) -> str:
        if self.known_ids is None:
            return text

        def _repl(match: re.Match[str]) -> str:
            token = match.group(0)
            if token in self.known_ids:
                return token
            if not self.citation_violation:
                self.citation_violation = True


                logger.warning(
                    "citation_integrity_violation: 答案包含证据集合外的系统 ID（%s…），已剥离",
                    token[:12],
                )
            self.stripped_count += 1
            return ""

        return _CITATION_ID_RE.sub(_repl, text)

    def _tail_risk_len(self) -> int:
        """carry 尾部“仍在形成中”的 needle/ID 前缀长度，其余部分可安全发出。

        动态窗口：只有当尾部恰好是某个 needle（或系统 ID）的前缀时才扣留，
        干净文本零延迟发出，同时保证跨 chunk 切分的 needle/ID 不会提前泄漏。
        """
        n = len(self.carry)
        risk = 0
        if self.needles:
            window_start = max(0, n - self._max_needle_len + 1)
            for i in range(window_start, n):
                suffix = self.carry[i:]
                if any(nd.startswith(suffix) for nd in self.needles):
                    risk = n - i
                    break
        if self.known_ids is not None:
            window_start = max(0, n - _MAX_ID_MATCH_CHARS + 1)
            for i in range(window_start, n):
                if _PARTIAL_ID_TAIL_RE.fullmatch(self.carry[i:]):
                    risk = max(risk, n - i)
                    break
        return risk

    def feed(self, text: str) -> str:
        if not self.needles and self.known_ids is None:
            return text
        self.carry += text
        for needle in self.needles:
            if needle in self.carry:
                if needle == self.canary and not self.leak_detected:
                    self.leak_detected = True


                    logger.warning(
                        "prompt_leak_detected: canary 出现在模型输出中，已剥离并计数"
                    )
                if needle in self.skill_canaries and not self.skill_leak_detected:
                    self.skill_leak_detected = True
                    logger.warning(
                        "skill_canary_leak: skill 块 canary 出现在模型输出中，已剥离并告警"
                    )
                    set_trace_metadata({"skills_canary_leak": "answer"})
                self.carry = self.carry.replace(needle, "")
                self.stripped_count += 1
        if self.known_ids is not None:
            self.carry = self._strip_foreign_ids(self.carry)
        risk = self._tail_risk_len()
        if len(self.carry) <= risk:
            return ""
        emit = self.carry[: len(self.carry) - risk]
        self.carry = self.carry[len(emit) :]
        return emit

    def close(self) -> str:
        out, self.carry = self.carry, ""
        return out


class _StreamingAnswerFilter:
    """Token 级输出过滤器，避免为了按行清洗而等待整行生成。"""

    def __init__(
        self,
        canary: str | None = None,
        known_ids: set[str] | frozenset[str] | None = None,
        skill_canary: str | None = None,
    ):
        self.line_started = False
        self.preamble_buffer: str | None = ""
        self.held_line: str | None = None
        self.finished = False

        self.needle_filter = _StreamingNeedleFilter(
            OUTPUT_STRIP_TOKENS, canary=canary, known_ids=known_ids,
            extra_canaries=(skill_canary,) if skill_canary else (),
        )

    def _take_preamble(self, char: str) -> str | None:
        if self.preamble_buffer is None:
            return char
        self.preamble_buffer += char
        candidate = self.preamble_buffer
        if any(preamble.startswith(candidate) for preamble in _EVIDENCE_PREAMBLES):
            return None
        matched = [
            preamble
            for preamble in _EVIDENCE_PREAMBLES
            if candidate.startswith(preamble)
        ]
        self.preamble_buffer = None
        if not matched:
            return candidate
        return candidate[len(max(matched, key=len)):]

    def _flush_held_line(self, *, final: bool) -> str:
        if self.held_line is None:
            return ""
        line = self.held_line
        self.held_line = None
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or _is_bibliography_line(stripped):
            return ""
        return stripped + ("" if final else "\n")

    def feed(self, text: str) -> str:
        if self.finished:
            return ""

        text = self.needle_filter.feed(text)
        if not text:
            return ""
        return self._feed_lines(text)

    def _feed_lines(self, text: str) -> str:
        output: list[str] = []
        for char in text.replace("\r", ""):
            if char == "\n":
                output.append(
                    "\n" if self.held_line is None
                    else self._flush_held_line(final=False)
                )
                self.line_started = False
                self.preamble_buffer = ""
                continue

            content: str | None
            if not self.line_started:
                if char.isspace():
                    continue
                self.line_started = True
            if self.preamble_buffer is not None:
                content = self._take_preamble(char)
                if content is None:
                    continue
                if not content.strip():
                    self.line_started = False
                    continue
            else:
                content = char

            for item in content:
                candidate = (self.held_line or "") + item
                if _is_bibliography_line(candidate.strip()):
                    self.finished = True
                    self.held_line = None
                    return "".join(output)
                if _may_be_bibliography_prefix(candidate):
                    self.held_line = candidate
                    continue
                if self.held_line is not None:
                    self.held_line = None
                    output.append(candidate)
                else:
                    output.append(item)
        return "".join(output)

    def close(self) -> str:
        if self.finished:
            return ""

        tail = self.needle_filter.close()
        flushed = self._feed_lines(tail) if tail else ""
        return flushed + self._flush_held_line(final=True)


def _clean_summary(text: str) -> str:
    """保留综合推理回答，去掉模型自行生成的文献目录。"""
    kept: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not kept and not stripped:
            continue
        if stripped.startswith("#"):
            continue
        stripped = _strip_evidence_preamble(stripped)
        if _is_bibliography_line(stripped):
            break
        kept.append(stripped)
    return " ".join(kept).strip()


def _steps_from(messages: list) -> list[dict]:
    """从消息序列还原工具调用步骤。"""
    steps: list[dict] = []
    for msg in messages:
        tool_calls = getattr(msg, "tool_calls", None)
        if tool_calls:
            for tc in tool_calls:
                steps.append({"tool": tc.get("name"), "input": tc.get("args"), "output": None})
        elif getattr(msg, "tool_call_id", None):
            for step in reversed(steps):
                if step["output"] is None:
                    step["output"] = str(msg.content)[:2000]
                    break
    return steps


def _citations_from(messages: list) -> list[dict]:
    """从 ToolMessage 内容中提取 citations 字段。"""
    citations: list[dict] = []
    for msg in messages:
        if not getattr(msg, "tool_call_id", None):
            continue
        try:
            payload = json.loads(str(msg.content))
            if isinstance(payload, dict) and isinstance(payload.get("citations"), list):
                citations.extend(payload["citations"])
        except (ValueError, TypeError):
            continue

    seen = set()
    unique = []
    for item in citations:
        key = item.get("triple_id") or item.get("chunk_id") or item.get("document_id") or str(item)
        if key not in seen:
            seen.add(key)
            unique.append(item)
    return unique


def _titles_from_payload(tool_name: str, payload: dict[str, Any]) -> list[str]:
    """从工具 payload 提取前 5 条命中标题——门控据此知道前跳拿到了哪些具体对象。"""
    if tool_name != "search_documents" or not isinstance(payload, dict):
        return []
    titles: list[str] = []
    for item in (payload.get("results") or [])[:5]:
        title = str((item or {}).get("title") or "").strip()
        if title and title not in titles:
            titles.append(title)
    return titles


def _tool_result_summary(tool_name: str, payload: dict[str, Any]) -> dict[str, Any] | None:
    """从工具输出中提取前端可渲染的结构化摘要（参考 Yuxi ToolCallRenderer）。"""
    if not isinstance(payload, dict):
        return None
    if tool_name == "search_documents":
        results = payload.get("results") or []
        return {
            "result_type": "search",
            "hit_count": len(results),
            "previews": [
                {
                    "title": item.get("title") or "未知文献",
                    "candidate_type": item.get("candidate_type") or "document_chunk",
                    "triple_id": item.get("triple_id"),
                    "triple_statement": item.get("triple_statement"),
                    "graph_confidence": item.get("graph_confidence"),
                    "claim_type": item.get("claim_type"),
                    "corroboration_score": item.get("corroboration_score"),
                    "corroboration_basis": item.get("corroboration_basis"),
                    "graph_has_conflict": item.get("graph_has_conflict"),
                    "graph_conflict_reason": item.get("graph_conflict_reason"),
                    "page_start": item.get("page_start"),
                    "page_end": item.get("page_end"),
                    "snippet": (item.get("matched_content") or item.get("content") or "")[:150],
                    "score": item.get("score"),
                }
                for item in results[:5]
            ],
        }
    if tool_name == "open_document":
        return {
            "result_type": "document",
            "title": payload.get("title"),
            "start_line": payload.get("start_line"),
            "end_line": payload.get("end_line"),
            "total_lines": payload.get("total_lines"),
            "snippet": (payload.get("content") or "")[:200],
        }
    if tool_name == "find_in_document":
        windows = payload.get("windows") or []
        return {
            "result_type": "find",
            "total_matches": payload.get("total_matches", 0),
            "hit_count": len(windows),
            "previews": [
                {
                    "line": w.get("line"),
                    "snippet": (w.get("content") or "")[:150],
                    "matched_patterns": w.get("matched_patterns"),
                }
                for w in windows[:3]
            ],
        }
    if tool_name == "graph_query":
        results = payload.get("results") or []
        entities = [r for r in results if r.get("item_type") == "entity"]
        triples = [r for r in results if r.get("item_type") == "triple"]
        return {
            "result_type": "graph",
            "entity_count": len(entities),
            "triple_count": len(triples),
            "previews": [
                {
                    "name": r.get("name") or f"{r.get('source', '?')} → {r.get('target', '?')}",
                    "type": r.get("type") or r.get("relation"),
                    "description": (r.get("description") or "")[:120],
                }
                for r in results[:5]
            ],
        }
    if tool_name == "list_kbs":
        kbs = payload.get("kbs") or []
        return {
            "result_type": "kbs",
            "hit_count": len(kbs),
            "previews": [
                {"name": kb.get("name"), "document_count": kb.get("document_count"), "chunk_count": kb.get("chunk_count")}
                for kb in kbs[:5]
            ],
        }
    if tool_name == "search_files":
        files = payload.get("files") or []
        return {
            "result_type": "files",
            "hit_count": len(files),
            "previews": [
                {"title": f.get("title") or f.get("source_file"), "year": f.get("year"), "doc_type": f.get("doc_type")}
                for f in files[:5]
            ],
        }
    if tool_name == "image_search":
        images = payload.get("results") or []
        return {
            "result_type": "images",
            "hit_count": len(images),
            "previews": [
                {
                    "name": item.get("image_name"),
                    "source": item.get("source_document"),
                    "snippet": (item.get("description") or "")[:120],
                }
                for item in images[:5]
            ],
        }
    return None


def _compact_tool_output_for_gate(output: str, max_chars: int = 4500) -> str:
    """压缩工具结果，避免重复 citations 和长原文干扰质量门控 JSON 输出。

    出口统一做 taint 清洗：剥离可伪造消息边界/数据块边界的标记，
    与 QUALITY_GATE_GUARD 的指令忽略声明（摩擦层）形成双保险。
    """
    payload = _extract_json_object(output)
    if not payload:
        return sanitize_untrusted_text(output)[:max_chars]

    compact: dict[str, Any] = {}
    for key in (
        "error", "total", "total_matches", "total_lines", "document_id", "title",
        "start_line", "end_line", "next_line", "has_more_before", "has_more_after",
    ):
        if payload.get(key) is not None:
            compact[key] = payload[key]

    item_text_fields = ("content", "description", "matched_content", "image_name", "source_document")
    item_meta_fields = (
        "chunk_id", "document_id", "entity_id", "triple_id", "name", "type",
        "relation", "source", "target", "page_start", "page_end", "score",
        "item_type", "line", "evidence", "candidate_type", "graph_confidence", "claim_type",
        "corroboration_score", "corroborated_by", "corroboration_basis",
        "graph_has_conflict", "conflicting_triple_ids", "matched_content",
        "graph_conflict_reason",
    )
    for collection in ("results", "windows", "files", "kbs"):
        items = payload.get(collection)
        if not isinstance(items, list):
            continue
        compact_items: list[Any] = []
        for item in items[:8]:
            if not isinstance(item, dict):
                compact_items.append(str(item)[:200])
                continue
            compact_item: dict[str, Any] = {}
            for field in item_meta_fields:
                if item.get(field) is not None:
                    compact_item[field] = item[field]
            for field in item_text_fields:
                value = item.get(field)
                if value:
                    compact_item[field] = str(value)[:400]
            compact_items.append(compact_item)
        compact[collection] = compact_items

    if payload.get("content"):
        compact["content"] = str(payload["content"])[:1200]

    rendered = json.dumps(compact, ensure_ascii=False, default=str)
    return sanitize_untrusted_text(rendered)[:max_chars]


def _coerce_bool(value: Any) -> bool:
    """LLM 的 json_object 输出偶发把布尔写成字符串；bool("false") 是 True，必须显式解析。"""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().casefold() in ("true", "1", "yes", "y")
    return bool(value)


_DEPTH_DIRECTIVE_DETAILED = """\
用户要求展开/详细介绍（depth=detailed），充分性标准相应提高：证据与问题字面相关、甚至已能
回答字面问题，都还不足以判 sufficient——必须确认证据能支撑对用户所指对象的**实质性展开**
（各对象的具体情况、数据、经过、性质等），而不只是"名单 / 分布 / 概况"层面。用户问题含
"这些地方 / 上述项目"等指代时，按"每个枚举对象都有可支撑介绍的实质证据"衡量：只覆盖部分
对象、或只有整体综述文献时，应判 sufficient=false，并用已执行步骤 titles 里的具体对象名规划
逐对象的补跳检索式。"""

_DEPTH_DIRECTIVE_FORCE = """\
【裁定要求】这是"展开介绍"题首跳之后的判定。首跳证据通常只覆盖名单/分布层面，除非已执行
步骤显示已对具体对象逐一取证，否则必须判 sufficient=false 并规划下一跳：用已执行步骤 titles
里的具体对象名构造与已试检索式实质性不同的补跳检索式，不得返回 finish。"""


def _depth_directive_text(depth: str, force_next_hop: bool) -> str:
    """按回答深度档生成 QUALITY_GATE 的 depth_directive 段；brief 档（或缺省）为"（无）"。

    force_next_hop=True 时附加裁定要求——用于 detailed 链式题首跳即 sufficient 的兜底重问
    （模型主判 + 规则兜底的分层惯例：先给指令，模型仍收尾时带着强制指令重问一次）。
    """
    if depth != DEPTH_DETAILED:
        return "（无）"
    directive = _DEPTH_DIRECTIVE_DETAILED
    if force_next_hop:
        directive = f"{directive}\n{_DEPTH_DIRECTIVE_FORCE}"
    return directive


async def _evaluate_tool_result(
    question: str,
    tools: dict[str, Any],
    steps: list[dict[str, Any]],
    output: str,
    tool_count: int,
    tried_signatures: set[str],
    max_tool_calls: int = MAX_TOOL_CALLS,
    current_focus: str | None = None,
    remaining_agenda: list[str] | None = None,
    depth: str = DEPTH_BRIEF,
    force_next_hop: bool = False,
) -> dict[str, Any]:
    """检索质量门控：足够则合成，不足则由 LLM 选择下一条工具路径。

    链式议程模式下 current_focus 非空——sufficient 的语义收窄为
    "当前检索组的证据是否充分"；整题进度（推进下一组 / 收尾合成）由引擎控制，
    门控结论第一次真正成为控制流输入而非日志标签。
    depth=detailed（v6）：注入深度档指令，把"名单/分布层面的证据"挡在 sufficient 之外，
    防止"详细介绍一下这些地方"这类展开题在第 1 跳就被放行收尾。
    """
    fallback = {
        "sufficient": True,
        "quality": 0.5,
        "next_tool": "finish",
        "next_input": {},
        "reason": "质量门控不可用，使用已有证据合成并保留不确定性",
        "source": "fallback",
        "budget_exhausted": False,
    }
    if tool_count >= max_tool_calls:
        fallback.update({
            "quality": 0.4,
            "reason": "已达工具调用预算，停止继续检索",
            "budget_exhausted": True,
        })
        return fallback

    try:
        schema = QualityGateDecision.model_json_schema()
        schema.update({"additionalProperties": False, "required": list(QualityGateDecision.model_fields)})

        gate_tier_model = resolve_tier_model(TIER_LARGE)
        gate_base = (
            get_langchain_llm(temperature=0.0, model=gate_tier_model, module=MODULE_QUALITY_GATE)
            if gate_tier_model
            else get_langchain_llm(temperature=0.0, module=MODULE_QUALITY_GATE)
        )
        llm = bind_structured_json(
            gate_base,
            schema_name="QualityGateDecision",
            schema=schema,
        )
        inventory = "\n".join(f"- {name}: {tool.description}" for name, tool in tools.items())
        compact_steps = [
            {
                "tool": step.get("tool"),
                "input": step.get("input"),
                "hit_count": step.get("hit_count"),
                "titles": step.get("titles"),
            }
            for step in steps
        ]
        focus_text = current_focus if current_focus else "（无议程——按用户问题整体评估证据充分性）"
        remaining_text = (
            "\n".join(f"{idx}. {item}" for idx, item in enumerate(remaining_agenda or [], start=1))
            or "（无）"
        )
        gate_input = PROMPT_REGISTRY.render(
            QUALITY_GATE.name,
            question=question,
            tools=inventory,
            steps=json.dumps(compact_steps, ensure_ascii=False, default=str),
            output=_compact_tool_output_for_gate(output),
            current_focus=focus_text,
            remaining_agenda=remaining_text,
            depth_directive=_depth_directive_text(depth, force_next_hop),
        )
        gate_input = await _mount_stage_skills("review", question, gate_input)
        response = await llm.ainvoke(
            [
                SystemMessage(content=QUALITY_GATE_GUARD.render()),
                HumanMessage(content=gate_input),
            ]
        )
        parsed = _extract_json_object(str(response.content))
        if not parsed:
            return fallback
        next_tool = str(parsed.get("next_tool") or "finish").strip()
        if next_tool not in FOLLOWUP_TOOL_ROUTES or next_tool not in tools:
            next_tool = "finish"
        next_input = _sanitize_tool_input(next_tool, parsed.get("next_input"), question)
        signature = _tool_signature(next_tool, next_input)
        if next_tool != "finish" and signature in tried_signatures:
            next_tool = "finish"
            next_input = {}
        sufficient = _coerce_bool(parsed.get("sufficient")) or next_tool == "finish"
        try:
            quality = max(0.0, min(float(parsed.get("quality", 0.5)), 1.0))
        except (TypeError, ValueError):
            quality = 0.5
        return {
            "sufficient": sufficient,
            "quality": quality,
            "next_tool": next_tool,
            "next_input": next_input,
            "reason": str(parsed.get("reason") or "").strip(),
            "source": "llm",
            "budget_exhausted": False,
        }
    except Exception:
        logger.debug("Quality gate failed, using fallback", exc_info=True)
        return fallback


async def _evaluate_light_gate(
    question: str,
    output: str,
    hit_count: int | None,
) -> dict[str, Any]:
    """简单型快路径的轻门控：只判"相关性 + 命中数"，不规划下一跳。

    不过则整体升级进链式型循环（逃生门）；LLM 不可用时退回规则判定，
    避免因为门控故障把简单问题拖成多跳循环或直接无证据作答。
    """
    if hit_count is not None and hit_count <= 0:
        return {
            "sufficient": False,
            "quality": 0.0,
            "reason": "单次检索无命中，升级链式型多跳循环",
            "source": "rule-empty",
        }
    rule_fallback = {
        "sufficient": bool(hit_count),
        "quality": 0.5 if hit_count else 0.0,
        "reason": "轻门控不可用，按命中数放行" if hit_count else "轻门控不可用且命中数为零，升级链式型",
        "source": "fallback",
    }
    try:
        schema = LightGateDecision.model_json_schema()
        schema.update({"additionalProperties": False, "required": list(LightGateDecision.model_fields)})
        tier_model = resolve_tier_model(TIER_SMALL)
        base_llm = (
            get_langchain_llm(temperature=0.0, model=tier_model, module=MODULE_LIGHT_GATE)
            if tier_model
            else get_langchain_llm(temperature=0.0, module=MODULE_LIGHT_GATE)
        )
        llm = bind_structured_json(
            base_llm,
            schema_name="LightGateDecision",
            schema=schema,
        )
        nonce = new_nonce()
        response = await asyncio.wait_for(
            llm.ainvoke(
                [
                    SystemMessage(content=LIGHT_GATE_GUARD.render()),
                    HumanMessage(
                        content=PROMPT_REGISTRY.render(
                            LIGHT_GATE.name,
                            question=wrap_data_block("question", question, nonce),
                            output=wrap_data_block("retrieval_output", _compact_tool_output_for_gate(output), nonce),
                        )
                    ),
                ]
            ),
            timeout=float(get_settings().classifier_timeout_seconds),
        )
        parsed = _extract_json_object(str(response.content))
        if not parsed:
            return rule_fallback
        try:
            quality = max(0.0, min(float(parsed.get("quality", 0.5)), 1.0))
        except (TypeError, ValueError):
            quality = 0.5
        return {
            "sufficient": bool(parsed.get("sufficient")),
            "quality": quality,
            "reason": str(parsed.get("reason") or "").strip() or "轻门控已完成相关性判定",
            "source": "llm",
        }
    except Exception:
        logger.debug("Light gate failed, using rule fallback", exc_info=True)
        return rule_fallback


def _build_capability_card(kb_payload: dict[str, Any]) -> str:
    """把 list_kbs 的真实返回渲染成能力边界声明。

    刻意只输出库名与计数，不输出 kb_id —— 避免内部 ID 进入证据与答案正文。
    """
    kbs = kb_payload.get("kbs")
    if not isinstance(kbs, list) or not kbs:
        return STATIC_CAPABILITY_CARD
    total_docs = 0
    total_chunks = 0
    lines: list[str] = []
    for item in kbs:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "未命名知识库").strip()
        docs = int(item.get("document_count") or 0)
        chunks = int(item.get("chunk_count") or 0)
        total_docs += docs
        total_chunks += chunks
        lines.append(f"  - 《{name}》：{docs} 篇文献，{chunks} 个可检索分块")
    if not lines:
        return STATIC_CAPABILITY_CARD
    return (
        "资料范围声明（由系统实时数据生成，是最新且唯一可信的资料清单）：\n"
        f"- 当前共有 {len(lines)} 个可检索知识库，合计 {total_docs} 篇文献、{total_chunks} 个可检索分块。\n"
        "- 各库清单：\n" + "\n".join(lines) + "\n"
        "- 服务范围仅限当前知识库涵盖的主题；超出该范围的话题一律不在本系统资料范围内。"
        "- 回答资料范围类问题时，只能照此清单陈述，不得增删库名或数字。"
    )


def _format_kb_list(kb_payload: dict[str, Any]) -> str:
    """渲染库清单证据文本，只含库名与计数，不含任何内部 ID。"""
    kbs = kb_payload.get("kbs")
    if not isinstance(kbs, list) or not kbs:
        return "（未取得任何知识库）"
    lines: list[str] = []
    for item in kbs:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "未命名知识库").strip()
        docs = int(item.get("document_count") or 0)
        chunks = int(item.get("chunk_count") or 0)
        desc = str(item.get("description") or "").strip()
        suffix = f"；简介：{desc}" if desc else ""
        lines.append(f"- 《{name}》：{docs} 篇文献，{chunks} 个可检索分块{suffix}")
    return "\n".join(lines) if lines else "（未取得任何知识库）"


def _format_role_requirements(agent_code: str) -> str:
    contract = get_role_contract(agent_code)
    return "\n".join(f"- {item}" for item in contract.answer_requirements)


def _coverage_plan_text(classification: Any, steps: list[dict[str, Any]]) -> str:
    """把分解计划渲染成最终合成的"必须覆盖方面"清单。

    为什么需要：并列/综合型的分解计划此前只驱动检索，合成器看不到它——于是"检索了面积、
    答案却没有面积"这类维度丢失无人察觉（2026-09-12 实测）。清单把分类结论贯通到答案组织，
    让"分类标签"真正约束输出结构。

    仅 ≥2 条子查询（parallel/composite）构成清单；chain 的首跳单条只是起点，不算覆盖要求。
    每条压成单行并截断（分类器输出虽然过 schema 校验，但仍是模型产出，避免它伪造提示段）。
    """
    sub_queries = list(getattr(classification, "sub_queries", None) or [])
    if len(sub_queries) < 2:
        return ""
    zero_hit_ids = {
        step.get("sub_query_id") for step in steps if not step.get("hit_count")
    }
    lines: list[str] = []
    for index, sub_query in enumerate(sub_queries[:6], start=1):
        text = " ".join(str(getattr(sub_query, "query", "") or "").split())[:80]
        if not text:
            continue
        flag = "（本次检索零命中）" if getattr(sub_query, "id", None) in zero_hit_ids else ""
        lines.append(f"{getattr(sub_query, 'id', index)}) {text}{flag}")
    return "\n".join(lines)


async def _shadow_aggregate_plan_events(state: Any) -> AsyncGenerator[dict[str, Any], None]:
    """影子档专用：只为**留痕**跑一次规划，不改变执行路径、不消耗检索与抽取预算。

    对比对象是旧实现真正生效的规则解析结果——`parse_aggregation_rule` 只会给出**一个**
    算子，而新计划可以有多个阶段；两者差异（尤其"两段式需求被折叠成一段"）在这里变得
    可见。事件复用 `aggregate_progress`（stage=shadow-plan），不新增事件类型。

    探针用独立的 WorkflowState：影子运行**绝不能**污染真实证据容器。
    """
    from app.agent.aggregation import (
        build_aggregation_plan,
        parse_aggregation_rule,
    )
    from app.agent.graphs.aggregate import (
        _default_planner,
    )
    from app.agent.workflows import WorkflowState as _ProbeState

    synthesis = getattr(state.classification, "synthesis", None)
    probe = _ProbeState(
        question=state.question,
        context=state.context,
        chat_history=state.chat_history,
        tools={},
        classification=state.classification,
        retrieval_query=state.retrieval_query,
        resolved_question=state.resolved_question,
        budget=state.budget,
    )
    baseline = build_aggregation_plan(state.question, synthesis)
    try:
        plan = await _default_planner(probe, baseline)
    except Exception:
        logger.debug("Aggregate shadow planning failed", exc_info=True)
        return
    legacy = parse_aggregation_rule(synthesis, state.question)
    yield {
        "type": "aggregate_progress",
        "stage": "shadow-plan",
        "legacy_op": legacy.op,
        "legacy_basis": legacy.basis,
        "plan_kind": plan.kind,
        "plan_source": plan.source,
        "plan_stages": [stage.op for stage in plan.stages],
        "plan_block_ranking": plan.block_ranking,
        "sub_query_id": None,
    }


async def _shadow_composite_plan_events(state: Any) -> AsyncGenerator[dict[str, Any], None]:
    """影子档专用：只为**留痕**跑一次规划，不改变执行路径、不消耗检索与抽取预算。

    对比对象是旧实现真正生效的分类器分解计划（子查询清单 + 各自 qtype）——模型计划
    的差异（能力选择、依赖边、步骤数）在这里可见。事件复用 `aggregate_progress`
    （stage=shadow-plan），不新增事件类型。

    探针用独立的 WorkflowState：影子运行**绝不能**污染真实证据容器。
    """
    from app.agent.graphs.composite import (
        _default_planner,
        build_composite_baseline,
    )
    from app.agent.workflows import WorkflowState as _ProbeState

    probe = _ProbeState(
        question=state.question,
        context=state.context,
        chat_history=state.chat_history,
        tools={},
        classification=state.classification,
        retrieval_query=state.retrieval_query,
        resolved_question=state.resolved_question,
        budget=state.budget,
    )
    baseline = build_composite_baseline(state.classification)
    try:
        plan = await _default_planner(probe, baseline)
    except Exception:
        logger.debug("Composite shadow planning failed", exc_info=True)
        return
    legacy_items = list(getattr(state.classification, "sub_queries", None) or [])
    yield {
        "type": "aggregate_progress",
        "stage": "shadow-plan",
        "legacy_steps": len(legacy_items),
        "legacy_qtypes": [str(getattr(sq, "qtype", "") or "") for sq in legacy_items],
        "plan_source": plan.source,
        "plan_steps": len(plan.steps),
        "plan_capabilities": [step.capability for step in plan.steps],
        "plan_dep_edges": sum(len(step.depends_on) for step in plan.steps),
        "sub_query_id": None,
    }


async def _shadow_parallel_plan_events(state: Any) -> AsyncGenerator[dict[str, Any], None]:
    """影子档专用：只为**留痕**跑一次确定性规划，不改变执行路径、零预算消耗（无模型调用）。

    与聚合/综合影子档不同：并列型的规划是纯规则（分类器分解计划直译 + 模式判定 +
    预算裁剪），不存在"模型计划 vs 旧实现"的对比面——影子档的价值在**灰度观测**：
    记录每个并列请求的模式判定（证据级/答案级）与预算裁剪量，为开关推 active 提供
    事实依据。事件复用 `aggregate_progress`（stage=shadow-plan），不新增事件类型。

    探针用独立的 WorkflowState：影子运行**绝不能**污染真实证据容器。
    """
    from app.agent.graphs.parallel import (
        plan_parallel,
    )
    from app.agent.workflows import WorkflowState as _ProbeState

    probe = _ProbeState(
        question=state.question,
        context=state.context,
        chat_history=state.chat_history,
        tools={},
        classification=state.classification,
        retrieval_query=state.retrieval_query,
        resolved_question=state.resolved_question,
        budget=state.budget,
    )
    try:
        plan = plan_parallel(probe)
    except Exception:
        logger.debug("Parallel shadow planning failed", exc_info=True)
        return
    legacy_items = list(getattr(state.classification, "sub_queries", None) or [])
    yield {
        "type": "aggregate_progress",
        "stage": "shadow-plan",
        "legacy_sub_queries": len(legacy_items),
        "legacy_qtypes": [str(getattr(sq, "qtype", "") or "") for sq in legacy_items],
        "mode": plan["mode"],
        "planned": len(plan["planned"]),
        "skipped": plan["skipped"],
        "sub_query_id": None,
    }


def _reflection_mod():
    """`app.agent.reflection` 顶层导入 chain（复用 JSON 提取/引用标记口径），
    因此 chain 只能在函数内延迟导入它——写错就在 import 期直接循环依赖崩溃。"""
    from app.agent import reflection as reflection_mod

    return reflection_mod


def _synthesis_graph_runner():
    """返回 (初始状态构造器, 图执行器)。与入口图/聚合图的接线方式一致：
    chain 顶层不 import graphs 包，一律延迟导入。"""
    from app.agent.graphs.synthesis import initial_synthesis_state, run_synthesis_graph

    return initial_synthesis_state, run_synthesis_graph


def _citation_index_for(citations: list[dict] | None) -> str:
    """渲染编号清单（去重 → 编号 → 文本）。

    `_final_messages`（合成器所见）、Reflection 的评审与修订（评审器/修订器所见）
    三处**共用本函数**——否则三方对"编号 1..N 对应哪一条"的理解会漂移，
    表现为修订器"顺手改了引用编号"却通过了保真闸。
    """
    return _citation_index_text(_assign_citation_markers(_dedupe_citations(citations or [])))


async def _run_zero_hit_recheck(
    *,
    classification: Any,
    steps: list[dict],
    evidence: list[str],
    citations: list[dict],
    evidence_ids: set[str],
    tools: dict[str, Any],
    question: str,
    attempted: set[int],
    fallback_use_graph: bool = False,
) -> AsyncGenerator[dict[str, Any], None]:
    """对零命中子题做一次改式重试（≤`MAX_RECHECK_TARGETS` 个目标、每目标 1 次检索）。

    与 D3（评审后补检）的分工：本函数在**合成前**执行，新证据直接进证据池与草稿——
    比"修订阶段补证据"便宜且效果更好；D3 只兜"本函数没碰过的零命中子题"
    （调用方用 `attempted` 过滤）。事件用标准 search_documents tool_start/tool_end
    形状（非新事件类型，前端零改动）；代价上界 = 2 次检索，与工作流预算闸独立。
    常开逻辑（2026-09-30 定案：不设部署开关），由目标上限与每目标 1 次检索兜住代价。
    """
    targets = execution_recheck_targets(zero_hit_sub_queries(classification, steps))
    if not targets:
        return



    sub_graph_flags: dict[int, bool | None] = {
        int(getattr(sq, "id", 0) or 0): getattr(sq, "needs_graph", None)
        for sq in (getattr(classification, "sub_queries", None) or [])
    }
    for target in targets:
        alt = route_error_alt_query(target, question)
        if not alt:
            continue
        attempted.add(target.sub_id)
        tool_input = _sanitize_tool_input(
            "search_documents",
            {"query": alt, "top_k": DEFAULT_SEARCH_TOP_K},
            alt,
            top_k_max=max(DEFAULT_SEARCH_TOP_K, 12),
        )

        target_flag = sub_graph_flags.get(int(target.sub_id))
        effective_flag = (
            target_flag if target_flag is not None
            else getattr(classification, "needs_graph", None)
        )
        recheck_use_graph = True if effective_flag is False else None
        event_use_graph = True if recheck_use_graph is not None else fallback_use_graph
        yield {"type": "tool_start", "tool": "search_documents", "input": tool_input, "sub_query_id": target.sub_id,
               "use_graph": event_use_graph}
        outcome = await _invoke_search_tool(tools, tool_input, use_graph=recheck_use_graph)
        output = str(outcome.get("output") or "")
        payload = outcome.get("payload") or {}
        duration_ms = int(outcome.get("duration_ms") or 0)
        hit_count = _hit_count_from_payload(payload)
        _collect_payload_ids(payload, evidence_ids)
        if isinstance(payload.get("citations"), list):
            citations.extend(payload["citations"])
        steps.append({
            "tool": "search_documents",
            "input": tool_input,
            "duration_ms": duration_ms,
            "hit_count": hit_count,
            "sub_query_id": target.sub_id,
            "use_graph": event_use_graph,
            "summary": output[:2000],
        })
        if hit_count:
            evidence.append(f"[补检 子问题 {target.sub_id}｜{alt}]\n{output}")
            logger.info(
                "Route-error execution recheck hit (sub_query=%d, hits=%d, alt=%.60s)",
                target.sub_id, hit_count, alt,
            )
        else:
            logger.info("Route-error execution recheck still zero-hit (sub_query=%d)", target.sub_id)
        yield {
            "type": "tool_end",
            "tool": "search_documents",
            "input": tool_input,
            "duration_ms": duration_ms,
            "hit_count": hit_count,
            "use_graph": event_use_graph,
            "summary": output[:300],
            "result": _tool_result_summary("search_documents", payload),
            "sub_query_id": target.sub_id,
        }


def _make_recheck_hook(
    tools: dict[str, Any],
    question: str,
    classification: Any = None,
) -> Any:
    """单子题补检回调：换一个确定不同的检索式重试一次，产出补检证据。

    代价上界：每目标至多 1 次检索（目标数上限在 `route_error.recheck_targets`）；
    `_invoke_agent_tool` 内部自带失败兜底（不抛出），此处的 try/except 是第二道闸。
    刻意**不走 `_rewrite_query`**：零命中子题的 query 与原问题都已在工作流首跳/补跳
    试过，原样重试必然还是零命中；备选式由 `route_error.alt_query_for` 确定性构造
    （purpose 增强），把改写 LLM 的成本与延迟留给后续阶段按误报率数据决策。
    """
    sub_graph_flags: dict[int, bool | None] = {
        int(getattr(sq, "id", 0) or 0): getattr(sq, "needs_graph", None)
        for sq in (getattr(classification, "sub_queries", None) or [])
    }

    async def hook(target: RecheckTarget) -> dict[str, Any] | None:
        alt = route_error_alt_query(target, question)
        if not alt:
            return None
        tool_input = _sanitize_tool_input(
            "search_documents",
            {"query": alt, "top_k": DEFAULT_SEARCH_TOP_K},
            alt,
            top_k_max=max(DEFAULT_SEARCH_TOP_K, 12),
        )

        target_flag = sub_graph_flags.get(int(target.sub_id))
        effective_flag = (
            target_flag if target_flag is not None
            else getattr(classification, "needs_graph", None)
        )
        recheck_use_graph = True if effective_flag is False else None
        outcome = await _invoke_search_tool(tools, tool_input, use_graph=recheck_use_graph)
        output = str(outcome.get("output") or "")
        payload = outcome.get("payload") or {}
        if not _hit_count_from_payload(payload):
            logger.info("Route-error recheck retry still zero-hit (sub_query=%d)", target.sub_id)
            return None
        ids: set[str] = set()
        _collect_payload_ids(payload, ids)
        return {
            "evidence": [f"[补检 子问题 {target.sub_id}｜{alt}]\n{output}"],
            "citations": list(payload.get("citations") or []),
            "evidence_ids": ids,
        }

    return hook


def _reflection_input_for(
    *,
    question: str,
    resolved_question: str,
    evidence_text: str,
    coverage_plan: str,
    citations: list[dict],
    budget: Any,
    canary: str | None,
    known_ids: set[str] | frozenset[str] | None,
    zero_hit_sub_queries: tuple = (),
    recheck_hook: Any = None,
    skeleton: str = "",
) -> Any | None:
    """把触发门控与素材装配收敛到一处，避免三个收尾点各写一遍口径。

    `off` 档或未命中触发条件时返回 `None`，收尾点据此走原来的单次流式合成——
    这是"默认行为逐字不变"的开关落点（与 `agent_intake_graph_mode` 同一套写法）。
    """
    reflection = _reflection_mod()
    settings = reflection.resolve_reflection_settings()
    trigger = reflection.reflection_trigger(
        settings,
        research=bool(getattr(budget, "research", False)),
    )
    if trigger is None:
        return None
    numbered = _assign_citation_markers(_dedupe_citations(citations or []))
    markers = frozenset(
        int(item["marker"]) for item in numbered if item.get("marker") is not None
    )
    return reflection.ReflectionInput(
        question=question,
        resolved_question=resolved_question,
        evidence_text=evidence_text,
        coverage_plan=coverage_plan,
        citation_index=_citation_index_for(citations),
        citation_markers=markers,
        settings=settings,
        trigger=trigger,
        canary=canary,
        known_ids=known_ids,

        citations_raw=tuple(citations or []),
        zero_hit_sub_queries=zero_hit_sub_queries,
        recheck_hook=recheck_hook,
        skeleton=skeleton,
    )


async def _prepare_output_skills_ctx(
    context: AgentContext,
    question: str,
) -> OutputSkillContext | None:
    """Phase 1 挂载点预备（docs §4.4）：resolve → prepare → 模型按需挑选；fail-open 不抛出。"""
    try:
        bundle = await resolve_skills("output", question)
    except Exception as exc:
        logger.warning("skill mount failed: stage=output (%s: %s)", type(exc).__name__, exc)
        return None
    ctx = prepare_output_skills(bundle)
    if ctx is None:
        return None
    if ctx.bundle.injected and not ctx.bundle.fail_open:
        try:
            from app.agent.skills.selector import (
                filter_bundle_skills,
                select_skills,
                split_routed_skills,
            )




            semantic, routed = split_routed_skills(list(ctx.bundle.injected))
            selected, selection_trace = await select_skills(question, semantic)
            keep_keys = [s.skill_key for s in selected] + [s.skill_key for s in routed]
            ctx.bundle = filter_bundle_skills(ctx.bundle, keep_keys)
            ctx.trace["model_selection"] = selection_trace
            ctx.trace["qtype_routed"] = [s.skill_key for s in routed]
            ctx.trace["injected"] = [{"key": s.skill_key, "version": s.version} for s in ctx.bundle.injected]
        except Exception as exc:
            logger.warning("skill model selection failed, keep full bundle (%s: %s)", type(exc).__name__, exc)
    context.skills_trace["output"] = ctx
    return ctx







_PENDING_SKILL_MOUNT_EVENTS: ContextVar[list[dict[str, Any]]] = ContextVar(
    "pending_skill_mount_events", default=[]
)

_STAGE_LABELS: dict[str, str] = {
    "classify": "问题分类",
    "retrieve_route": "检索路由",
    "review": "答案评审",
    "output": "答案合成",
}


def _skills_event_label(skills: list[dict[str, Any]], resources: list[dict[str, Any]]) -> str:
    """构造「技能加载」步骤标签：skill 名 + 具体命中的参考资料文件（哪个部分被用上）。"""
    by_skill: dict[str, list[str]] = {}
    for r in resources:
        by_skill.setdefault(str(r.get("skill") or ""), []).append(str(r.get("path") or ""))
    parts: list[str] = []
    for s in skills:
        name = str(s.get("display_name") or s.get("skill_key") or "")
        refs = by_skill.get(str(s.get("skill_key") or ""), [])
        parts.append(f"{name}（含参考：{'、'.join(refs)}）" if refs else name)
    return "技能加载：" + "、".join(parts) if parts else "技能加载"


def _skill_mount_event_pair(
    stage: str,
    slot: str | None,
    ctx: Any,
) -> list[dict[str, Any]]:
    skills = [
        {"skill_key": s.skill_key, "display_name": s.display_name or s.skill_key, "version": s.version}
        for s in ctx.bundle.injected
    ]
    resources = [
        {"skill": r.skill_key, "path": r.path} for r in getattr(ctx.bundle, "resources", ())
    ]
    stage_text = _STAGE_LABELS.get(stage, stage)
    if slot:
        stage_text = f"{stage_text}·{slot}"
    label = f"技能加载（{stage_text}）：{_skills_event_label(skills, resources)[len('技能加载：'):]}"
    payload = {"query": "", "stage": stage, "slot": slot or "", "skills": skills, "resources": resources}
    return [
        {"type": "tool_start", "tool": "skills", "label": label, "input": payload},
        {
            "type": "tool_end", "tool": "skills",
            "input": payload, "duration_ms": 0, "hit_count": len(skills),
            "summary": label, "result": {"skills": skills, "resources": resources},
        },
    ]


def _queue_skill_mount_events(events: list[dict[str, Any]]) -> None:
    if events:
        _PENDING_SKILL_MOUNT_EVENTS.set([*_PENDING_SKILL_MOUNT_EVENTS.get(), *events])


def _drain_skill_mount_events() -> list[dict[str, Any]]:
    pending = _PENDING_SKILL_MOUNT_EVENTS.get()
    if pending:
        _PENDING_SKILL_MOUNT_EVENTS.set([])
    return pending


async def _mount_stage_skills(
    stage: str,
    question: str,
    rendered: str,
    *,
    slot: str | None = None,
) -> str:
    """Phase 2/3/4 挂载点统一入口：resolve → prepare → append；全程 fail-open。"""
    try:
        bundle = await resolve_skills(stage, question, slot=slot)
        ctx = prepare_output_skills(bundle)
        if ctx is None:
            return rendered
        text = apply_output_skills(ctx, rendered)
        set_trace_metadata({f"skills_{stage}": ctx.trace})
        if ctx.bundle.injected:
            _queue_skill_mount_events(_skill_mount_event_pair(stage, slot, ctx))
        return text
    except Exception as exc:
        logger.warning("skill mount failed: stage=%s (%s: %s)", stage, type(exc).__name__, exc)
        return rendered


def _final_messages(
    question: str,
    evidence: list[str],
    agent_code: str,
    chat_history: list[dict] | None = None,
    session_summary: str | None = None,
    memories: list[str] | None = None,
    resolved_question: str | None = None,
    canary: str | None = None,
    capability_card: str | None = None,
    meta_context: str = "",
    coverage_plan: str = "",
    citations: list[dict] | None = None,
    requirements_block: str = "",
    skills_ctx: OutputSkillContext | None = None,
    qtype: str | None = None,
) -> list[Any]:

    resolved = resolved_question or question
    contract = get_role_contract(agent_code)


    nonce = new_nonce()

    citation_index = _citation_index_for(citations)
    evidence_text = (
        "\n\n".join(evidence) if evidence else "（无工具证据；如果是直接对话，按能力范围回答）"
    )
    system_content = PROMPT_REGISTRY.render(
        FINAL_ANSWER.name,
        capability_card=capability_card or STATIC_CAPABILITY_CARD,
        role_instruction=contract.response_style,
        role_requirements=_format_role_requirements(agent_code),
        question=question,
        resolved_question=resolved,
        evidence=wrap_data_block("evidence", evidence_text, nonce),
        session_summary=wrap_data_block("session_summary", session_summary or "（无）", nonce),
        memories=wrap_data_block(
            "memories",
            "\n".join(f"- {m}" for m in memories) if memories else "（无）",
            nonce,
        ),
        meta_context=wrap_data_block("meta_context", meta_context or "（无）", nonce),
        coverage_plan=coverage_plan or "（无）",

        citation_index=wrap_data_block("citation_index", citation_index or "（无）", nonce),
    )
    if skills_ctx is not None:


        skills_ctx = route_output_skills(skills_ctx, qtype)


        system_content = apply_output_skills(skills_ctx, system_content)
        set_trace_metadata({"skills_output": skills_ctx.trace})
    if canary:

        system_content += "\n\n" + CANARY_GUARD_LINE.format(canary=canary)
    return [
        SystemMessage(system_content),
        *_to_messages(chat_history),



        *([HumanMessage(content=requirements_block)] if requirements_block else []),
        HumanMessage(content=resolved),
    ]


async def _stream_final_answer(
    messages: list[Any],
    *,
    canary: str | None = None,
    known_ids: set[str] | frozenset[str] | None = None,
    skill_canary: str | None = None,
) -> AsyncGenerator[str, None]:
    answer_filter = _StreamingAnswerFilter(canary=canary, known_ids=known_ids, skill_canary=skill_canary)
    tier_model = resolve_tier_model(TIER_LARGE)







    async for chunk in astream_with_fallback(
        messages,
        builder=get_langchain_llm,
        stage="final_answer",
        module=MODULE_FINAL_ANSWER,
        model=tier_model,
        builder_timeout=0,
        first_chunk_timeout=0,
    ):
        token = chunk.content
        if not token or answer_filter.finished:
            continue
        text = str(token).replace("\r", "")
        clean_delta = answer_filter.feed(text)
        if clean_delta:
            yield clean_delta
    closing_delta = answer_filter.close()
    if closing_delta:
        yield closing_delta






_EVIDENCE_EXPORT_PLACEHOLDER = "（仅证据模式：未生成综合答案）"


def _render_evidence_for_synthesis(
    evidence: list[str],
    *,
    research: bool,
    history_chars: int = 0,
) -> tuple[list[str], dict[str, Any]]:
    """按证据池策略组织证据。

    这是"上下文膨胀导致模型读丢了"的正面解法：研究模式下按 `sub_query_id` 分组、
    组内 top-k、块内在 chunk 边界压缩。**未触发压缩时返回值与入参逐字一致**，
    因此常规模式的证据形态与改造前完全相同（不变式，有单测守护）。
    `history_chars`：合成 prompt 里对话历史占用的字符数——历史超出基线（4k）的
    部分会降低压缩触发线与全池上限，防止"中等证据 + 长历史"组合超窗。
    """
    pool = EvidencePool.from_blocks(evidence)
    stats = pool.stats(research=research, history_chars=history_chars)
    if not stats["compressed"]:
        return list(evidence), stats
    return [pool.render(research=research, history_chars=history_chars)], stats


async def _replay_answer(
    text: str,
    *,
    chunk_chars: int,
    interval_ms: int,
) -> AsyncGenerator[str, None]:
    """反思档专用：草稿只进了思考区，答案区等内容定稿后由这里逐字重播。

    为什么不是"直接把草稿当答案流"：那样答案区会先给一版草稿，若修订被采纳还要整段替换，
    用户会看到内容被改写。重播的代价是答案区多等一遍全文长度（用户已明确选此档），
    收益是答案区**只出现最终版本**。节奏由 `AGENT_SYNTHESIS_REFLECTION_REPLAY_*` 控制；
    末片之后不再 sleep，避免无谓地多等一个间隔。
    """
    size = max(1, int(chunk_chars))
    interval = max(0, int(interval_ms)) / 1000.0
    for start in range(0, len(text), size):
        yield text[start:start + size]
        if interval and start + size < len(text):
            await asyncio.sleep(interval)


async def _stream_synthesis(
    *,
    messages: list[Any],
    question: str,
    citations: list[dict],
    evidence: list[str],
    canary: str | None,
    known_ids: set[str] | frozenset[str] | None,
    evidence_only: bool = False,
    reflection_input: Any | None = None,
    replay_interval_ms: int | None = None,
    skill_canary: str | None = None,
    skills_ctx: Any | None = None,
    skeleton: str = "",
) -> AsyncGenerator[dict[str, Any], None]:
    """把所有工作流的"最后一步"收敛到一处。

    这样 5 个收尾点（简单型快路径 / 复杂工作流 / 元对话 / direct / 链式型循环）
    不会各自实现一遍证据导出，也不会出现某个路径漏掉引用去重的不一致。

    `reflection_input` 非空时，合成阶段替换为 LangGraph 反思子图
    （草稿流式 → 结构化评审 → 定向修订 → 保真闸）；子图内事件原样透传，
    引用筛选改用**最终采纳**的正文——否则草稿用过的编号会被带进引用区。

    `replay_interval_ms` 只对反思档的重播生效：`None` 用部署配置的节奏（**流式**入口，
    有 SSE 消费者在看，逐字重播才有意义）；非流式入口（`run_agent`）传 `0` —— 它把
    delta 聚合成一个字符串，等待纯属给调用方加延迟，且聚合结果与节奏无关。
    """
    unique_citations = _dedupe_citations(citations)
    unique_citations = _assign_citation_markers(unique_citations)
    if evidence_only:
        pool = EvidencePool.from_blocks(evidence)
        stats = pool.stats(research=False)
        items = pool.export_items()
        yield {"type": "tool_start", "tool": "evidence_export", "input": {"query": question}}
        yield {
            "type": "evidence_export",
            "query": question,
            "items": items,
            "stats": stats,
            "citations": unique_citations,
        }
        yield {"type": "delta", "content": _evidence_export_notice(len(items), stats.get("groups") or 0, len(unique_citations))}
        yield {
            "type": "tool_end",
            "tool": "evidence_export",
            "input": {"query": question},
            "duration_ms": 0,
            "hit_count": len(items),
            "summary": f"导出 {len(items)} 个证据块",
            "result": stats,
        }
        if unique_citations:
            yield {"type": "citations", "items": unique_citations}
        return



    if skills_ctx is not None and getattr(skills_ctx.bundle, "injected", ()):
        _used = [
            {"skill_key": s.skill_key, "display_name": s.display_name or s.skill_key, "version": s.version}
            for s in skills_ctx.bundle.injected
        ]
        _used_resources = [
            {"skill": r.skill_key, "path": r.path} for r in getattr(skills_ctx.bundle, "resources", ())
        ]

        _label = f"技能加载（{_STAGE_LABELS.get('output', '答案合成')}）：{_skills_event_label(_used, _used_resources)[len('技能加载：'):]}"
        yield {"type": "tool_start", "tool": "skills", "label": _label, "input": {"query": question, "skills": _used, "resources": _used_resources}}
        yield {
            "type": "tool_end",
            "tool": "skills",
            "input": {"query": question},
            "duration_ms": 0,
            "hit_count": len(_used),
            "summary": _label,
            "result": {"skills": _used, "resources": _used_resources},
        }
    yield {"type": "tool_start", "tool": "final_answer", "input": {"query": question}}
    answer_text = ""
    replay_text = ""
    replay_instant = True
    streamed: list[str] = []
    recheck_citations: list[dict] = []
    if reflection_input is not None:
        try:
            make_state, run_graph = _synthesis_graph_runner()
            async for item in run_graph(make_state(messages, reflection_input)):
                if isinstance(item, tuple):
                    if item and item[0] == "__final_state__":
                        final_state = item[1] or {}
                        answer_text = str(final_state.get("current") or "")
                        recheck_citations = list(final_state.get("recheck_citations") or [])



                        replay_instant = int(final_state.get("pushed") or 0) == 0
                    continue
                if not isinstance(item, dict):
                    continue
                if item.get("type") == "answer_draft":
                    streamed.append(str(item.get("content") or ""))
                yield item
        except Exception:
            logger.warning("Synthesis reflection graph failed; degrading to streamed draft", exc_info=True)
            answer_text = ""
        if not answer_text:
            answer_text = "".join(streamed)
            if answer_text:
                logger.warning(
                    "Synthesis reflection produced no final text; using streamed draft (%d chars)", len(answer_text)
                )
        replay_text = answer_text
    if not answer_text:
        answer_parts: list[str] = []
        try:
            final_answer_kwargs: dict[str, Any] = {"canary": canary, "known_ids": known_ids}
            if skill_canary:
                final_answer_kwargs["skill_canary"] = skill_canary
            async for line in _stream_final_answer(messages, **final_answer_kwargs):
                answer_parts.append(line)
                yield {"type": "delta", "content": line}
        except ModelUnavailableError as exc:



            logger.error(
                "Synthesis aborted: no model candidate available | stage=%s | attempts=%d | errors=%s",
                exc.stage, exc.attempts, " | ".join(exc.errors[-6:]) or "-",
            )
            yield {
                "type": "model_fallback",
                "stage": exc.stage,
                "degraded": "model_unavailable",
                "attempts": exc.attempts,
                "errors": exc.errors[-6:],
            }
            yield {
                "type": "delta",
                "content": MODEL_UNAVAILABLE_MESSAGE,
                "degraded": "model_unavailable",
            }
            return
        answer_text = "".join(answer_parts)
    if replay_text:
        pacing = reflection_input.settings
        if replay_instant:


            yield {"type": "delta", "content": replay_text}
        else:



            interval_ms = pacing.replay_interval_ms if replay_interval_ms is None else max(0, int(replay_interval_ms))
            async for chunk in _replay_answer(
                replay_text,
                chunk_chars=pacing.replay_chunk_chars,
                interval_ms=interval_ms,
            ):
                yield {"type": "delta", "content": chunk}


    if recheck_citations:

        unique_citations = _assign_citation_markers(_dedupe_citations([*citations, *recheck_citations]))
    cited_citations = _select_cited_citations(unique_citations, answer_text)
    if cited_citations:
        yield {"type": "citations", "items": cited_citations}


    if skeleton:
        _violations = validate_structure(answer_text, skeleton)
        set_trace_metadata({
            "structure_check": {
                "skeleton": skeleton,
                "passed": not _violations,
                "violations": _violations,
            }
        })
        if _violations:
            logger.warning(
                "Structure check flagged %d violation(s) (skeleton=%s): %s",
                len(_violations), skeleton, "; ".join(_violations[:3]),
            )


def _evidence_export_notice(blocks: int, groups: int, citations: int) -> str:
    """生成仅证据模式的说明文案。

    刻意不调用 LLM：证据导出的价值就是"零合成"，多一次调用反而污染评测口径。
    """
    return (
        f"{_EVIDENCE_EXPORT_PLACEHOLDER}本次共导出 {blocks} 个证据块（{groups} 组）、"
        f"{citations} 条引用，明细见 evidence_export 事件。"
    )







_META_LEAK_TOKENS: tuple[str, ...] = (
    "通义千问", "qwen", "阿里云", "达摩院", "deepseek", "chatgpt", "openai", "claude", "gemini",
    "大语言模型", "大规模语言模型", "语言模型",
)


def _strip_meta_leak_sentences(text: str) -> str:
    """按句子边界拆分，丢弃含身份泄露词的句子（14b 对提示词禁令不稳定，程序化兜底）。

    全部句子都被剥离时返回空串——调用方（两档收尾）会退化为合成路径，
    由 FINAL_ANSWER 的钉死人设重新作答，保证不会输出空答案。
    """
    value = str(text or "").strip()
    if not value:
        return ""
    pieces: list[str] = re.split(r"(?<=[。！？!?；;\n])", value)
    kept = [
        piece for piece in pieces
        if piece.strip() and not any(token in piece.lower() for token in _META_LEAK_TOKENS)
    ]
    if not kept:
        return ""
    return "".join(kept).strip()


def _sanitize_meta_answer(text: str, known_ids: set[str] | frozenset[str]) -> str:
    """先剥离泄露底层身份的句子，再剥离可信集合之外的系统格式 ID（与收尾过滤器同口径）。

    快路径不经 `_stream_final_answer` 的流式过滤器，这里补一次等效清洗，
    保证非检索答案正文不泄露系统 ID（引用强制不变式）与底层模型身份。
    """
    scrubbed = _strip_meta_leak_sentences(str(text or ""))
    answer_filter = _StreamingNeedleFilter(known_ids=known_ids)
    return answer_filter.feed(scrubbed) + answer_filter.close()


async def _stream_meta_branch(
    gate_result,
    message: str,
    context: AgentContext,
    chat_history: list[dict] | None,
    captured: dict[str, Any],
    *,
    resolved_question: str | None = None,
    memories: list[str] | None = None,
) -> AsyncGenerator[dict[str, Any], None]:
    """消费 autonomous 分支：工具事件直接透传，autonomous_result 写入 captured。

    `resolved_question` 与 `message` 一并向分支下发，作为**子句的语境**：子句按铺满校验
    逐字取自原句，可能不含主语或含裸指代（实测「你怎么看它的用途」被答成"项目A
    的用途"），分支必须能按完整问题消解指代（详见 diagnosis 文档 §2.3）。
    """
    from app.agent.autonomous import (
        run_non_retrieval_branch,
    )

    clauses = list(gate_result.non_retrieval_subqueries or []) or [message]
    async for event in run_non_retrieval_branch(
        clauses=clauses,
        message=message,
        context=context,
        chat_history=chat_history,
        resolved_question=resolved_question,
        memories=memories,
    ):
        if event["type"] == "autonomous_result":
            captured.update(event["result"])
        else:
            yield event


async def _finish_meta_only(
    *,
    message: str,
    context: AgentContext,
    chat_history: list[dict] | None,
    memories: list[str],
    resolved_question: str,
    branch: dict[str, Any],
) -> AsyncGenerator[dict[str, Any], None]:
    """快路径（未取证纯静态元话术）→ 前缀直接拼接，零额外合成调用；
    合成路径（已取证或无答案退化）→ 统一走 `_stream_synthesis()`。"""
    answer_text = str(branch.get("answer_text") or "").strip()
    evidence = list(branch.get("evidence") or [])
    evidence_ids = set(branch.get("evidence_ids") or [])
    citations = list(branch.get("citations") or [])
    if answer_text and branch.get("finish_path") == "fast" and not evidence:
        clean = _sanitize_meta_answer(answer_text, evidence_ids)
        if clean:
            yield {"type": "delta", "content": clean}
        return
    canary = new_canary()
    output_skills_ctx = await _prepare_output_skills_ctx(context, resolved_question)
    messages = _final_messages(
        message, evidence, context.agent_code, chat_history,
        session_summary=context.session_summary, memories=memories,
        resolved_question=resolved_question, canary=canary,
        meta_context="",
        citations=citations,
        skills_ctx=output_skills_ctx,
        qtype="meta",
    )
    async for event in _stream_synthesis(
        messages=messages, question=message, citations=citations, evidence=evidence,
        canary=canary, known_ids=evidence_ids, evidence_only=context.evidence_only,
        skill_canary=output_skills_ctx.skill_canary if output_skills_ctx else None,
        skills_ctx=output_skills_ctx,
    ):
        yield event


async def _stream_rejection(
    *,
    message: str,
    context: AgentContext,
    chat_history: list[dict] | None,
    memories: list[str],
    resolved_question: str,
) -> AsyncGenerator[dict[str, Any], None]:
    """复用 `_finish_meta_only` 的快路径（`finish_path=fast` + 无证据）输出固定文案。

    **刻意零 LLM 调用**：拒答文案是静态文本，不应再经过任何模型——否则注入
    载荷又获得一次影响模型的机会，且白跑一次生成开销。事件形状与常规收尾
    完全一致（delta + 收尾），前端与落库无需改动。
    """
    async for event in _finish_meta_only(
        message=message,
        context=context,
        chat_history=chat_history,
        memories=memories,
        resolved_question=resolved_question,
        branch={
            "answer_text": REJECTION_ANSWER,
            "finish_path": "fast",
            "evidence": [],
            "citations": [],
            "evidence_ids": set(),
        },
    ):
        yield event


@observe(name="agent.run")
async def run_agent(
    message: str,
    context: AgentContext,
    chat_history: list[dict] | None = None,
    *,
    allow_confirm: bool = False,
    resume_token: str = "",
    resume_answer: str = "",
    force_retrieve_all: bool = False,
) -> dict[str, Any]:
    """非流式调用：返回答案、引用与工具轨迹。"""
    answer_parts: list[str] = []
    citations: list[dict] = []
    steps: list[dict] = []
    rewrite: dict[str, Any] | None = None
    agenda_advances: list[dict[str, Any]] = []
    tool_plan: dict[str, Any] | None = None
    workflow_classification: dict[str, Any] | None = None
    context_resolution: dict[str, Any] | None = None
    evidence_export: dict[str, Any] | None = None
    research_mode: dict[str, Any] | None = None
    tool_budget: dict[str, Any] | None = None
    evidence_pool: dict[str, Any] | None = None
    intent_gate: dict[str, Any] | None = None
    intent_confirm: dict[str, Any] | None = None
    paused = False
    update_trace_attributes(
        user_id=context.uid, session_id=context.session_id or "",
    )
    async for event in _run_agent_workflow(
        message,
        context,
        chat_history,
        allow_confirm=allow_confirm,
        resume_token=resume_token,
        resume_answer=resume_answer,
        force_retrieve_all=force_retrieve_all,


        replay_interval_ms=0,
    ):
        trace_workflow_event(
            event, user_id=context.uid, session_id=context.session_id or "",
        )
        if event["type"] == "delta":
            answer_parts.append(event["content"])
        elif event["type"] == "answer_revision":


            answer_parts = [event["content"]]


        elif event["type"] == "citations":
            citations = event["items"]
        elif event["type"] == "evidence_export":
            evidence_export = event
        elif event["type"] == "research_mode":
            research_mode = {
                "enabled": event.get("enabled", False),
                "denied": event.get("denied", ""),
                "tier": event.get("tier", ""),
            }
        elif event["type"] == "budget":
            tool_budget = {key: value for key, value in event.items() if key != "type"}
        elif event["type"] == "evidence_pool":
            evidence_pool = {key: value for key, value in event.items() if key != "type"}
        elif event["type"] == "intent_gate":
            intent_gate = {key: value for key, value in event.items() if key != "type"}
        elif event["type"] == "intent_confirm":
            stage = str(event.get("stage") or "")
            record = {key: value for key, value in event.items() if key != "type"}


            intent_confirm = {**(intent_confirm or {}), **record, "stage": stage}
            paused = stage == "request"
        elif event["type"] == "classification":
            workflow_classification = {
                "workflow": event["workflow"],
                "confidence": event["confidence"],
                "reason": event["reason"],
                "source": event["source"],
                "sub_queries": event.get("sub_queries", []),
                "synthesis": event.get("synthesis", ""),
                "note": event.get("note", ""),
                "mode": event.get("mode"),
            }
        elif event["type"] == "rewrite":
            rewrite = {
                "rewritten_query": event["rewritten_query"],
                "search_keywords": event.get("search_keywords", []),
            }
        elif event["type"] == "plan":
            tool_plan = {
                "route": event["route"],
                "query": event["query"],
                "reason": event["reason"],
                "confidence": event["confidence"],
                "source": event["source"],
            }
        elif event["type"] == "agenda_advance":
            agenda_advances.append(
                {
                    "index": event.get("index"),
                    "total": event.get("total"),
                    "query": event.get("query"),
                    "completed_reason": event.get("completed_reason"),
                }
            )
        elif event["type"] == "context_resolve":
            context_resolution = {
                "resolved_question": event["resolved_question"],
                "original": event.get("original"),
            }
        elif event["type"] == "tool_end":
            steps.append(
                {
                    "tool": event["tool"],
                    "input": event.get("input") or {},
                    "output": event.get("summary"),
                    "duration_ms": event.get("duration_ms"),
                    "hit_count": event.get("hit_count"),
                }
            )
    return {
        "answer": _clean_summary("".join(answer_parts)) or "已完成处理。",
        "citations": citations,
        "intermediate_steps": steps,
        "query_rewrite": rewrite,
        "agenda_advances": agenda_advances,
        "tool_plan": tool_plan,
        "workflow_classification": workflow_classification,
        "context_resolution": context_resolution,
        "research_mode": research_mode,
        "tool_budget": tool_budget,
        "evidence_pool": evidence_pool,
        "evidence_export": evidence_export,
        "intent_gate": intent_gate,
        "intent_confirm": intent_confirm,
        "paused": paused,
    }


def _stream_events_to_answer_text(items: Iterable[Any]) -> str:
    """把工作流事件流合并为最终答案文本，作为 agent.stream span 的 output。

    **只认 `delta`**：反思档下 `delta` 就是定稿（chain 在收尾阶段逐字重播），
    而 `answer_draft` 是**评审对象**、不是答案——把它也累积进来，trace 里的答案
    会变成"草稿 + 定稿"两遍。`answer_revision` 属已退役的旧契约（当年草稿直接进答案区、
    靠它整段替换），这里保留覆盖语义仅作向后兼容兜底。
    """
    parts: list[str] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        event_type = item.get("type")
        if event_type == "delta":
            parts.append(str(item.get("content", "")))
        elif event_type == "answer_revision":
            parts = [str(item.get("content", ""))]

    return "".join(parts)


@observe_stream(
    name="agent.stream",
    transform_to_string=_stream_events_to_answer_text,
)
async def stream_agent_events(
    message: str,
    context: AgentContext,
    chat_history: list[dict] | None = None,
    *,
    allow_confirm: bool = False,
    resume_token: str = "",
    resume_answer: str = "",
    force_retrieve_all: bool = False,
) -> AsyncGenerator[dict[str, Any], None]:
    """
    流式事件生成器。

    Yields:
        {"type": "session", "session_id": ...}
        {"type": "classification", "workflow": ..., "confidence": ..., "sub_queries": [...]}  # 类型分类结果
        {"type": "workflow_escalation", "from": ..., "to": ..., "reason": ...}  # 工作流升降级（逃生门）
        {"type": "light_gate", "quality": ..., "sufficient": ..., "reason": ...}  # 简单型轻门控
        {"type": "sub_queries", "workflow": ..., "mode": ..., "items": [...]}  # 分解计划与聚合模式
        {"type": "sub_query_start", "id": ..., "query": ..., "qtype": ...}  # 子问题取证开始
        {"type": "sub_query_end", "id": ..., "hit_count": ..., "answer": ...}  # 子问题取证结束
        {"type": "aggregate_progress", "stage": "collect|extract|extract-done|aggregate|sub-answer", ...}  # 聚合流水线进度（sub-answer=子答案生成前的心跳，覆盖实测 12.9s 静默）
        {"type": "research_mode", "enabled": ..., "denied": ..., "tier": ...}  # 研究模式开关状态（仅涉研究模式的请求）
        {"type": "budget", "tier": ..., "max_tool_calls": ..., ...}  # 本次生效的工具预算
        {"type": "evidence_pool", "groups": ..., "chars_before": ..., "ratio": ...}  # 证据池统计（仅压缩时发）
        {"type": "evidence_export", "query": ..., "items": [...], "stats": {...}, "citations": [...]}  # 仅证据模式
        {"type": "rewrite", "rewritten_query": ..., "search_keywords": [...]}
        {"type": "tool_start", "tool": ..., "input": ...}
        {"type": "tool_end", "tool": ..., "duration_ms": ..., "hit_count": ..., "summary": ...}
        {"type": "quality_gate", "quality": ..., "sufficient": ..., "next_tool": ...}
        {"type": "agenda_advance", "index": ..., "total": ..., "query": ...}  # 链式议程推进（引擎收权）
        {"type": "intent_gate", "decision": ..., "confidence": ..., "split": {...}}  # 意图门控
        {"type": "intent_confirm", "stage": "request", ...}  # 混合意图确认：问用户（流在此结束，无 done）
        {"type": "intent_confirm", "stage": "resolved", ...}  # 混合意图确认：用户已答（resume 段发出）
        {"type": "delta", "content": ...}
        {"type": "citations", "items": [...]}
        {"type": "done", "message_id": ...}
    """
    paused = False




    update_trace_attributes(
        user_id=context.uid, session_id=context.session_id or "",
    )
    trace_id = current_trace_id()
    _PENDING_SKILL_MOUNT_EVENTS.set([])
    async for event in _run_agent_workflow(
        message,
        context,
        chat_history,
        allow_confirm=allow_confirm,
        resume_token=resume_token,
        resume_answer=resume_answer,
        force_retrieve_all=force_retrieve_all,
    ):
        if event.get("type") == "intent_confirm":
            paused = str(event.get("stage") or "") == "request"
        trace_workflow_event(
            event, user_id=context.uid, session_id=context.session_id or "",
        )
        yield event
        for extra in _drain_skill_mount_events():
            trace_workflow_event(
                extra, user_id=context.uid, session_id=context.session_id or "",
            )
            yield extra
    if paused:
        return
    yield {"type": "done", "message_id": "", "trace_id": trace_id}













_ENTRY_OUT_KEYS = (
    "resolved_question",
    "gate_result",
    "gate_active",
    "classification",
    "plan",
    "workflow",
    "workflow_mode",
    "budget",
    "rewrite",
    "retrieval_query",
    "synthesis_question",
    "synthesis_resolved",
    "meta_context_text",
    "meta_evidence",
    "meta_citations",
    "meta_evidence_ids",
    "finished",
    "interrupted",
    "confirm_round",
    "confirm_action",
)


async def _run_entry_legacy(
    message: str,
    context: AgentContext,
    chat_history: list[dict] | None,
    memories: list[str],
    out: dict[str, Any],
) -> AsyncGenerator[dict[str, Any], None]:
    """A 指代补全 → B 意图门控 → C 非检索分支/收尾 → D 检索路由 → 预算 → E 检索改写。

    `off` 档走本函数，行为必须与改造前逐字一致（含事件次序与"条件不发"语义）。
    """



    injection_verdict = detect_injection(message)
    if injection_verdict.blocked:
        logger.warning(
            "injection blocked before entry (pre-resolve) | category=%s | rule=%s | matched=%r",
            injection_verdict.category, injection_verdict.rule_id, injection_verdict.matched,
        )
        async for event in _stream_rejection(
            message=message, context=context, chat_history=chat_history,
            memories=memories, resolved_question=message,
        ):
            yield event
        out.update(
            {
                "resolved_question": message,
                "gate_result": None,
                "gate_active": False,
                "finished": True,
                "interrupted": False,
                "confirm_round": 0,
                "confirm_action": "",
            }
        )
        return

    resolved_question = await _resolve_context_question(message, chat_history, context.session_summary)
    if _resolution_meaningfully_changed(message, resolved_question):
        yield {"type": "context_resolve", "resolved_question": resolved_question, "original": message}
    elif resolved_question != message:
        logger.debug("context resolve cosmetic-only rewrite suppressed: %r -> %r", message, resolved_question)


    gate_mode = _intent_gate_mode()
    gate_result = None
    if gate_mode != "off":
        from app.agent.intent_gate import (
            run_intent_gate,
        )




        yield {"type": "tool_start", "tool": "intent_gate", "input": {}}
        gate_result = await run_intent_gate(message, resolved_question, chat_history, context)
        yield {"type": "intent_gate", **gate_result.to_event()}
        if gate_result.blocked:

            logger.warning("injection blocked at intent gate | %s", gate_result.block_reason)
            async for event in _stream_rejection(
                message=message, context=context, chat_history=chat_history,
                memories=memories, resolved_question=resolved_question,
            ):
                yield event
            out.update(
                {
                    "resolved_question": resolved_question,
                    "gate_result": gate_result,
                    "gate_active": False,
                    "finished": True,
                    "interrupted": False,
                    "confirm_round": 0,
                    "confirm_action": "",
                }
            )
            return
    gate_active = (
        gate_mode == "active" and _workflow_mode() == "active" and gate_result is not None
    )
    meta_branch: dict[str, Any] = {}
    meta_context_text = ""
    meta_evidence: list[str] = []
    meta_citations: list[dict] = []
    meta_evidence_ids: set[str] = set()
    synthesis_question = message
    synthesis_resolved = None
    if gate_active and gate_result.decision == "no":
        async for event in _stream_meta_branch(
            gate_result,
            message,
            context,
            chat_history,
            meta_branch,
            resolved_question=resolved_question,
            memories=memories,
        ):
            yield event





        misroute_verdict = await run_gate_misroute_check(
            message, str(meta_branch.get("answer_text") or "")
        )
        misroute_escalate = bool(misroute_verdict.misrouted)
        if misroute_escalate:
            logger.info(
                "gate misroute escalate (%s): %.160s", misroute_verdict.source, misroute_verdict.reason
            )
        if not misroute_escalate:
            async for event in _finish_meta_only(
                message=message, context=context, chat_history=chat_history,
                memories=memories, resolved_question=resolved_question, branch=meta_branch,
            ):
                yield event
            out.update(
                {
                    "resolved_question": resolved_question,
                    "gate_result": gate_result,
                    "gate_active": True,
                    "finished": True,
                    "interrupted": False,
                    "confirm_round": 0,
                    "confirm_action": "",
                }
            )
            return


        meta_evidence = list(meta_branch.get("evidence") or [])
        meta_citations = list(meta_branch.get("citations") or [])
        meta_evidence_ids = set(meta_branch.get("evidence_ids") or ())
        meta_context_text = _strip_meta_leak_sentences(
            str(meta_branch.get("answer_text") or "").strip()
        )
        if meta_branch.get("finish_path") == "fast" and meta_context_text and not meta_evidence:
            meta_context_text = _sanitize_meta_answer(meta_context_text, meta_evidence_ids)
        yield {
            "type": "workflow_escalation",
            "from": "meta",
            "to": "retrieval",
            "reason": "路由错分升级：非检索回答疑似需要文献证据支撑，转回检索流程",
        }
    if gate_active and gate_result.decision == "mixed":
        async for event in _stream_meta_branch(
            gate_result,
            message,
            context,
            chat_history,
            meta_branch,
            resolved_question=resolved_question,
            memories=memories,
        ):
            yield event
        meta_evidence = list(meta_branch.get("evidence") or [])
        meta_citations = list(meta_branch.get("citations") or [])
        meta_evidence_ids = set(meta_branch.get("evidence_ids") or [])
        meta_context_text = str(meta_branch.get("answer_text") or "").strip()
        meta_context_text = _strip_meta_leak_sentences(meta_context_text)
        if meta_branch.get("finish_path") == "fast" and meta_context_text and not meta_evidence:



            meta_context_text = _sanitize_meta_answer(meta_context_text, meta_evidence_ids)
        synthesis_question = "；".join(gate_result.retrieval_subqueries) or message
        synthesis_resolved = synthesis_question
    yield {"type": "tool_start", "tool": "planner", "input": {"query": message}}
    mode = _workflow_mode()
    classification: Classification | None = None
    routing_question = resolved_question
    if gate_active and gate_result.decision == "mixed":
        routing_question = "；".join(gate_result.retrieval_subqueries) or resolved_question
    if mode != "legacy":




        classification = await classify_question(
            routing_question, chat_history, context_question=resolved_question
        )
        if classification.blocked:
            logger.warning("injection blocked at classifier | %s", classification.block_reason)
            async for event in _stream_rejection(
                message=message, context=context, chat_history=chat_history,
                memories=memories, resolved_question=resolved_question,
            ):
                yield event
            out.update(
                {
                    "resolved_question": resolved_question,
                    "gate_result": gate_result,
                    "gate_active": False,
                    "finished": True,
                    "interrupted": False,
                    "confirm_round": 0,
                    "confirm_action": "",
                }
            )
            return
    if mode == "active" and classification is not None:
        if gate_active and classification.qtype == "meta":
            classification = classification.model_copy(update={"qtype": "simple"})
        plan = _plan_from_classification(classification, routing_question)
    else:
        plan = await _plan_tool_intent(message, chat_history)
        if classification is not None:
            log_shadow_comparison(message, classification, plan)




    context.use_graph = (
        classification.needs_graph
        if mode == "active" and classification is not None
        else DEFAULT_USE_GRAPH
    )
    workflow = str(plan.get("workflow") or "chain")
    yield {
        "type": "plan",
        **plan,




        "classification": classification.to_event() if classification is not None else None,
    }
    if classification is not None:
        yield {
            "type": "classification",
            **classification.to_event(),
            "mode": mode,
            "shadow": mode == "shadow",
        }



    budget: ToolBudget = resolve_tool_budget(
        research=bool(context.research_mode),
        qtype=classification.qtype if classification is not None else workflow,
    )
    if context.research_mode or context.research_denied:
        yield {
            "type": "research_mode",
            "enabled": bool(context.research_mode),
            "denied": context.research_denied,
            "tier": budget.tier,
        }
        yield {"type": "budget", **budget.as_dict()}

    rewrite: dict[str, Any] | None = None
    retrieval_query = plan["query"]

    if plan["route"] not in ("direct", "list_kbs") and workflow not in PHASE_D_WORKFLOWS:
        recall_reason = _recall_rewrite_reason(retrieval_query, chat_history)
        if recall_reason:
            logger.debug(
                "recall rewrite triggered (%s): %r", recall_reason, retrieval_query
            )
            rewrite = await _rewrite_query(
                retrieval_query, chat_history, resolved_question=resolved_question
            )
        if rewrite:
            yield {
                "type": "tool_start",
                "tool": "query_rewrite",
                "input": {"query": retrieval_query},
            }
            retrieval_query = rewrite["rewritten_query"]
            yield {
                "type": "rewrite",
                "rewritten_query": rewrite["rewritten_query"],
                "search_keywords": rewrite.get("search_keywords", []),
            }
    out.update(
        {
            "resolved_question": resolved_question,
            "gate_result": gate_result,
            "gate_active": gate_active,
            "classification": classification,
            "plan": plan,
            "workflow": workflow,
            "workflow_mode": mode,
            "budget": budget,
            "rewrite": rewrite,
            "retrieval_query": retrieval_query,
            "synthesis_question": synthesis_question,
            "synthesis_resolved": synthesis_resolved,
            "meta_context_text": meta_context_text,
            "meta_evidence": meta_evidence,
            "meta_citations": meta_citations,
            "meta_evidence_ids": meta_evidence_ids,
            "finished": False,
            "interrupted": False,
            "confirm_round": 0,
            "confirm_action": "",
        }
    )


def _out_from_state(state: dict[str, Any], message: str) -> dict[str, Any]:
    """把入口图的终态映射成与手写实现同名的结果容器（键见 `_ENTRY_OUT_KEYS`）。"""
    plan = state.get("plan") or {}
    return {
        "resolved_question": str(state.get("resolved_question") or message),
        "gate_result": state.get("gate_result"),
        "gate_active": bool(state.get("gate_active")),
        "classification": state.get("classification"),
        "plan": plan,
        "workflow": str(state.get("workflow") or plan.get("workflow") or "chain"),
        "workflow_mode": str(state.get("workflow_mode") or _workflow_mode()),
        "budget": state.get("budget"),
        "rewrite": state.get("rewrite"),
        "retrieval_query": str(state.get("retrieval_query") or plan.get("query") or ""),
        "synthesis_question": str(state.get("synthesis_question") or message),
        "synthesis_resolved": state.get("synthesis_resolved"),
        "meta_context_text": str(state.get("meta_context_text") or ""),
        "meta_evidence": list(state.get("meta_evidence") or []),
        "meta_citations": list(state.get("meta_citations") or []),
        "meta_evidence_ids": set(state.get("meta_evidence_ids") or ()),
        "finished": bool(state.get("finished")),
        "interrupted": False,
        "confirm_round": int(state.get("confirm_round") or 0),
        "confirm_action": str(state.get("confirm_action") or ""),
    }


def _intake_thread_id(session_id: str) -> str:
    """`<session_id>:<turn_token>`。

    必须**逐轮唯一**——实测 F3：同一 `thread_id` 重复投喂输入会复用旧 state
    （上一轮的 groups/decision 残留），跨轮污染会直接改变分组结果。
    因此第二段用随机 token 而非可复用的序号：会话历史会被截断到最近若干条，
    用历史长度当序号在与"尚未过期但已跨窗"的旧线程之间仍可能碰撞。
    """
    import uuid

    return f"{session_id}:{uuid.uuid4().hex[:12]}"


def _entry_graph_handle(context: AgentContext, *, allow_confirm: bool) -> tuple[Any, dict[str, Any] | None, str]:
    """按"本次是否需要挂起能力"决定是否接检查点。

    只有确认功能可能生效时才挂检查点：不挂起就不需要持久化，
    省掉"每节点写一次检查点"的开销与一次建图带 saver 的成本。
    """
    from app.agent.graphs import (
        checkpoint as checkpoint_mod,
    )
    from app.agent.graphs.intake import (
        build_intake_graph,
    )

    want_confirm = allow_confirm and _intent_confirm_mode() == "active"
    saver = checkpoint_mod.get_saver() if want_confirm else None
    graph = build_intake_graph(checkpointer=saver) if saver is not None else build_intake_graph()
    thread_id = _intake_thread_id(context.session_id or "") if saver is not None else ""
    config = {"configurable": {"thread_id": thread_id}} if thread_id else None
    return graph, config, thread_id


async def _run_entry_graph(
    message: str,
    context: AgentContext,
    chat_history: list[dict] | None,
    memories: list[str],
    out: dict[str, Any],
    *,
    allow_confirm: bool = False,
    force_retrieve_all: bool = False,
) -> AsyncGenerator[dict[str, Any], None]:
    """消费 `graphs/intake.py`：事件透传，终态回填 `out`。"""
    from app.agent.graphs.intake import (
        initial_intake_state,
        run_intake_graph,
    )



    graph, config, thread_id = _entry_graph_handle(context, allow_confirm=allow_confirm)


    confirm_enabled = bool(thread_id and context.intent_confirm_supported)
    state = initial_intake_state(
        message,
        context,
        chat_history,
        memories,
        confirm_enabled=confirm_enabled,
        confirm_token=thread_id,
        confirm_session_id=str(context.session_id or ""),
        force_retrieve_all=force_retrieve_all,
    )
    final: dict[str, Any] | None = None
    interrupted = False
    async for item in run_intake_graph(state, graph=graph, config=config):
        if isinstance(item, tuple):
            if item[0] == "__final_state__":
                final = item[1]
            elif item[0] == "__interrupt__":
                interrupted = True
            continue
        yield item
    out.update(_out_from_state(final or state, message))
    out["interrupted"] = interrupted


async def _run_entry_resume(
    *,
    confirm_token: str,
    answer: str,
    message: str,
    context: AgentContext,
    chat_history: list[dict] | None,
    memories: list[str],
    out: dict[str, Any],
) -> AsyncGenerator[dict[str, Any], None]:
    """`Command(resume=answer)` 续跑挂起的入口图。

    调用方（`inspect_intake_thread`）必须先确认线程确实处于挂起态——
    **在未知 thread_id 上 resume 不抛异常，而是从头执行图并再次挂起**，
    用户会看到第二张确认卡片且请求正常结束、日志无错。这是最隐蔽的陷阱，
    因此前置校验不是"优化"，而是唯一的防线。
    """
    from langgraph.types import Command

    from app.agent.graphs.checkpoint import get_saver
    from app.agent.graphs.intake import build_intake_graph, run_intake_graph

    saver = get_saver()
    graph = build_intake_graph(checkpointer=saver)
    config = {"configurable": {"thread_id": confirm_token}}
    interrupted = False
    final: dict[str, Any] | None = None
    async for item in run_intake_graph(Command(resume=answer), graph=graph, config=config):
        if isinstance(item, tuple):
            if item[0] == "__final_state__":
                final = item[1]
            elif item[0] == "__interrupt__":
                interrupted = True
            continue
        yield item
    out.update(_out_from_state(final or {}, message))
    out["interrupted"] = interrupted


async def inspect_intake_thread_detail(confirm_token: str) -> tuple[str, float | None]:
    """返回 `(状态, 挂起时刻 Unix 秒)`；状态 ∈ `suspended` / `completed` / `lost` / `unavailable`。

    这是 F4 的**强制前置校验**：只有 `suspended` 才允许发 resume 请求。

    挂起时刻取自挂起检查点的 `checkpoint_id`——langgraph 用 UUIDv6 生成该 ID，
    前 13 个字符即时间前缀（分辨率 ≈0.41ms），因此**不需要额外字段、不需要新表**
    就能精确拿到"确认卡片何时发出"，用于计算用户回应耗时（超时率指标的分子）。

    > 不要改用 `QaSession.updated_at`：该列只在会话行本身被 UPDATE 时刷新，
    > 追加消息走的是 `qa_messages` 插入，**不会触碰它**——取到的会是会话创建时间。
    """
    from app.agent.graphs import checkpoint as checkpoint_mod

    saver = checkpoint_mod.get_saver()
    if saver is None:
        return "unavailable", None
    from app.agent.graphs.intake import build_intake_graph

    graph = build_intake_graph(checkpointer=saver)
    snapshot = await graph.aget_state({"configurable": {"thread_id": str(confirm_token or "")}})
    checkpoint_id = ""
    try:
        configurable = (snapshot.config or {}).get("configurable") or {}
        checkpoint_id = str(configurable.get("checkpoint_id") or "")
    except Exception:
        logger.debug("intake snapshot config unreadable", exc_info=True)
    suspended_at = checkpoint_mod.checkpoint_uuid6_time(checkpoint_id) if checkpoint_id else None
    if snapshot.next:
        return "suspended", suspended_at
    if snapshot.values:
        return "completed", suspended_at
    return "lost", suspended_at


async def inspect_intake_thread(confirm_token: str) -> str:
    """`inspect_intake_thread_detail` 的状态投影（调用方不需要耗时时的简写）。"""
    state, _ = await inspect_intake_thread_detail(confirm_token)
    return state


async def _shadow_intake_compare(
    message: str,
    context: AgentContext,
    chat_history: list[dict] | None,
    memories: list[str],
    baseline_events: list[dict[str, Any]],
) -> None:
    """跑一遍入口图并比对事件类型序列；差异只落日志。

    影子档的价值就是"上线前发现漂移"——事件类型序列（含条件事件的有无）是本次
    改造最大的契约风险面，逐条比对能把"答案变薄"这类静默失效提前暴露。
    任何失败都只记日志：影子绝不允许影响主链路。
    """
    try:
        from app.agent.graphs.intake import (
            initial_intake_state,
            run_intake_graph,
        )

        state = initial_intake_state(message, context, chat_history, memories)
        graph_events: list[dict[str, Any]] = []
        async for item in run_intake_graph(state):
            if isinstance(item, tuple) and item and item[0] == "__final_state__":
                continue
            if isinstance(item, dict):
                graph_events.append(item)
        legacy_types = [str(event.get("type")) for event in baseline_events]
        graph_types = [str(event.get("type")) for event in graph_events]
        if legacy_types != graph_types:
            logger.warning(
                "intake graph shadow mismatch: legacy=%s graph=%s",
                legacy_types,
                graph_types,
            )
    except Exception:
        logger.debug("intake graph shadow comparison failed", exc_info=True)


async def _run_agent_workflow(
    message: str,
    context: AgentContext,
    chat_history: list[dict] | None,
    *,
    allow_confirm: bool = False,
    resume_token: str = "",
    resume_answer: str = "",
    force_retrieve_all: bool = False,
    replay_interval_ms: int | None = None,
) -> AsyncGenerator[dict[str, Any], None]:
    """参考项目的 planner → tool_router → executor → quality_gate → synthesizer 流程。"""



    requirements_task = start_requirements_task(chat_history)
    memories: list[str] = []
    if context.uid:
        from app.services.memory_gateway import (
            MemoryGateway,
        )




        gateway = MemoryGateway()
        memories = await gateway.retrieve(context.uid, message)



    out: dict[str, Any] = {}
    output_skills_ctx = await _prepare_output_skills_ctx(context, message)
    if resume_token:
        async for event in _run_entry_resume(
            confirm_token=resume_token,
            answer=resume_answer,
            message=message,
            context=context,
            chat_history=chat_history,
            memories=memories,
            out=out,
        ):
            yield event
    else:
        intake_mode = _intake_graph_mode()
        if intake_mode == "active":
            async for event in _run_entry_graph(
                message, context, chat_history, memories, out,
                allow_confirm=allow_confirm, force_retrieve_all=force_retrieve_all,
            ):
                yield event
        elif intake_mode == "shadow":
            shadow_events: list[dict[str, Any]] = []
            async for event in _run_entry_legacy(message, context, chat_history, memories, out):
                shadow_events.append(event)
                yield event
            await _shadow_intake_compare(message, context, chat_history, memories, shadow_events)
        else:
            async for event in _run_entry_legacy(message, context, chat_history, memories, out):
                yield event
    if _intent_confirm_mode() == "shadow":
        _shadow_intent_confirm_stats(message, out.get("gate_result"), bool(out.get("gate_active")))
    if out.get("interrupted"):
        return
    if out.get("finished"):
        return

    resolved_question = str(out.get("resolved_question") or message)
    gate_result = out.get("gate_result")
    gate_active = bool(out.get("gate_active"))
    classification: Classification | None = out.get("classification")
    plan: dict[str, Any] = out.get("plan") or {}
    workflow = str(out.get("workflow") or "chain")
    mode = str(out.get("workflow_mode") or _workflow_mode())
    budget: ToolBudget = out.get("budget")
    retrieval_query = str(out.get("retrieval_query") or plan.get("query") or "")
    synthesis_question = str(out.get("synthesis_question") or message)
    synthesis_resolved = out.get("synthesis_resolved")
    meta_context_text = str(out.get("meta_context_text") or "")
    meta_evidence = list(out.get("meta_evidence") or [])
    meta_citations = list(out.get("meta_citations") or [])





    chain_first_hop_use_graph: bool | None = None
    if workflow == "chain" and classification is not None and classification.sub_queries:
        chain_first_hop_use_graph = sub_query_use_graph(
            classification.sub_queries[0], classification
        )
    meta_evidence_ids = set(out.get("meta_evidence_ids") or ())

    user_question = message

    requirements_block = await resolve_requirements_block(requirements_task)

    tools = {
        tool.name: tool
        for tool in get_agent_tools(
            context,
            user_question=user_question,
        )
    }


    evidence: list[str] = []
    citations: list[dict] = []
    steps: list[dict] = []


    evidence_ids: set[str] = set()
    used_tool_calls = 0
    if meta_evidence:
        evidence = [*meta_evidence, *evidence]
        citations = [*meta_citations, *citations]
        evidence_ids = {*meta_evidence_ids, *evidence_ids}

    if workflow in PHASE_D_WORKFLOWS and mode == "active":
        from app.agent.workflows import (
            WorkflowState,
            run_aggregate_workflow,
            run_composite_workflow,
            run_parallel_workflow,
        )

        aggregate_mode = _aggregate_graph_mode()
        composite_mode = _composite_graph_mode()
        parallel_mode = _parallel_graph_mode()





        if workflow != "composite" and classification is not None:
            misroute_verdict = await run_workflow_misroute_check(
                question=message, workflow=workflow, classification=classification,
            )
            if misroute_verdict.misrouted:
                logger.info(
                    "workflow misroute escalate (%s): %.160s",
                    misroute_verdict.source, misroute_verdict.reason,
                )
                yield {
                    "type": "workflow_escalation",
                    "from": workflow,
                    "to": "composite",
                    "reason": (
                        f"路由错分（执行前判定-{misroute_verdict.source}）："
                        f"{misroute_verdict.reason}，转综合型重新分组取证"
                    ),
                }
                workflow = "composite"
        if workflow == "aggregate" and aggregate_mode == "active":
            from app.agent.graphs.aggregate import (
                run_aggregate_graph,
            )

            runner = run_aggregate_graph
        elif workflow == "composite" and composite_mode == "active":
            from app.agent.graphs.composite import (
                run_composite_graph,
            )

            runner = run_composite_graph
        elif workflow == "parallel" and parallel_mode == "active":
            from app.agent.graphs.parallel import (
                run_parallel_graph,
            )

            runner = run_parallel_graph
        else:
            runner = {
                "parallel": run_parallel_workflow,
                "aggregate": run_aggregate_workflow,
                "composite": run_composite_workflow,
            }[workflow]
        state = WorkflowState(
            question=message,
            context=context,
            chat_history=chat_history,
            tools=tools,
            classification=classification,
            retrieval_query=retrieval_query,
            resolved_question=resolved_question,
            budget=budget,
        )
        yield {"type": "tool_start", "tool": "workflow", "input": {"workflow": workflow}}
        async for event in runner(state):
            yield event
        evidence = state.evidence
        citations = state.citations
        steps = state.steps
        evidence_ids = state.evidence_ids
        used_tool_calls = state.used_tool_calls
        if meta_evidence:
            evidence = [*meta_evidence, *evidence]
            citations = [*meta_citations, *citations]
            evidence_ids = {*meta_evidence_ids, *evidence_ids}
        if workflow == "aggregate" and aggregate_mode == "shadow":
            async for event in _shadow_aggregate_plan_events(state):
                yield event
        if workflow == "composite" and composite_mode == "shadow":
            async for event in _shadow_composite_plan_events(state):
                yield event
        if workflow == "parallel" and parallel_mode == "shadow":
            async for event in _shadow_parallel_plan_events(state):
                yield event
        if state.escalate_to_chain:
            yield {
                "type": "workflow_escalation",
                "from": workflow,
                "to": "chain",
                "reason": state.escalation_reason or "复杂工作流未取得可用证据，退回链式型",
            }
            workflow = "chain"
        else:
            canary = new_canary()




            attempted_recheck_ids: set[int] = set()
            async for event in _run_zero_hit_recheck(
                classification=classification, steps=steps,
                evidence=evidence, citations=citations, evidence_ids=evidence_ids,
                tools=tools, question=message, attempted=attempted_recheck_ids,
                fallback_use_graph=bool(getattr(context, "use_graph", False)),
            ):
                yield event

            evidence_for_prompt, pool_stats = _render_evidence_for_synthesis(
                evidence, research=budget.research, history_chars=_synthesis_history_chars(chat_history)
            )
            if pool_stats["compressed"]:
                yield {"type": "evidence_pool", **pool_stats}
            coverage_contract = _coverage_plan_text(classification, steps)


            answer_skeleton = determine_skeleton(
                workflow, len(list(getattr(classification, "sub_queries", None) or []))
            )



            zero_hits: tuple = ()
            zero_hits = tuple(
                target
                for target in zero_hit_sub_queries(classification, steps)
                if target.sub_id not in attempted_recheck_ids
            )
            recheck_hook = None
            if zero_hits:
                recheck_hook = _make_recheck_hook(tools, message, classification)
            messages = _final_messages(
                synthesis_question, evidence_for_prompt, context.agent_code, chat_history,
                session_summary=context.session_summary, memories=memories,
                resolved_question=(synthesis_resolved or resolved_question), canary=canary,
                capability_card=STATIC_CAPABILITY_CARD,
                meta_context=meta_context_text,
                coverage_plan=coverage_contract,
                citations=citations,
                requirements_block=requirements_block,
                skills_ctx=output_skills_ctx,
                qtype=workflow,
            )
            reflection_input = _reflection_input_for(
                question=synthesis_question, resolved_question=(synthesis_resolved or resolved_question),
                evidence_text="\n\n".join(evidence_for_prompt),
                coverage_plan=coverage_contract, citations=citations,
                budget=budget, canary=canary, known_ids=evidence_ids,
                zero_hit_sub_queries=zero_hits,
                recheck_hook=recheck_hook,
                skeleton=answer_skeleton,
            )
            async for event in _stream_synthesis(
                messages=messages, question=synthesis_question, citations=citations, evidence=evidence,
                canary=canary, known_ids=evidence_ids, evidence_only=context.evidence_only,
                reflection_input=reflection_input,
                replay_interval_ms=replay_interval_ms,
                skill_canary=output_skills_ctx.skill_canary if output_skills_ctx else None,
                skills_ctx=output_skills_ctx,
                skeleton=answer_skeleton,
            ):
                yield event
            return

    if plan["route"] == "list_kbs" and "list_kbs" in tools:
        yield {"type": "tool_start", "tool": "list_kbs", "input": {}}
        started = time.monotonic()
        try:
            output = str(await tools["list_kbs"].ainvoke({}))
        except Exception as exc:
            logger.exception("Agent tool list_kbs failed")
            output = json.dumps({"error": str(exc)}, ensure_ascii=False)
        duration_ms = int((time.monotonic() - started) * 1000)
        payload = _extract_json_object(output) or {}
        hit_count = _hit_count_from_payload(payload)
        yield {
            "type": "tool_end",
            "tool": "list_kbs",
            "input": {},
            "duration_ms": duration_ms,
            "hit_count": hit_count,
            "summary": output[:300],
            "result": _tool_result_summary("list_kbs", payload),
        }
        kbs = payload.get("kbs")
        if isinstance(kbs, list) and kbs:


            capability_card = _build_capability_card(payload)
            kb_evidence = [f"[list_kbs]\n{_format_kb_list(payload)}"]
        else:
            capability_card = STATIC_CAPABILITY_CARD
            kb_evidence = []
        canary = new_canary()
        messages = _final_messages(
            synthesis_question, kb_evidence, context.agent_code, chat_history,
            session_summary=context.session_summary, memories=memories,
            resolved_question=(synthesis_resolved or resolved_question), canary=canary, capability_card=capability_card,
            meta_context=meta_context_text,
            citations=citations,
            requirements_block=requirements_block,
            skills_ctx=output_skills_ctx,
            qtype=workflow,
        )
        async for event in _stream_synthesis(
            messages=messages, question=synthesis_question, citations=citations, evidence=kb_evidence,
            canary=canary, known_ids=frozenset(), evidence_only=context.evidence_only,
            replay_interval_ms=replay_interval_ms,
            skill_canary=output_skills_ctx.skill_canary if output_skills_ctx else None,
            skills_ctx=output_skills_ctx,
        ):
            yield event
        return

    if plan["route"] == "direct":


        canary = new_canary()
        messages = _final_messages(synthesis_question, [], context.agent_code, chat_history, session_summary=context.session_summary, memories=memories, resolved_question=(synthesis_resolved or resolved_question), canary=canary, meta_context=meta_context_text, citations=citations, requirements_block=requirements_block, skills_ctx=output_skills_ctx, qtype=workflow)
        async for event in _stream_synthesis(
            messages=messages, question=synthesis_question, citations=citations, evidence=evidence,
            canary=canary, known_ids=frozenset(), evidence_only=context.evidence_only,
            replay_interval_ms=replay_interval_ms,
            skill_canary=output_skills_ctx.skill_canary if output_skills_ctx else None,
            skills_ctx=output_skills_ctx,
        ):
            yield event
        return

    tool_name = plan["route"] if plan["route"] in tools else "search_documents"
    tool_input = _sanitize_tool_input(tool_name, {"query": retrieval_query}, retrieval_query)
    tried_signatures: set[str] = set()

    if workflow == "simple":
        signature = _tool_signature(tool_name, tool_input)
        tried_signatures.add(signature)
        simple_use_graph = bool(getattr(context, "use_graph", False)) if tool_name == "search_documents" else None
        simple_start_event: dict[str, Any] = {"type": "tool_start", "tool": tool_name, "input": tool_input}
        if simple_use_graph is not None:
            simple_start_event["use_graph"] = simple_use_graph
        yield simple_start_event
        outcome = await _invoke_agent_tool(tool_name, tools, tool_input)
        output, payload, duration_ms = outcome["output"], outcome["payload"], outcome["duration_ms"]
        _collect_payload_ids(payload, evidence_ids)
        hit_count = _hit_count_from_payload(payload)
        if isinstance(payload.get("citations"), list):
            citations.extend(payload["citations"])
        simple_step: dict[str, Any] = {
            "tool": tool_name,
            "input": tool_input,
            "duration_ms": duration_ms,
            "hit_count": hit_count,
            "summary": output[:2000],
        }
        if simple_use_graph is not None:
            simple_step["use_graph"] = simple_use_graph
        steps.append(simple_step)
        evidence.append(f"[{tool_name} {json.dumps(tool_input, ensure_ascii=False, default=str)}]\n{output}")
        simple_end_event: dict[str, Any] = {
            "type": "tool_end",
            "tool": tool_name,
            "input": tool_input,
            "duration_ms": duration_ms,
            "hit_count": hit_count,
            "summary": output[:300],
            "result": _tool_result_summary(tool_name, payload),
        }
        if simple_use_graph is not None:
            simple_end_event["use_graph"] = simple_use_graph
        yield simple_end_event
        used_tool_calls = 1
        yield {
            "type": "tool_start",
            "tool": "light_gate",
            "input": {"query": message, "tool": tool_name},
        }
        light = await _evaluate_light_gate(user_question, output, hit_count)
        yield {
            "type": "light_gate",
            "quality": light["quality"],
            "sufficient": light["sufficient"],
            "reason": light["reason"],
            "source": light["source"],
        }
        if light["sufficient"]:
            canary = new_canary()

            evidence_for_prompt, pool_stats = _render_evidence_for_synthesis(
                evidence, research=budget.research, history_chars=_synthesis_history_chars(chat_history)
            )
            if pool_stats["compressed"]:
                yield {"type": "evidence_pool", **pool_stats}
            messages = _final_messages(
                synthesis_question, evidence_for_prompt, context.agent_code, chat_history,
                session_summary=context.session_summary, memories=memories,
                resolved_question=(synthesis_resolved or resolved_question), canary=canary,
                capability_card=STATIC_CAPABILITY_CARD,
                requirements_block=requirements_block,
                meta_context=meta_context_text,
                citations=citations,
                skills_ctx=output_skills_ctx,
                qtype=workflow,
            )
            reflection_input = _reflection_input_for(
                question=synthesis_question, resolved_question=(synthesis_resolved or resolved_question),
                evidence_text="\n\n".join(evidence_for_prompt),
                coverage_plan="",
                citations=citations, budget=budget,
                canary=canary, known_ids=evidence_ids,
                skeleton=determine_skeleton(workflow),
            )
            async for event in _stream_synthesis(
                messages=messages, question=synthesis_question, citations=citations, evidence=evidence,
                canary=canary, known_ids=evidence_ids, evidence_only=context.evidence_only,
                reflection_input=reflection_input,
                replay_interval_ms=replay_interval_ms,
                skill_canary=output_skills_ctx.skill_canary if output_skills_ctx else None,
                skills_ctx=output_skills_ctx,
                skeleton=determine_skeleton(workflow),
            ):
                yield event
            return

        yield {
            "type": "workflow_escalation",
            "from": "simple",
            "to": "chain",
            "reason": light["reason"] or "轻门控未通过，升级链式型多跳循环",
        }
        if "search_documents" in tools:
            tool_name = "search_documents"
        tool_input = _sanitize_tool_input(tool_name, {"query": retrieval_query}, retrieval_query)
        if _tool_signature(tool_name, tool_input) in tried_signatures:
            tool_input = _sanitize_tool_input(tool_name, {"query": user_question}, user_question)





    pending_agenda: list[str] = [
        str(item).strip()
        for item in ((gate_result.retrieval_subqueries or []) if (gate_active and gate_result is not None) else [])
        if str(item).strip()
    ]
    if pending_agenda:
        first_item = pending_agenda[0]
        if first_item == retrieval_query.strip() or first_item in retrieval_query:
            pending_agenda = pending_agenda[1:]
    current_focus = retrieval_query
    agenda_mode = gate_active and gate_result is not None and bool(gate_result.retrieval_subqueries)
    agenda_total = len(pending_agenda) + 1
    agenda_done = 0


    classification_depth = (
        str(getattr(classification, "depth", "") or DEPTH_BRIEF)
        if classification is not None else DEPTH_BRIEF
    )
    detailed_chain = workflow == "chain" and classification_depth == DEPTH_DETAILED
    gate_evaluations = 0


    for tool_count in range(used_tool_calls + 1, budget.max_tool_calls + 1):
        signature = _tool_signature(tool_name, tool_input)
        tried_signatures.add(signature)



        hop_use_graph = (
            chain_first_hop_use_graph
            if tool_name == "search_documents" and tool_count == used_tool_calls + 1
            else None
        )
        hop_event_use_graph = (
            (bool(hop_use_graph) if hop_use_graph is not None else bool(getattr(context, "use_graph", False)))
            if tool_name == "search_documents" else None
        )
        hop_start_event: dict[str, Any] = {"type": "tool_start", "tool": tool_name, "input": tool_input}
        if hop_event_use_graph is not None:
            hop_start_event["use_graph"] = hop_event_use_graph
        yield hop_start_event
        if hop_use_graph is not None:
            outcome = await _invoke_search_tool(tools, tool_input, use_graph=hop_use_graph)
        else:
            outcome = await _invoke_agent_tool(tool_name, tools, tool_input)
        output, payload, duration_ms = outcome["output"], outcome["payload"], outcome["duration_ms"]

        _collect_payload_ids(payload, evidence_ids)
        hit_count = _hit_count_from_payload(payload)
        result_summary = _tool_result_summary(tool_name, payload)
        if isinstance(payload.get("citations"), list):
            citations.extend(payload["citations"])
        step = {
            "tool": tool_name,
            "input": tool_input,
            "duration_ms": duration_ms,
            "hit_count": hit_count,
            "titles": _titles_from_payload(tool_name, payload),
            "summary": output[:2000],
        }
        if hop_event_use_graph is not None:
            step["use_graph"] = hop_event_use_graph
        steps.append(step)
        evidence.append(f"[{tool_name} {json.dumps(tool_input, ensure_ascii=False, default=str)}]\n{output}")
        end_event: dict[str, Any] = {
            "type": "tool_end",
            "tool": tool_name,
            "input": tool_input,
            "duration_ms": duration_ms,
            "hit_count": hit_count,
            "summary": output[:300],
            "result": result_summary,
        }
        if hop_event_use_graph is not None:
            end_event["use_graph"] = hop_event_use_graph
        yield end_event

        graph_empty = (
            tool_name == "graph_query"
            and ("search_documents" in tools)
            and not any(step.get("tool") == "search_documents" for step in steps)
            and (bool(payload.get("error")) or payload.get("results") == [])
        )
        yield {
            "type": "tool_start",
            "tool": "quality_gate",
            "input": {"query": message, "tool": tool_name},
        }
        if graph_empty:
            decision = {
                "sufficient": False,
                "quality": 0.2,
                "next_tool": "search_documents",
                "next_input": _sanitize_tool_input(
                    "search_documents",
                    {"query": message},
                    message,
                ),
                "reason": "知识图谱无命中或查询失败，按策略回退文献检索",
                "source": "graph-empty-fallback",
            }
        else:
            decision = await _evaluate_tool_result(
                message,
                tools,
                steps,
                output,
                tool_count,
                tried_signatures,
                max_tool_calls=budget.max_tool_calls,
                current_focus=(current_focus if agenda_mode else None),
                remaining_agenda=(list(pending_agenda) if agenda_mode else None),
                depth=classification_depth,
            )
            gate_evaluations += 1
            if (





                detailed_chain
                and gate_evaluations == 1
                and not pending_agenda
                and decision["sufficient"]
                and decision["next_tool"] == "finish"
                and decision["source"] == "llm"
            ):
                decision = await _evaluate_tool_result(
                    message,
                    tools,
                    steps,
                    output,
                    tool_count,
                    tried_signatures,
                    max_tool_calls=budget.max_tool_calls,
                    current_focus=(current_focus if agenda_mode else None),
                    remaining_agenda=(list(pending_agenda) if agenda_mode else None),
                    depth=classification_depth,
                    force_next_hop=True,
                )
        yield {
            "type": "quality_gate",
            "quality": decision["quality"],
            "sufficient": decision["sufficient"],
            "next_tool": decision["next_tool"],
            "reason": decision["reason"],
            "source": decision["source"],
        }
        if decision.get("budget_exhausted"):
            break
        if decision["sufficient"] or decision["next_tool"] == "finish":
            if pending_agenda:
                next_focus = pending_agenda.pop(0)
                agenda_done += 1
                rewritten_focus: str | None = None
                recall_reason = _recall_rewrite_reason(next_focus, chat_history)
                if recall_reason:
                    logger.debug(
                        "agenda recall rewrite triggered (%s): %r", recall_reason, next_focus
                    )
                    agenda_rewrite = await _rewrite_query(
                        next_focus, chat_history, resolved_question=resolved_question
                    )
                    if agenda_rewrite:
                        rewritten_focus = agenda_rewrite["rewritten_query"]
                        yield {
                            "type": "rewrite",
                            "rewritten_query": rewritten_focus,
                            "search_keywords": agenda_rewrite.get("search_keywords", []),
                            "agenda_index": agenda_done + 1,
                        }
                current_focus = rewritten_focus or next_focus
                yield {
                    "type": "agenda_advance",
                    "index": agenda_done + 1,
                    "total": agenda_total,
                    "query": current_focus,
                    "rewritten": rewritten_focus,
                    "completed_reason": decision["reason"],
                }
                tool_name = "search_documents" if "search_documents" in tools else decision["next_tool"]
                tool_input = _sanitize_tool_input(tool_name, {"query": current_focus}, current_focus)
                continue
            break
        tool_name = decision["next_tool"]
        tool_input = decision["next_input"]


    canary = new_canary()


    evidence_for_prompt, pool_stats = _render_evidence_for_synthesis(
        evidence, research=budget.research, history_chars=_synthesis_history_chars(chat_history)
    )
    if pool_stats["compressed"]:
        yield {"type": "evidence_pool", **pool_stats}


    coverage_contract = _coverage_plan_text(classification, steps)
    messages = _final_messages(synthesis_question, evidence_for_prompt, context.agent_code, chat_history, session_summary=context.session_summary, memories=memories, resolved_question=(synthesis_resolved or resolved_question), canary=canary, capability_card=STATIC_CAPABILITY_CARD, meta_context=meta_context_text, coverage_plan=coverage_contract, citations=citations, requirements_block=requirements_block, skills_ctx=output_skills_ctx, qtype=workflow)
    reflection_input = _reflection_input_for(
        question=synthesis_question, resolved_question=(synthesis_resolved or resolved_question),
        evidence_text="\n\n".join(evidence_for_prompt),
        coverage_plan=coverage_contract, citations=citations,
        budget=budget, canary=canary, known_ids=evidence_ids,
        skeleton=SKELETON_CHAIN,
    )

    async for event in _stream_synthesis(
        messages=messages, question=synthesis_question, citations=citations, evidence=evidence,
        canary=canary, known_ids=evidence_ids, evidence_only=context.evidence_only,
        reflection_input=reflection_input,
        replay_interval_ms=replay_interval_ms,
        skill_canary=output_skills_ctx.skill_canary if output_skills_ctx else None,
        skills_ctx=output_skills_ctx,
        skeleton=SKELETON_CHAIN,
    ):
        yield event


def _hit_count_from_payload(payload: dict[str, Any]) -> int | None:
    for key in ("total", "total_matches"):
        if isinstance(payload.get(key), int):
            return payload[key]
    for key in ("results", "windows", "files", "kbs"):
        if isinstance(payload.get(key), list):
            return len(payload[key])
    return None
