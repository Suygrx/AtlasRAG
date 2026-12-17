"""用户端问答 API：JWT 鉴权 + Agentic RAG + 会话持久化 + SSE 事件协议。"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Annotated, Any
from zoneinfo import ZoneInfo

from fastapi import APIRouter, Depends, Header, HTTPException, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from app.agent.chain import inspect_intake_thread_detail, run_agent, stream_agent_events
from app.agent.context import AgentContext, AgentContextError
from app.agent.labels import STAGE_LABELS
from app.agent.llm import (
    reset_chat_model_runtime,
    reset_module_models_runtime,
    set_chat_model_runtime,
    set_module_models_runtime,
)
from app.agent.llm_fallback import (
    init_unavailable_models_runtime,
    reset_unavailable_models_runtime,
)
from app.agent.role_contracts import get_role_contract
from app.core.config import get_settings
from app.core.deps import get_current_user
from app.db.postgres import async_session, get_db
from app.models.user import PlatformMetricEvent
from app.repositories.chat import ChatRepository
from app.repositories.feedback import FeedbackRepository
from app.services.chat_model_service import (
    chat_model_scope,
    resolve_chat_model_override,
    resolve_module_model_overrides,
)
from app.agent.shortterm import chat_thread_store, load_chat_history
from app.services.chat_turn_registry import (
    TURN_FAILED,
    TURN_PAUSED,
    chat_turn_registry,
)
from app.services.feedback_service import FEEDBACK_REASON_CODES, FeedbackError, FeedbackService
from app.services.memory_service import MemoryService
from app.tasks.memory import extract_and_store_memories_task, update_session_summary

router = APIRouter(prefix="/user", tags=["用户端"])
logger = logging.getLogger(__name__)
LOCAL_TIMEZONE = ZoneInfo("Asia/Shanghai")

CurrentUser = Annotated[dict, Depends(get_current_user)]
DbSession = Annotated[AsyncSession, Depends(get_db)]


def _current_uid(user: dict) -> str:
    """从 JWT 声明中解析当前用户标识（与 AgentContext.uid 保持一致）。"""
    return str(user.get("sub") or user.get("user_id") or user.get("username") or "")


class ChatRequest(BaseModel):
    session_id: str | None = None
    conversation_id: str | None = None
    agent_type: str = "visitor"
    message: str = Field(min_length=1, max_length=4000)
    stream: bool = False
    attachments: list = Field(default_factory=list)
    include_citations: bool = True
    chat_history: list[dict] = Field(default_factory=list)

    research_mode: bool = False

    evidence_only: bool = False


class ChatResumeRequest(BaseModel):
    """混合意图确认的第二段请求体（`POST /chat/resume`）。

    `confirm_token` 来自 `intent_confirm` 事件（= 入口图线程键），是恢复挂起态的唯一凭据；
    `session_id` 必填用于**校验凭据归属**，避免凭据被跨会话复用（泄露面收敛）。
    本段**不再新增 user 消息**——首段请求已把用户原句落库，重复落库会把历史弄脏。
    """

    session_id: str = Field(min_length=1)
    confirm_token: str = Field(min_length=1)


    answer: str = "timeout"
    agent_type: str = "visitor"
    include_citations: bool = True
    research_mode: bool = False
    evidence_only: bool = False


@asynccontextmanager
async def _fresh_db() -> AsyncGenerator[AsyncSession, None]:
    """SSE 流式响应期间独立开一个数据库会话，避免请求级 session 提前关闭。"""
    async with async_session() as session:
        yield session


def _sse(payload: dict[str, Any]) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False, default=str)}\n\n"


def _client_supports_intent_confirm(capabilities: str | None) -> bool:
    """解析客户端能力声明：`X-Client-Capabilities: intent_confirm`。

    未声明 → 返回 False → 服务端**不挂起**、也不发 `intent_confirm` 事件，
    旧客户端照常拿到完整答案。这是 HITL 的安全前提：一旦挂起，SSE 就结束了，
    没有能力处理该事件的客户端只会停在"无答案、无提示"的状态。

    容错口径：缺失/空/大写/多值（逗号或空格分隔）都能正确识别；
    解析失败一律视为"未声明"（保守方向 = 保持改造前行为）。
    """
    if not capabilities:
        return False
    tokens = {token.strip().lower() for token in str(capabilities).replace(",", " ").split()}
    return "intent_confirm" in tokens


def _capability_header(*, allow_confirm: bool) -> str:
    """本服务端声明支持的能力（供客户端探测，纯提示性，不影响服务端行为）。"""
    return "intent_confirm" if allow_confirm else ""


def _wait_ms_since(suspended_at: float | None) -> int | None:
    """由挂起时刻算出用户等待毫秒（retrieval_trace 的"耗时"，超时率指标的分子）。

    `suspended_at` 来自挂起检查点的 UUIDv6 时间前缀（见 `chain.inspect_intake_thread_detail`）。
    取不到时返回 None —— trace 允许缺值，不得因观测项缺失而让确认流程失败。
    """
    if suspended_at is None:
        return None
    try:
        return max(0, int((time.time() - float(suspended_at)) * 1000))
    except (TypeError, ValueError):
        return None


def _with_stage_label(event: dict[str, Any]) -> dict[str, Any]:
    """C2：工具事件统一下发中文标签（STAGE_LABELS 单一事实源）。

    前端硬编码标签表的根因消除——每加一个阶段不会再泄一次英文原名；
    未登记的阶段回退原名（仍可见，不丢事件）；生产者已带 label 时不覆盖。
    """
    if event.get("label"):
        return event
    return {**event, "label": STAGE_LABELS.get(str(event.get("tool") or "")) or event.get("tool")}


class _StreamCollector:
    """SSE 事件的消费与留档容器（`/chat/stream` 与 `/chat/resume` 共用）。

    两段请求的事件形状完全一致（第二段只是从检查点续跑），因此消费逻辑必须共用一份——
    复制一遍就等于把 20 多个事件分支的维护成本翻倍，且迟早漂移。

    只做"观察与累积"，**不改事件本身**（唯一的例外是调用方对 done 事件补 session_id）。
    """

    def __init__(self) -> None:
        self.answer_parts: list[str] = []
        self.citations: list[dict] = []
        self.tool_trace: list[dict] = []
        self.rewrite_info: dict | None = None
        self.plan_info: dict | None = None
        self.context_resolution: dict | None = None
        self.quality_trace: list[dict] = []
        self.agenda_advances: list[dict] = []

        self.classification_info: dict | None = None
        self.workflow_escalations: list[dict] = []
        self.light_gates: list[dict] = []

        self.sub_query_traces: list[dict] = []
        self.aggregate_traces: list[dict] = []

        self.research_info: dict | None = None
        self.budget_info: dict | None = None
        self.evidence_pool_info: dict | None = None
        self.evidence_export: dict | None = None

        self.intent_gate_info: dict | None = None

        self.intent_confirm_info: dict | None = None

        self.model_fallback_info: dict | None = None

        self.trace_id: str = ""

        self.paused = False

        self.failed = False

    def handle(self, event: dict[str, Any]) -> None:
        """按事件类型累积留档（未知类型一律忽略——前向兼容新事件）。"""
        event_type = event["type"]
        if event_type == "delta":
            self.answer_parts.append(event["content"])
        elif event_type == "answer_revision":


            self.answer_parts = [event["content"]]


        elif event_type == "rewrite":
            self.rewrite_info = {
                "rewritten_query": event["rewritten_query"],
                "search_keywords": event.get("search_keywords", []),
            }
        elif event_type == "plan":
            self.plan_info = {
                "route": event["route"],
                "query": event["query"],
                "reason": event["reason"],
                "confidence": event["confidence"],
                "source": event["source"],
            }
        elif event_type == "context_resolve":

            self.context_resolution = {
                "resolved_question": event["resolved_question"],
                "original": event.get("original"),
            }
        elif event_type == "quality_gate":
            self.quality_trace.append(event)
        elif event_type == "agenda_advance":
            self.agenda_advances.append(
                {
                    "index": event.get("index"),
                    "total": event.get("total"),
                    "query": event.get("query"),
                    "completed_reason": event.get("completed_reason"),
                }
            )
        elif event_type == "classification":
            self.classification_info = {
                "workflow": event["workflow"],
                "confidence": event["confidence"],
                "reason": event["reason"],
                "source": event["source"],
                "note": event.get("note", ""),
                "sub_queries": event.get("sub_queries", []),
                "synthesis": event.get("synthesis", ""),
                "depth": event.get("depth", ""),
                "mode": event.get("mode"),
                "shadow": event.get("shadow", False),
            }
        elif event_type == "workflow_escalation":
            self.workflow_escalations.append(
                {"from": event.get("from"), "to": event.get("to"), "reason": event.get("reason")}
            )
        elif event_type == "light_gate":
            self.light_gates.append(
                {
                    "quality": event.get("quality"),
                    "sufficient": event.get("sufficient"),
                    "reason": event.get("reason"),
                    "source": event.get("source"),
                }
            )
        elif event_type == "citations":
            self.citations = event["items"]
        elif event_type == "model_fallback":


            self.model_fallback_info = {
                "stage": event.get("stage"),
                "degraded": event.get("degraded"),
                "attempts": event.get("attempts"),
                "errors": event.get("errors", []),
            }
        elif event_type == "sub_queries":
            self.sub_query_traces.append(
                {
                    "workflow": event.get("workflow"),
                    "mode": event.get("mode"),
                    "depth": event.get("depth"),
                    "items": event.get("items", []),
                }
            )
        elif event_type == "aggregate_progress":
            self.aggregate_traces.append(
                {
                    "stage": event.get("stage"),
                    "rounds": event.get("rounds"),
                    "chunks": event.get("chunks"),
                    "records": event.get("records"),
                    "invalid": event.get("invalid"),
                    "failed_batches": event.get("failed_batches"),
                    "failure_rate": event.get("failure_rate"),
                    "op": event.get("op"),
                    "total": event.get("total"),
                    "groups": event.get("groups"),
                    "comparable": event.get("comparable"),

                    "steps": event.get("steps"),
                    "capabilities": event.get("capabilities"),
                    "dep_edges": event.get("dep_edges"),
                    "replan_limit": event.get("replan_limit"),
                    "round": event.get("round"),
                    "appended": event.get("appended"),
                    "appended_steps": event.get("appended_steps"),
                    "steps_detail": event.get("steps_detail"),
                }
            )
        elif event_type == "research_mode":
            self.research_info = {
                "enabled": event.get("enabled", False),
                "denied": event.get("denied", ""),
                "tier": event.get("tier", ""),
            }
        elif event_type == "budget":
            self.budget_info = {key: value for key, value in event.items() if key != "type"}
        elif event_type == "evidence_pool":
            self.evidence_pool_info = {key: value for key, value in event.items() if key != "type"}
        elif event_type == "evidence_export":
            self.evidence_export = {
                "query": event.get("query"),
                "stats": event.get("stats", {}),
                "citations": event.get("citations", []),
                "items": event.get("items", []),
            }
        elif event_type == "intent_gate":
            self.intent_gate_info = {
                "decision": event.get("decision"),
                "confidence": event.get("confidence"),
                "reason": event.get("reason"),
                "source": event.get("source"),


                "split_uncertain": event.get("split_uncertain"),
                "uncertain_clauses": event.get("uncertain_clauses", []),
                "split": event.get("split", {}),
            }
        elif event_type == "intent_confirm":


            stage = str(event.get("stage") or "")
            self.intent_confirm_info = {
                **(self.intent_confirm_info or {}),
                **{key: value for key, value in event.items() if key != "type"},
                "stage": stage,
            }
            self.paused = stage == "request"
        elif event_type in ("tool_start", "tool_end"):
            self.tool_trace.append(_with_stage_label(event))
        elif event_type == "done":


            self.trace_id = str(event.get("trace_id") or "")

    @property
    def answer(self) -> str:
        return "".join(self.answer_parts)

    def quality_flags(self) -> list[dict[str, Any]]:
        """badcase 标记口径 v1 的机器可判部分（docs/badcase-backflow-plan-20261001.md §4）。

        单一累积点的计算出口：全部由已累积的事件状态**纯推导**，不新增事件类型、
        不影响主流程。宁可过采不漏采（回归防线），过采样本由人工标注 dismissed 消化。
        """
        flags: list[dict[str, Any]] = []

        def _flag(rule: str, code: str, detail: dict[str, Any] | None = None) -> None:
            entry: dict[str, Any] = {"rule": rule, "code": code}
            if detail:
                entry["detail"] = detail
            flags.append(entry)


        if self.model_fallback_info:
            _flag("R1", "model_fallback", self.model_fallback_info)
        for escalation in self.workflow_escalations:
            _flag("R1", "workflow_escalation", escalation)
        for gate in self.light_gates:
            if gate.get("sufficient") is False:
                _flag("R1", "light_gate_insufficient", gate)
        for gate in self.quality_trace:
            if gate.get("sufficient") is False:
                _flag("R1", "quality_gate_insufficient", gate)

        if self.intent_confirm_info is not None:
            answer = str(self.intent_confirm_info.get("answer") or "")
            action = str(self.intent_confirm_info.get("action") or "")
            if action == "timeout":
                code = "hitl_timeout"
            elif answer == "no":
                code = "hitl_override"
            elif answer == "yes":
                code = "hitl_confirmed"
            else:
                code = "hitl_triggered"
            _flag("R2", code, {
                "action": action,
                "answer": answer,
                "round": self.intent_confirm_info.get("round"),
            })

        if self.rewrite_info:
            _flag("R3", "query_rewrite", self.rewrite_info)

        if self.evidence_pool_info:
            _flag("R4", "evidence_pool_compressed", self.evidence_pool_info)

        if self.answer and not self.citations:
            _flag("R6", "citations_missing", {
                "answer_chars": len(self.answer),
                "workflow": (self.classification_info or {}).get("workflow"),
            })
        return flags

    def retrieval_trace(self, context: AgentContext) -> dict[str, Any]:
        """构造落库的检索轨迹（键集与改造前一致，仅新增 intent_confirm）。"""
        return {
            "query_rewrite": self.rewrite_info,
            "tool_plan": self.plan_info,
            "context_resolution": self.context_resolution,
            "quality_gates": self.quality_trace,
            "agenda_advances": self.agenda_advances,
            "workflow": self.classification_info,
            "workflow_escalations": self.workflow_escalations,
            "light_gates": self.light_gates,
            "sub_queries": self.sub_query_traces,
            "aggregate_progress": self.aggregate_traces,
            "research_mode": self.research_info,
            "tool_budget": self.budget_info,
            "evidence_pool": self.evidence_pool_info,
            "evidence_export": self.evidence_export,
            "intent_gate": self.intent_gate_info,
            "intent_confirm": self.intent_confirm_info,
            "model_fallback": self.model_fallback_info,
            "quality_flags": self.quality_flags(),
            "langfuse_trace_id": self.trace_id,
            "steps": self.tool_trace,
            "role": context.role,
            "agent_code": context.agent_code,
        }


def _enqueue_session_followups(session_id: str) -> None:
    """触发会话摘要与记忆抽取（后台任务，失败不影响响应；错峰避免抢占单线程 ollama）。"""
    _defer = get_settings().celery_defer_seconds
    try:
        update_session_summary.apply_async(args=[session_id], countdown=_defer)
    except Exception:
        logger.exception("Failed to enqueue session summary for session %s", session_id)
    try:
        extract_and_store_memories_task.apply_async(args=[session_id], countdown=_defer)
    except Exception:
        logger.exception("Failed to enqueue memory extraction for session %s", session_id)


async def _persist_assistant_message(
    session_id: str,
    collector: _StreamCollector,
    context: AgentContext,
) -> None:
    """用独立 session 落库 assistant 消息，并触发后台跟进任务（失败不影响已发送内容）。

    为什么独立开 session：SSE 流式响应期间请求级 session 可能已提前关闭。
    """
    try:
        async with _fresh_db() as db2:
            await ChatRepository(db2).append_message(
                session_id,
                "assistant",
                collector.answer,
                citations=collector.citations,
                retrieval_trace=collector.retrieval_trace(context),
            )
            await db2.commit()
    except Exception:
        logger.exception("Failed to persist assistant message for session %s", session_id)
        return
    await chat_thread_store.append(session_id, assistant_text=collector.answer)
    _enqueue_session_followups(session_id)


async def _run_chat_turn(
    turn: Any,
    *,
    collector: _StreamCollector,
    message: str,
    context: AgentContext,
    history: list[dict],
    session_id: str,
    chat_model_cfg: Any,
    module_model_cfgs: Any,
    allow_confirm: bool = True,
    resume_token: str = "",
    resume_answer: str = "",
    force_retrieve_all: bool = False,
    confirm_wait_ms: int | None = None,
) -> None:
    """回合体：由后台 runner 任务执行，与 HTTP 连接解耦（断连续传的核心）。

    事件序：session 事件（带 turn_id）恒为 seq=1，重连客户端据此得知 turn_id；
    之后逐条追加 agent SSE 事件。HTTP 侧只是缓冲区的一个订阅者——用户刷新/离开
    只会断开订阅，runner 照常跑完并落库，前端随时可重连重播。

    落库口径与改造前逐字一致：failed 不落半截答案、paused（确认点挂起）不落库、
    正常结束由 `_persist_assistant_message` 落库。任何异常都不能逃出本函数：
    跟随者（HTTP 生成器）只有看到终态才会结束，否则连接会永远挂着。
    """
    try:
        await chat_turn_registry.append_event(
            turn,
            _sse({"type": "session", "session_id": session_id, "turn_id": turn.turn_id}),
        )
        async for chunk in _agent_event_stream_sse(
            message=message,
            context=context,
            history=history or [],
            session_id=session_id,
            collector=collector,
            chat_model_cfg=chat_model_cfg,
            module_model_cfgs=module_model_cfgs,
            allow_confirm=allow_confirm,
            resume_token=resume_token,
            resume_answer=resume_answer,
            force_retrieve_all=force_retrieve_all,
        ):
            await chat_turn_registry.append_event(turn, chunk)
        if collector.failed:
            await chat_turn_registry.finish_turn(turn, TURN_FAILED)
            return
        if collector.paused:
            await chat_turn_registry.finish_turn(turn, TURN_PAUSED)
            return
        if collector.intent_confirm_info is not None and confirm_wait_ms is not None:
            collector.intent_confirm_info.setdefault("wait_ms", confirm_wait_ms)
        await _persist_assistant_message(session_id, collector, context)
        await chat_turn_registry.finish_turn(turn, "done")
    except Exception:
        logger.exception("chat turn %s crashed (session %s)", turn.turn_id, session_id)
        await chat_turn_registry.finish_turn(turn, TURN_FAILED)


async def _agent_event_stream_sse(
    *,
    message: str,
    context: AgentContext,
    history: list[dict],
    session_id: str,
    collector: _StreamCollector,
    chat_model_cfg: Any,
    module_model_cfgs: Any,
    allow_confirm: bool = True,
    resume_token: str = "",
    resume_answer: str = "",
    force_retrieve_all: bool = False,
) -> AsyncGenerator[str, None]:
    """驱动 agent 事件流并转成 SSE 行（`/chat/stream` 与 `/chat/resume` 共用的骨架）。

    共用的两件事：① 对话/模块模型覆盖在**生成器内**注入并保证复位（与 agent 执行同属一个上下文）；
    ② 事件转发（`done` 补 session_id）与异常转 `error` 事件。
    事件留档由调用方传入的 `collector` 承接，异常时置 `failed` 让调用方跳过落库。
    """
    override_token = set_chat_model_runtime(chat_model_cfg) if chat_model_cfg is not None else None
    module_override_token = set_module_models_runtime(module_model_cfgs) if module_model_cfgs else None



    unavailable_token = init_unavailable_models_runtime()
    try:
        async for event in stream_agent_events(
            message,
            context,
            history,
            allow_confirm=allow_confirm,
            resume_token=resume_token,
            resume_answer=resume_answer,
            force_retrieve_all=force_retrieve_all,
        ):
            collector.handle(event)
            if event["type"] == "done":
                event = {**event, "session_id": session_id}
            yield _sse(event)
    except Exception as exc:
        collector.failed = True
        yield _sse({"type": "error", "message": str(exc)})
        return
    finally:

        if override_token is not None:
            reset_chat_model_runtime(override_token)
        if module_override_token is not None:
            reset_module_models_runtime(module_override_token)
        reset_unavailable_models_runtime(unavailable_token)


async def _validate_context(user: dict, req: ChatRequest, capabilities: str | None = None) -> AgentContext:
    try:
        context = await AgentContext.build(user, req.agent_type)
    except AgentContextError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc



    if req.research_mode:
        if context.role not in ("researcher", "admin"):
            context.research_denied = f"当前角色 {context.role} 不支持研究模式（仅研究人员/管理员可用）"
        elif get_settings().agent_research_enabled:
            context.research_mode = True
        else:
            context.research_denied = "部署未开启研究模式（AGENT_RESEARCH_ENABLED 未置 true）"
    context.evidence_only = bool(req.evidence_only)


    context.intent_confirm_supported = _client_supports_intent_confirm(capabilities)
    return context


async def _prepare_session(
    db: AsyncSession,
    user: dict,
    req: ChatRequest,
    context: AgentContext,
) -> tuple[str, list[dict]]:
    """校验/创建会话并返回 (session_id, 历史)。"""
    repo = ChatRepository(db)
    session_id = req.session_id or req.conversation_id
    try:
        session = await repo.get_or_create_session(
            session_id,
            context.uid,
            role=context.role,
            agent_code=context.agent_code,
            title=req.message[:50],
        )
    except LookupError:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="会话不存在")
    except PermissionError:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="会话不存在")

    history = await load_chat_history(repo, session.session_id, limit=20)
    context.session_summary = session.session_summary
    await repo.append_message(session.session_id, "user", req.message)
    await chat_thread_store.append(session.session_id, user_text=req.message)
    db.add(
        PlatformMetricEvent(
            event_type="chat",
            user_id=context.uid,
            event_date=datetime.now(LOCAL_TIMEZONE).date(),
            event_metadata={"agent_type": req.agent_type},
        )
    )
    await db.commit()
    return session.session_id, history


@router.get("/chat/role-contract")
async def get_chat_role_contract(
    user: CurrentUser,
    agent_type: str = "visitor",
):
    """返回当前用户可使用的角色对话契约与标准问题。"""
    try:
        context = await AgentContext.build(user, agent_type)
    except AgentContextError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc

    contract = get_role_contract(context.agent_code)
    return {
        **contract.as_dict(),
        "user_role": context.role,
        "permission_levels": sorted(context.permission_levels),
    }


@router.post("/chat/stream")
async def chat_stream(
    req: ChatRequest,
    user: CurrentUser,
    db: DbSession,
    x_client_capabilities: Annotated[str | None, Header(alias="X-Client-Capabilities")] = None,
):
    """用户端 SSE 流式问答（Agentic RAG 多跳取证）。

    客户端可通过 `X-Client-Capabilities: intent_confirm` 声明"能渲染混合意图确认卡片"；
    声明后才可能在该确认点挂起（SSE 提前结束、无 done、无答案），由 `POST /chat/resume` 续跑。
    未声明则绝不挂起，行为与改造前一致。

    回合与连接解耦（断连续传）：agent 推理由后台 runner 任务执行并写入回合缓冲区，
    本响应只是订阅者。用户刷新/离开页面仅断开订阅，推理照常完成并落库；
    前端可经 `GET /chat/stream/{session_id}/turns/{turn_id}` 从断点重播，或经
    `GET /chat/sessions/{session_id}/active-turn` 发现进行中的回合。
    """
    context = await _validate_context(user, req, x_client_capabilities)
    session_id, history = await _prepare_session(db, user, req, context)
    context.session_id = session_id



    chat_model_cfg = await resolve_chat_model_override(db)
    module_model_cfgs = await resolve_module_model_overrides(db)

    turn = await chat_turn_registry.create_turn(session_id=session_id, user_id=context.uid)

    async def _runner() -> None:
        collector = _StreamCollector()
        await _run_chat_turn(
            turn,
            collector=collector,
            message=req.message,
            context=context,
            history=history,
            session_id=session_id,
            chat_model_cfg=chat_model_cfg,
            module_model_cfgs=module_model_cfgs,
            allow_confirm=True,
        )

    turn.task = asyncio.create_task(_runner())

    async def event_generator():


        async for seq, payload in chat_turn_registry.follow(turn, 0):
            yield f"id: {seq}\n{payload}"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


def _resume_owner(confirm_token: str) -> str:
    """从确认凭据中解析归属会话（凭据形态 `<session_id>:<turn_token>`）。

    从**最后一个**冒号切分：会话 ID 由服务端生成（`qa_` 前缀、无冒号），
    但用 `rsplit` 更稳——即使将来会话 ID 里出现冒号也不会解析错归属。
    """
    text = str(confirm_token or "")
    return text.rsplit(":", 1)[0] if ":" in text else ""


@router.post("/chat/resume")
async def chat_resume(
    req: ChatResumeRequest,
    user: CurrentUser,
    db: DbSession,
    x_client_capabilities: Annotated[str | None, Header(alias="X-Client-Capabilities")] = None,
):
    """混合意图确认的第二段请求：把用户回应送回挂起的入口图并继续流式作答。

    三条口径：

    1. **恢复前置校验**：只有线程确实停在确认点（`suspended`）才发 resume（F4 的唯一防线）；
    2. **fail-open**：状态丢失 / 检查点不可用 / 凭据归属不符 → 不 resume，
       改以 `force_retrieve_all` 整条按检索继续作答，**绝不出现"请重新输入"**；
    3. **幂等**：线程已跑完（重复回传/超时与点击竞争）→ 只回一条"已处理"事件，不重跑、不重复落库。

    本段不新增 user 消息（首段已落库），因此落库的对话是 `…, user, assistant`，与普通轮次同形。
    """
    context = await _validate_context(user, req, x_client_capabilities)
    repo = ChatRepository(db)
    try:
        session = await repo.get_session(req.session_id, user_id=context.uid)
    except LookupError:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="会话不存在")
    except PermissionError:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="会话不存在")

    session_id = session.session_id
    context.session_id = session_id
    context.session_summary = session.session_summary
    history = await load_chat_history(repo, session_id, limit=20)


    message = next((str(item["content"]) for item in reversed(history) if item["role"] == "user"), "")

    if _resume_owner(req.confirm_token) != session_id:
        logger.warning(
            "intake resume rejected: token does not belong to session %s", session_id
        )
        thread_state, suspended_at = "lost", None
    else:

        thread_state, suspended_at = await inspect_intake_thread_detail(req.confirm_token)
    wait_ms = _wait_ms_since(suspended_at)

    if thread_state == "completed":
        async def _already_done():
            yield _sse({"type": "session", "session_id": session_id})
            yield _sse(
                {
                    "type": "intent_confirm",
                    "stage": "resolved",
                    "action": "duplicate",
                    "session_id": session_id,
                    "confirm_token": req.confirm_token,
                }
            )
            yield _sse({"type": "done", "session_id": session_id, "message_id": ""})

        return StreamingResponse(_already_done(), media_type="text/event-stream")

    from app.agent.graphs.hitl import normalize_confirm_answer

    answer = normalize_confirm_answer(req.answer)
    if thread_state != "suspended":
        logger.warning(
            "intake thread %s is %s; falling back to whole-question retrieval", req.confirm_token, thread_state
        )
    resume_token = req.confirm_token if thread_state == "suspended" else ""
    force_retrieve_all = thread_state != "suspended"

    chat_model_cfg = await resolve_chat_model_override(db)
    module_model_cfgs = await resolve_module_model_overrides(db)


    turn = await chat_turn_registry.create_turn(session_id=session_id, user_id=context.uid)

    async def _runner() -> None:
        collector = _StreamCollector()
        await _run_chat_turn(
            turn,
            collector=collector,
            message=message,
            context=context,
            history=history,
            session_id=session_id,
            chat_model_cfg=chat_model_cfg,
            module_model_cfgs=module_model_cfgs,
            allow_confirm=True,
            resume_token=resume_token,
            resume_answer=answer,
            force_retrieve_all=force_retrieve_all,
            confirm_wait_ms=wait_ms,
        )

    turn.task = asyncio.create_task(_runner())

    async def event_generator():
        async for seq, payload in chat_turn_registry.follow(turn, 0):
            yield f"id: {seq}\n{payload}"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@router.get("/chat/stream/{session_id}/turns/{turn_id}")
async def reattach_chat_turn(
    session_id: str,
    turn_id: str,
    user: CurrentUser,
    after: int | None = None,
    last_event_id: Annotated[str | None, Header(alias="Last-Event-ID")] = None,
) -> StreamingResponse:
    """断线重连：从断点重播一个回合的事件（SSE Last-Event-ID 语义）。

    `after`（查询参数）或 `Last-Event-ID` 头指定"客户端已收到的最后序号"，
    服务端先补播序号之后的历史事件，再实时跟随直到回合终态。
    回合不存在 / 已过期 / 不属于当前用户或会话 → 404，前端应回退历史回放。
    """
    if after is not None and after > 0:
        after_seq = after
    elif last_event_id and str(last_event_id).strip().isdigit():
        after_seq = int(str(last_event_id).strip())
    else:
        after_seq = 0
    turn = chat_turn_registry.get_turn(
        turn_id, user_id=_current_uid(user), session_id=session_id
    )
    if turn is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="回合不存在或已过期")

    async def event_generator():
        async for seq, payload in chat_turn_registry.follow(turn, after_seq):
            yield f"id: {seq}\n{payload}"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@router.get("/chat/sessions/{session_id}/active-turn")
async def get_active_chat_turn(session_id: str, user: CurrentUser) -> dict:
    """发现会话中仍在进行中的回合（前端重进会话时调用，存在即重连直播）。"""
    turn = chat_turn_registry.find_active_turn(_current_uid(user), session_id)
    if turn is None:
        return {"turn_id": None}
    return {
        "turn_id": turn.turn_id,
        "status": turn.status,
        "last_seq": turn.last_seq,
    }


@router.post("/chat")
async def chat(req: ChatRequest, user: CurrentUser, db: DbSession):
    """用户端非流式问答。"""
    context = await _validate_context(user, req)
    session_id, history = await _prepare_session(db, user, req, context)
    context.session_id = session_id

    result: dict
    async with chat_model_scope(db):
        result = await run_agent(req.message, context, history)
    await ChatRepository(db).append_message(
        session_id,
        "assistant",
        result["answer"],
        citations=result.get("citations"),
        retrieval_trace={
            "query_rewrite": result.get("query_rewrite"),
            "tool_plan": result.get("tool_plan"),
            "context_resolution": result.get("context_resolution"),
            "research_mode": result.get("research_mode"),
            "agenda_advances": result.get("agenda_advances"),
            "tool_budget": result.get("tool_budget"),
            "evidence_pool": result.get("evidence_pool"),
            "evidence_export": result.get("evidence_export"),
            "intent_gate": result.get("intent_gate"),
            "intent_confirm": result.get("intent_confirm"),
            "steps": result.get("intermediate_steps", []),
            "role": context.role,
            "agent_code": context.agent_code,
        },
    )
    await db.commit()
    await chat_thread_store.append(session_id, assistant_text=str(result.get("answer") or ""))

    _defer = get_settings().celery_defer_seconds
    try:
        update_session_summary.apply_async(args=[session_id], countdown=_defer)
    except Exception:
        logger.exception("Failed to enqueue session summary for session %s", session_id)
    try:
        extract_and_store_memories_task.apply_async(args=[session_id], countdown=_defer)
    except Exception:
        logger.exception("Failed to enqueue memory extraction for session %s", session_id)
    return {
        "session_id": session_id,
        "answer": result["answer"],
        "citations": result.get("citations", []),
        "intermediate_steps": result.get("intermediate_steps", []),
        "query_rewrite": result.get("query_rewrite"),
        "agenda_advances": result.get("agenda_advances"),
        "tool_plan": result.get("tool_plan"),
        "context_resolution": result.get("context_resolution"),
        "research_mode": result.get("research_mode"),
        "tool_budget": result.get("tool_budget"),
        "evidence_pool": result.get("evidence_pool"),
        "evidence_export": result.get("evidence_export"),
    }


class FeedbackSubmit(BaseModel):
    """消息级反馈（点赞/点踩）请求体：badcase 回流的用户侧入口。"""

    session_id: str
    message_id: str

    rating: int

    reasons: list[str] = Field(default_factory=list)

    comment: str | None = None


@router.post("/chat/feedback")
async def submit_chat_feedback(payload: FeedbackSubmit, user: CurrentUser, db: DbSession):
    """提交/覆盖消息反馈；点踩经 Langfuse score 投影到原 trace（fail-open）。"""
    service = FeedbackService(FeedbackRepository(db))
    try:
        feedback = await service.submit(
            session_id=payload.session_id,
            message_id=payload.message_id,
            user_id=_current_uid(user),
            rating=payload.rating,
            reasons=payload.reasons,
            comment=payload.comment,
        )
    except FeedbackError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    await db.commit()
    return {
        "feedback_id": feedback.feedback_id,
        "message_id": feedback.message_id,
        "rating": int(feedback.rating),
        "reasons": feedback.reasons or [],
        "comment": feedback.comment,
        "trace_id": feedback.trace_id,
        "score_status": feedback.score_status,
    }


@router.get("/chat/feedback")
async def list_chat_feedback(session_id: str, user: CurrentUser, db: DbSession):
    """返回会话内全部反馈（前端回放时恢复按钮状态）。"""
    repo = FeedbackRepository(db)
    session = await ChatRepository(db).get_session(session_id, user_id=_current_uid(user))
    if session is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="会话不存在")
    items = await repo.list_session_feedback(session_id)
    await db.commit()
    return {"items": items, "reason_codes": sorted(FEEDBACK_REASON_CODES)}


@router.get("/chat/sessions")
async def list_chat_sessions(
    user: CurrentUser,
    db: DbSession,
    limit: int = 50,
) -> dict:
    """返回当前用户的历史会话列表，用于前端侧栏回放。"""
    sessions = await ChatRepository(db).list_user_sessions(
        _current_uid(user),
        limit=min(limit, 100),
    )
    return {"sessions": sessions}


@router.get("/chat/sessions/{session_id}")
async def get_chat_session(
    session_id: str,
    user: CurrentUser,
    db: DbSession,
) -> dict:
    """返回单个会话及其消息，供前端打开历史对话时回放。"""
    repo = ChatRepository(db)
    try:
        session = await repo.get_session(session_id, user_id=_current_uid(user))
    except LookupError:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="会话不存在")
    except PermissionError:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="会话不存在")

    messages = await repo.list_messages_with_details(session_id)
    return {
        "session_id": session.session_id,
        "title": session.title,
        "role": session.role,
        "messages": messages,
    }

@router.delete("/chat/sessions")
async def clear_chat_sessions(user: CurrentUser, db: DbSession) -> dict:
    """清空当前用户的全部历史对话（会话与消息随外键级联删除）。"""
    uid = _current_uid(user)
    deleted = await ChatRepository(db).delete_user_sessions(uid)
    await db.commit()
    return {"deleted": True, "deleted_sessions": deleted}


class MemoryPreferencesUpdate(BaseModel):
    """更新用户记忆偏好的请求体；未提供的字段保持原值。"""
    memory_enabled: bool | None = None
    store_preferences: bool | None = None
    inject_memories: bool | None = None


def _memory_gateway() -> Any:
    """记忆读写门面：`off` / `shadow` / `active` 的分派统一收在 `services/memory_gateway.py`。

    这里刻意**不再自己判模式**——灰度判断只允许有一份实现，否则三个入口对同一模式
    的理解迟早会分叉。检索/注入链路与 Celery 写入链路走的是同一个门面。
    """
    from app.services.memory_gateway import MemoryGateway

    return MemoryGateway()


@router.get("/memories/preferences")
async def get_memory_preferences(user: CurrentUser) -> dict:
    """返回当前用户的记忆开关（偏好表为继承组件，与 v2 模式无关）。"""
    uid = _current_uid(user)
    service = MemoryService()
    return await service.get_user_preferences(uid)


@router.patch("/memories/preferences")
async def update_memory_preferences(body: MemoryPreferencesUpdate, user: CurrentUser) -> dict:
    """更新当前用户的记忆开关，返回更新后的完整开关状态。"""
    uid = _current_uid(user)
    service = MemoryService()
    try:
        return await service.update_user_preferences(
            uid,
            memory_enabled=body.memory_enabled,
            store_preferences=body.store_preferences,
            inject_memories=body.inject_memories,
        )
    except Exception as exc:
        logger.exception("Failed to update memory preferences for %s", uid)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="更新记忆偏好失败") from exc


@router.get("/memories")
async def list_my_memories(user: CurrentUser, limit: int = 50) -> dict:
    """返回当前用户的记忆偏好与记忆列表。"""
    uid = _current_uid(user)
    return await _memory_gateway().get_user_memory_overview(uid, limit=min(limit, 100))


@router.delete("/memories/{identifier}")
async def delete_my_memory(identifier: str, user: CurrentUser) -> dict:
    """删除当前用户的一条记忆。

    `identifier` 的语义随数据源变化：`off` 模式是旧链路的 `entity`（主题名），
    shadow/active 模式是 v2 的 `memory_id`。门面内部按模式取用，
    因此这里无需分支；前端据概览响应里的 `memory_schema` 决定传哪个字段。
    """
    uid = _current_uid(user)
    try:
        await _memory_gateway().delete_memory(uid, identifier)
    except Exception as exc:
        logger.exception("Failed to delete memory for %s id=%s", uid, identifier)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="删除记忆失败") from exc
    return {"deleted": True, "entity": identifier}


@router.delete("/memories")
async def delete_my_memories(user: CurrentUser) -> dict:
    """清空当前用户的全部记忆。"""
    uid = _current_uid(user)
    try:
        await _memory_gateway().delete_by_user(uid)
    except Exception as exc:
        logger.exception("Failed to delete all memories for %s", uid)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="清空记忆失败") from exc
    return {"deleted": True}
