"""会话摘要生成任务：把早期对话压缩成 session_summary，供超窗上下文补全。"""

from __future__ import annotations

import logging

from app.agent.llm import MODULE_MEMORY, get_langchain_llm
from app.db.postgres import async_session
from app.prompts.registry import PROMPT_REGISTRY
from app.prompts.services import SESSION_SUMMARY
from app.repositories.chat import ChatRepository
from app.tasks.celery_app import celery_app
from app.tasks.runtime import run_async as _run_async

logger = logging.getLogger(__name__)


def _clip_summary_content(content: object, cap: int) -> str:
    """按上限截断单条消息内容；cap<=0 或未超限时原样返回（None 安全）。"""
    text = str(content or "")
    if cap <= 0 or len(text) <= cap:
        return text
    return text[:cap] + "…（已截断）"


async def generate_session_summary(session_id: str) -> str | None:
    """读取会话近期消息，结合已有摘要生成/合并新的会话摘要。

    幂等：重复调用会基于最新对话重新生成，不会累积冗余。
    LLM 失败时静默返回既有摘要，不影响聊天主链路。

    输入预算（2026-10-26 上下文压缩）：此前把会话**全部**消息全文喂给 LLM，
    长会话下摘要任务自身就会超窗（14B 输入端静默截断）。三道闸：
    1. 尾部窗口（`session_summary_max_messages`）——更早内容靠已有摘要增量合并；
    2. 单条截断（`session_summary_per_msg_chars`）——摘要要的是主题脉络不是原文；
    3. 总字符预算（`session_summary_max_input_chars`）——超出从最旧丢弃
       （与 history_requirements 的"从最旧丢"同一安全方向：用户的要求多数靠近当下）。
    """
    from app.core.config import get_settings

    settings = get_settings()
    max_messages = max(int(getattr(settings, "session_summary_max_messages", 60) if getattr(settings, "session_summary_max_messages", None) is not None else 60), 1)
    raw_per = getattr(settings, "session_summary_per_msg_chars", 500)
    per_msg_chars = max(int(500 if raw_per is None else raw_per), 0)
    raw_budget = getattr(settings, "session_summary_max_input_chars", 20000)
    max_input_chars = max(int(20000 if raw_budget is None else raw_budget), 1000)
    async with async_session() as db:
        repo = ChatRepository(db)
        session = await repo.get_session(session_id)
        existing = session.session_summary or ""
        messages = await repo.list_messages_for_summary(session_id, limit=max_messages)
        if not any(msg["role"] == "user" for msg in messages):
            return existing or None

        lines = [
            f"{'用户' if msg['role'] == 'user' else '助手'}: {_clip_summary_content(msg['content'], per_msg_chars)}"
            for msg in messages
        ]
        kept: list[str] = []
        total = 0
        for line in reversed(lines):
            if total + len(line) > max_input_chars and kept:
                break
            total += len(line)
            kept.append(line)
        conversation = "\n".join(reversed(kept))
        if len(kept) < len(lines):
            conversation = f"…（更早的对话已并入既有摘要，此处仅最近 {len(kept)} 条）\n{conversation}"
        try:


            from app.services.chat_model_service import chat_model_scope

            async with chat_model_scope(db):
                llm = get_langchain_llm(temperature=0.0, module=MODULE_MEMORY)
                response = await llm.ainvoke(
                    PROMPT_REGISTRY.render(
                        SESSION_SUMMARY.name,
                        existing_summary=existing or "（无）",
                        conversation=conversation,
                    )
                )
            summary = str(response.content).strip()
        except Exception as exc:
            logger.warning("会话摘要生成失败 session=%s: %s", session_id, exc)
            return existing or None

        await repo.update_session_summary(session_id, summary)
        await db.commit()


        try:
            from app.agent.shortterm import chat_thread_store

            await chat_thread_store.append(session_id, summary=summary)
        except Exception as exc:
            logger.warning("会话摘要镜像线程态失败 session=%s: %s", session_id, exc)
        return summary


@celery_app.task(name="tasks.update_session_summary", max_retries=1, queue="light")
def update_session_summary(session_id: str):
    """Celery 入口：同步包装异步摘要生成。"""
    try:
        return _run_async(generate_session_summary(session_id))
    except Exception:
        logger.exception("更新会话摘要失败 session=%s", session_id)
        return None


async def extract_and_store_memories(session_id: str) -> int:
    """读取会话最近对话，抽取并落库用户长期记忆。

    幂等：重复调用会再次抽取并归并，同名实体覆盖偏好、保留更高置信/重要度。
    LLM/向量服务失败时静默降级，不影响聊天主链路。
    """
    async with async_session() as db:
        repo = ChatRepository(db)
        session = await repo.get_session(session_id)
        turns = await repo.list_recent_messages(session_id, limit=20)
        if not any(turn["role"] == "user" for turn in turns):
            return 0
        user_id = session.user_id
    try:
        from app.services.chat_model_service import chat_model_scope
        from app.services.memory_gateway import MemoryGateway

        async with async_session() as db:

            async with chat_model_scope(db):


                stored = await MemoryGateway().store(user_id, session_id, turns)
        return stored
    except Exception as exc:
        logger.warning("长期记忆抽取失败 session=%s: %s", session_id, exc)
        return 0


@celery_app.task(name="tasks.purge_expired_memories", max_retries=0, queue="light")
def purge_expired_memories_task():
    """Celery 入口：同步包装异步长期记忆清理。"""
    try:
        return _run_async(purge_expired_memories())
    except Exception:
        logger.exception("清理长期记忆失败")
        return 0


async def purge_expired_memories() -> int:
    """后台周期清理：回收显式过期或长期未激活的低重要度记忆。"""
    try:
        from app.services.memory_service import MemoryService

        return await MemoryService().purge_stale_memories()
    except Exception as exc:
        logger.warning("长期记忆清理失败: %s", exc)
        return 0


@celery_app.task(name="tasks.extract_and_store_memories", max_retries=1, queue="light")
def extract_and_store_memories_task(session_id: str):
    """Celery 入口：同步包装异步记忆抽取。"""
    try:
        return _run_async(extract_and_store_memories(session_id))
    except Exception:
        logger.exception("提取长期记忆失败 session=%s", session_id)
        return 0





async def run_memory_health_review(user_id: str, dry_run: bool | None = None) -> dict:
    """长期记忆 v2 健康审查：过期/休眠回收 + 冲突归并（dry-run 优先）。

    三重前置检查，任一不满足即跳过并**留下原因**（不静默）：
    1. `memory_v2_health_review_enabled`（部署级总开关，缺省 False）；
    2. `memory_v2_mode` 不得为 off——v2 未被信任时不该由 v2 去改动记忆状态；
    3. `dry_run` 未显式指定时取 `memory_v2_health_review_dry_run`（缺省 True）。
    Celery 无请求作用域：任务内自行解析消息模型模块档，与聊天链路同一份配置。
    """
    from app.core.config import get_settings

    settings = get_settings()
    if not getattr(settings, "memory_v2_health_review_enabled", False):
        logger.info("v2 健康审查未启用，跳过 uid=%s", user_id)
        return {"skipped": "disabled"}
    if str(getattr(settings, "memory_v2_mode", "off") or "off") == "off":
        logger.info("v2 健康审查跳过：memory_v2_mode=off uid=%s", user_id)
        return {"skipped": "mode_off"}
    if dry_run is None:
        dry_run = bool(getattr(settings, "memory_v2_health_review_dry_run", True))

    try:
        from app.services.chat_model_service import chat_model_scope
        from app.services.memory_service_v2 import MemoryServiceV2

        async with async_session() as db:
            async with chat_model_scope(db):
                return await MemoryServiceV2().review_memories(user_id, dry_run=dry_run)
    except Exception as exc:
        logger.warning("v2 健康审查失败 uid=%s: %s", user_id, exc)
        return {"skipped": "error", "error": str(exc)}


@celery_app.task(name="tasks.run_memory_health_review", max_retries=0, queue="light")
def run_memory_health_review_task(user_id: str, dry_run: bool | None = None):
    """Celery 入口：同步包装异步健康审查。"""
    try:
        return _run_async(run_memory_health_review(user_id, dry_run=dry_run))
    except Exception:
        logger.exception("v2 健康审查任务失败 uid=%s", user_id)
        return {"skipped": "exception"}


def enqueue_memory_health_review(user_id: str) -> bool:
    """按开关投递健康审查任务；未启用返回 False。

    刻意不在旧的写入链路里直接调用：v2 抽取尚未接线（阶段 5），
    从旧链路触发 v2 审查会让「off 模式行为完全不变」这条验收前提失效。
    """
    from app.core.config import get_settings

    if not getattr(get_settings(), "memory_v2_health_review_enabled", False):
        return False
    try:
        run_memory_health_review_task.apply_async(args=[user_id])
        return True
    except Exception:
        logger.warning("v2 健康审查任务投递失败 uid=%s", user_id)
        return False
