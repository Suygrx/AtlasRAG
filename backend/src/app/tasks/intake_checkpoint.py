"""入口图挂起态（HITL 检查点）的周期回收任务。

**职责边界（重要）**：本任务只做「防泄漏」，**不负责把答案送给用户**。
超时路径的答案送达由前端进度条归零后的自动 resume 完成——
服务端无法主动向已断开的 SSE 连接推送内容，让清扫任务"补发答案"是做不到的事。
因此在清扫时**不会**去驱动图（那会顺带跑完 meta 分支甚至整条检索链路，
却没有任何消费者，属于纯浪费）。

**为什么不需要额外收敛动作**：线程被回收即 `checkpoint_writes` 中的待应用写入被清除，
该线程不再"处于挂起态"；`inspect_intake_thread` 之后对它只会返回 `lost`，
调用方据此走 fail-open（整条按检索），不会出现"二次确认卡片"（不变式 2/3/4）。

**进程模型**：Celery worker 与 FastAPI 是不同进程，连接池不共享，
所以这里按需 `init_checkpoint()`（幂等，失败即返回 0，下次 beat 再试）。

**可观测性**：回收数量写日志。检查点静默增长是主要的泄漏风险，
没有这条日志就无法区分"没有挂起态"与"清扫一直失败"（本项目对静默降级的既有教训）。
"""

from __future__ import annotations

import logging

from app.tasks.celery_app import celery_app
from app.tasks.runtime import run_async as _run_async

logger = logging.getLogger(__name__)


async def sweep_intake_checkpoints() -> int:
    """回收超过 TTL 仍未回应的挂起检查点，返回回收条数。"""
    from app.agent.graphs import checkpoint as checkpoint_mod

    if not checkpoint_mod.checkpoint_enabled():
        await checkpoint_mod.init_checkpoint()
    if not checkpoint_mod.checkpoint_enabled():
        return 0
    ttl = checkpoint_mod.checkpoint_ttl_seconds()
    expired = await checkpoint_mod.purge_expired_threads(ttl)
    if expired:
        logger.info("intake checkpoint sweep reclaimed %d thread(s) (ttl=%ss)", len(expired), ttl)
    return len(expired)


@celery_app.task(name="tasks.sweep_intake_checkpoints", max_retries=0, queue="light")
def sweep_intake_checkpoints_task():
    """Celery 入口：同步包装异步清扫（失败只记录，避免重试风暴）。"""
    try:
        return _run_async(sweep_intake_checkpoints())
    except Exception:
        logger.exception("清扫入口图挂起态失败")
        return 0





async def sweep_chat_threads() -> int:
    """按 `chat_thread_ttl_seconds` 回收沉睡的对话线程（`chat:` 前缀，只防泄漏）。"""
    from app.agent.graphs import checkpoint as checkpoint_mod

    if not checkpoint_mod.checkpoint_enabled():
        await checkpoint_mod.init_checkpoint()
    if not checkpoint_mod.checkpoint_enabled():
        return 0
    from app.core.config import get_settings

    ttl = int(getattr(get_settings(), "chat_thread_ttl_seconds", 7 * 24 * 3600) or 7 * 24 * 3600)
    expired = await checkpoint_mod.purge_expired_chat_threads(ttl)
    return len(expired)


@celery_app.task(name="tasks.sweep_chat_threads", max_retries=0, queue="light")
def sweep_chat_threads_task():
    """Celery 入口：同步包装异步对话线程清扫。"""
    try:
        return _run_async(sweep_chat_threads())
    except Exception:
        logger.exception("清扫对话短期记忆线程失败")
        return 0
