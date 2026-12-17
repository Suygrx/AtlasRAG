"""Redis broker 辅助函数，供各任务模块共享。

Celery Redis transport 会把待执行消息放在 `celery` list 中；已消费但未确认
（worker 崩溃）的消息放在 unacked hash 中，等待 visibility timeout 后重新入队。
这里统一提供“消息是否仍在 broker 中”的检查，供调度去重与兜底回收使用。
"""

from __future__ import annotations

import json


def _extract_message_id(raw) -> str | None:
    """Extract Celery task id from a redis transport message.

    Celery 5.x redis transport stores queued body and unacked values with
    different shapes (dict vs. [message, "", "celery"]), so both are handled.
    """
    if not raw:
        return None
    try:
        parsed = json.loads(raw)
    except (TypeError, ValueError):
        return None
    message = parsed[0] if isinstance(parsed, list) and parsed and isinstance(parsed[0], dict) else parsed
    if not isinstance(message, dict):
        return None
    headers = message.get("headers") or {}
    return headers.get("id") or message.get("id")


def task_message_queued(celery_task_id: str | None) -> bool:
    """检查 broker 队列中是否仍存在该任务的消息（含待重投递的 unacked 消息）。"""
    if not celery_task_id:
        return False
    try:
        import redis as _redis

        from app.core.config import get_settings

        broker = _redis.Redis.from_url(
            get_settings().celery_broker_url, socket_connect_timeout=3, protocol=2
        )
        for i in range(broker.llen("celery")):
            raw = broker.lindex("celery", i)
            if not raw:
                break
            try:
                if _extract_message_id(raw) == celery_task_id:
                    return True
            except Exception:
                continue


        for name in ("unacked", "unacked_index"):
            if broker.exists(name) and broker.type(name).decode() == "hash":
                for key in broker.hkeys(name):
                    try:
                        raw = broker.hget(name, key)
                        if not raw:
                            continue
                        message_id = _extract_message_id(raw)
                        if message_id == celery_task_id:
                            return True
                    except Exception:
                        continue
    except Exception:

        pass
    return False


def worker_active_task_ids(timeout: float = 5.0) -> set[str] | None:
    """查询 worker 当前正在执行的 Celery 任务 ID 集合（僵死任务对账用）。

    返回值语义：
    - set（可为空集合）：至少有一个 worker 明确应答，结果是确定的事实；
      空集合表示 worker 在线但没有任何任务在执行——此时 PG 里所有 running
      行都是僵死任务。
    - None：无法确定（broker 不可达 / 无任何 worker 应答）。调用方必须退回
      纯超时口径，绝不能把"查不到"当成"没在执行"——worker 死亡期间消息仍在
      unacked 中，visibility timeout 后会被重投，此时收口运行行会造成双重执行。

    注意：solo 池下 worker 执行长任务时主循环被占用，可能不响应 inspect 而
    返回 None；prefork 池（生产部署）由主进程应答，不受长任务影响。
    """
    try:
        from app.tasks.celery_app import celery_app

        reply = celery_app.control.inspect(timeout=timeout).active()
    except Exception:
        return None
    if not reply:
        return None
    active_ids: set[str] = set()
    for tasks in reply.values():
        for item in tasks or []:
            task_id = item.get("id") if isinstance(item, dict) else None
            if task_id:
                active_ids.add(str(task_id))
    return active_ids


def worker_active_task_ids(timeout: float = 5.0) -> set[str] | None:
    """查询 worker 当前正在执行的 Celery 任务 ID 集合（僵死任务对账用）。

    返回值语义：
    - set（可为空集合）：至少有一个 worker 明确应答，结果是确定的事实；
      空集合表示 worker 在线但没有任何任务在执行——此时 PG 里所有 running
      行都是僵死任务。
    - None：无法确定（broker 不可达 / 无任何 worker 应答）。调用方必须退回
      纯超时口径，绝不能把"查不到"当成"没在执行"——worker 死亡期间消息仍在
      unacked 中，visibility timeout 后会被重投，此时收口运行行会造成双重执行。

    注意：solo 池下 worker 执行长任务时主循环被占用，可能不响应 inspect 而
    返回 None；prefork 池（生产部署）由主进程应答，不受长任务影响。
    """
    try:
        from app.tasks.celery_app import celery_app

        reply = celery_app.control.inspect(timeout=timeout).active()
    except Exception:
        return None
    if not reply:
        return None
    active_ids: set[str] = set()
    for tasks in reply.values():
        for item in tasks or []:
            task_id = item.get("id") if isinstance(item, dict) else None
            if task_id:
                active_ids.add(str(task_id))
    return active_ids


def worker_active_task_ids(timeout: float = 5.0) -> set[str] | None:
    """查询 worker 当前正在执行的 Celery 任务 ID 集合（僵死任务对账用）。

    返回值语义：
    - set（可为空集合）：至少有一个 worker 明确应答，结果是确定的事实；
      空集合表示 worker 在线但没有任何任务在执行——此时 PG 里所有 running
      行都是僵死任务。
    - None：无法确定（broker 不可达 / 无任何 worker 应答）。调用方必须退回
      纯超时口径，绝不能把"查不到"当成"没在执行"——worker 死亡期间消息仍在
      unacked 中，visibility timeout 后会被重投，此时收口运行行会造成双重执行。

    注意：solo 池下 worker 执行长任务时主循环被占用，可能不响应 inspect 而
    返回 None；prefork 池（生产部署）由主进程应答，不受长任务影响。
    """
    try:
        from app.tasks.celery_app import celery_app

        reply = celery_app.control.inspect(timeout=timeout).active()
    except Exception:
        return None
    if not reply:
        return None
    active_ids: set[str] = set()
    for tasks in reply.values():
        for item in tasks or []:
            task_id = item.get("id") if isinstance(item, dict) else None
            if task_id:
                active_ids.add(str(task_id))
    return active_ids
