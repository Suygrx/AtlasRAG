"""Postgres 检查点：连接池、saver 与 DSN 转换。

为什么单独一个模块（而不是散落在 chain / router 里）：

1. **DSN 不是同一个驱动**。业务库连接串由 `config.database_url` 产出，形态是
   `postgresql+asyncpg://…`（SQLAlchemy 方言前缀 + asyncpg）；而 `AsyncPostgresSaver`
   走 **psycopg v3**，两者连接串语法与驱动都不同。把转换收敛成一个函数，
   避免"两处各自拼一条"导致的静默不一致。
2. **连接池必须全进程复用**。`from_conn_string()` 每次调用都新建/关闭连接，
   在对话高频场景下是明确的资源浪费；这里在应用启动时建一次池，运行期共享。
3. **建表幂等**。`saver.setup()` 放在 FastAPI lifespan 启动钩子里执行一次；
   重复调用安全（内部按 `checkpoint_migrations` 表控制迁移版本）。

超时回收的定位（重要）：检查点是**跨进程可见**的，因此 Celery 兜底清扫任务
可以直接读到挂起态——这一条在 sqlite 档位下做不到（文件锁 + 跨进程可见性差），
是选择 Postgres 档位的实质收益之一。
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

from app.core.config import get_settings
from app.core.event_loop import (
    running_loop_supports_async_psycopg,
)

logger = logging.getLogger(__name__)



_UUID6_EPOCH_OFFSET = 0x01B21DD213814000
_TICKS_PER_SECOND = 10_000_000

_pool: Any = None
_saver: Any = None
_lock: asyncio.Lock | None = None


def checkpoint_dsn() -> str:
    """剥离 SQLAlchemy 方言前缀，得到 libpq 风格连接串。

    `postgresql+asyncpg://u:p@h:5432/db` → `postgresql://u:p@h:5432/db`
    只替换前缀，不重写其余部分：账号密码里的特殊字符已由 `database_url` 做过
    percent-encoding，libpq 同样接受该形态，重复编码反而会破坏凭据。
    """
    return str(get_settings().database_url).replace("postgresql+asyncpg://", "postgresql://", 1)


def checkpoint_ttl_seconds() -> int:
    """挂起态 TTL：超过该时长的未回应检查点会被 Celery 清扫任务回收。"""
    return int(getattr(get_settings(), "intent_confirm_checkpoint_ttl_seconds", 3600) or 3600)


def uuid6_cutoff(timestamp: float) -> str:
    """把 Unix 时间戳换算成 UUIDv6 的前 13 个字符（`xxxxxxxx-xxxx`）。

    UUIDv6 把 60 位时间戳拆成「高 48 位 + 低 12 位」，高 48 位即前 12 个十六进制字符
    （低 12 位落在第 4 组的版本号之后）。因此**按高 48 位做字符串比较等价于按时间排序**，
    分辨率 4096×100ns ≈ 0.41ms——对"清扫一小时前的挂起态"这个用途绰绰有余。

    这样做的好处：清扫任务不需要新表、不需要 Alembic 迁移，也不需要把
    时间戳塞进检查点元数据（后者要走 langgraph 内部接口，属于实现细节耦合）。
    """
    ticks = int(timestamp * _TICKS_PER_SECOND) + _UUID6_EPOCH_OFFSET
    top48 = ticks >> 12
    text = f"{top48:012x}"
    return f"{text[:8]}-{text[8:12]}"


def checkpoint_uuid6_time(checkpoint_id: str) -> float | None:
    """从 UUIDv6 形态的 checkpoints_id 还原创建时间（供测试与观测使用）。"""
    text = str(checkpoint_id or "").replace("-", "").lower()
    if len(text) != 32:
        return None
    try:
        top48 = int(text[:12], 16)
        low12 = int(text[13:16], 16)
    except ValueError:
        return None
    ticks = (top48 << 12) | low12
    return (ticks - _UUID6_EPOCH_OFFSET) / _TICKS_PER_SECOND


def checkpoint_enabled() -> bool:
    """确认流程是否具备持久化能力（未初始化时返回 False，调用方据此关闭确认）。"""
    return _saver is not None


def get_saver() -> Any:
    return _saver


async def init_checkpoint() -> Any:
    """应用启动时调用一次；重复调用直接返回已有实例（幂等）。

    失败不抛异常：确认功能属于增强能力，Postgres 不可达时应退化为"不挂起"，
    而不是让整个应用起不来（与门控的 fail-open 口径一致）。
    """
    global _pool, _saver, _lock
    if _lock is None:
        _lock = asyncio.Lock()
    async with _lock:
        if _saver is not None:
            return _saver





        if not running_loop_supports_async_psycopg():
            logger.error(
                "intake checkpoint disabled: 事件循环是 ProactorEventLoop，psycopg 异步无法使用"
                "（HITL 将永久不挂起）。Windows 上请用 `python serve.py` 启动后端，"
                "或为 uvicorn 显式指定 `--loop app.core.event_loop:selector_loop_factory`。"
            )
            _pool, _saver = None, None
            return None
        try:
            from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
            from psycopg.rows import dict_row
            from psycopg_pool import AsyncConnectionPool

            settings = get_settings()
            pool = AsyncConnectionPool(
                conninfo=checkpoint_dsn(),
                min_size=1,
                max_size=int(getattr(settings, "intent_confirm_pool_size", 4) or 4),
                open=False,


                kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
            )
            await pool.open(wait=True, timeout=float(getattr(settings, "intent_confirm_pool_timeout_seconds", 10) or 10))
            saver = AsyncPostgresSaver(pool)
            await saver.setup()
            _pool, _saver = pool, saver
            logger.info("intake checkpoint store ready (postgres)")
            return saver
        except Exception:
            logger.warning("intake checkpoint store unavailable; HITL will stay disabled", exc_info=True)
            _pool, _saver = None, None
            return None


async def close_checkpoint() -> None:
    global _pool, _saver
    pool, _pool, _saver = _pool, None, None
    if pool is not None:
        try:
            await pool.close()
        except Exception:
            logger.debug("intake checkpoint pool close failed", exc_info=True)


async def purge_expired_threads(ttl_seconds: int) -> list[str]:
    """删除超过 TTL 仍未回应的挂起检查点，返回被回收的 thread_id 列表。

    判定"仍在挂起"的依据是 `checkpoint_writes` 还有该线程的行：langgraph 在应用完
    一个检查点的写入后会清空对应写入；图正常跑完时该表没有残留，**只有停在中途**
    （即 `interrupt` 处）的线程才会留下待应用的写入。

    只回收本系统命名规则的线程（`session:token` 形态），不去动库里可能存在的其他线程。
    """
    if _saver is None or _pool is None:
        return []
    cutoff = uuid6_cutoff(time.time() - max(1, int(ttl_seconds)))
    expired: list[str] = []
    try:
        async with _pool.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                """
                SELECT w.thread_id, MIN(SUBSTRING(c.checkpoint_id, 1, 13)) AS oldest
                FROM checkpoint_writes w
                JOIN checkpoints c ON c.thread_id = w.thread_id
                WHERE w.thread_id LIKE '%:%'
                GROUP BY w.thread_id
                HAVING MIN(SUBSTRING(c.checkpoint_id, 1, 13)) < %s
                """,
                (cutoff,),
            )
            rows = await cur.fetchall()
        for row in rows:
            thread_id = str(row["thread_id"] if isinstance(row, dict) else row[0])
            await _saver.adelete_thread(thread_id)
            expired.append(thread_id)
        if expired:
            logger.info("intake checkpoint sweep reclaimed %d suspended thread(s)", len(expired))
    except Exception:
        logger.warning("intake checkpoint sweep failed", exc_info=True)
    return expired


async def purge_expired_chat_threads(ttl_seconds: int) -> list[str]:
    """按 TTL 回收对话短期记忆线程（方案 B 阶段 2），返回被回收的 thread_id 列表。

    与 `purge_expired_threads`（HITL 挂起态）的两点区别：
    1. **圈定范围**：只动 `chat:` 前缀线程（短期记忆命名空间，见 agent/shortterm.py），
       不触碰 `session:token`（HITL）与其他线程；
    2. **超期判定**：对话线程没有"挂起"概念，看的是**最新检查点**的时间——
       最新检查点都早于 cutoff，说明会话已沉睡超过 TTL（HITL 看的是最早检查点）。

    TTL 刻意与 HITL 拆分：挂起态 3600s，对话线程 `chat_thread_ttl_seconds`（缺省 7 天）。
    回收不影响产品数据：chat 消息表是权威记录，线程态可由 `load_chat_history` 回灌自愈。
    """
    if _saver is None or _pool is None:
        return []
    cutoff = uuid6_cutoff(time.time() - max(1, int(ttl_seconds)))
    expired: list[str] = []
    try:
        async with _pool.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                """
                SELECT c.thread_id, MAX(SUBSTRING(c.checkpoint_id, 1, 13)) AS latest
                FROM checkpoints c
                WHERE c.thread_id LIKE 'chat:%'
                GROUP BY c.thread_id
                HAVING MAX(SUBSTRING(c.checkpoint_id, 1, 13)) < %s
                """,
                (cutoff,),
            )
            rows = await cur.fetchall()
        for row in rows:
            thread_id = str(row["thread_id"] if isinstance(row, dict) else row[0])
            await _saver.adelete_thread(thread_id)
            expired.append(thread_id)
        if expired:
            logger.info(
                "chat thread sweep reclaimed %d thread(s) (ttl=%ss)", len(expired), ttl_seconds
            )
    except Exception:
        logger.warning("chat thread sweep failed", exc_info=True)
    return expired
