"""长期记忆 v2 仓储：类型化记忆条目 `memory_entries` 的 PG 读写。

设计文档：`docs/memory-v2-rebuild-plan-20261006.md`。

与旧仓储（`repositories/memory.py`）的关系：**并行存在，互不干扰**。
本仓储只服务 `memory_v2_mode != off` 的链路，旧链路继续用旧仓储与旧表。

本层遵循项目约定：**只 flush，不 commit**——事务归属调用方
（服务层用 `async with async_session() as db` 包裹，锁与提交都在那里收口）。

三处刻意设计与旧仓储不同：
1. **失效不删除**：`mark_stale` 只改 `status` 并记录 `superseded_by`（可回指），
   保留审计与「为什么会忘」的可解释性；只有用户主动要求遗忘（清空记忆）才物理删除。
2. **归并不按 (user_id, entity) 唯一键**：改由服务层的向量近重复判定驱动，
   仓储只提供 `create_entry` / `update_entry` 两个明确动作，不在 SQL 层偷偷归并。
3. **程序记忆复现计数**：`increment_recurrence` 独立成方法，让「≥2 次才准入」
   这条门槛的计数来源可被单独测试与审计。
"""

from __future__ import annotations

import uuid

from datetime import datetime

from sqlalchemy import and_, func, or_, select, text as sql_text, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.knowledge import MemoryEntry


class MemoryEntryRepository:
    """`memory_entries` 表的读写门面；所有方法都要求显式传 `user_id` 做权限隔离。"""

    def __init__(self, db: AsyncSession):
        self.db = db



    async def lock_user(self, user_id: str) -> None:
        """按 user_id 取事务级咨询锁，串行化同用户的并发写入。

        只执行锁语句不做提交；锁随外层事务结束自动释放（xact 级）。
        继承旧链路的锁纪律：归并、健康审查、写入三处必须共用**同一把**锁
        （`hashtext(user_id)`），否则并发写会交错。哈希冲突跨用户互斥属
        可接受的低概率误伤（操作幂等，重跑无副作用）。
        """
        await self.db.execute(
            sql_text("SELECT pg_advisory_xact_lock(hashtext(:uid))"),
            {"uid": user_id},
        )



    async def create_entry(
        self,
        user_id: str,
        memory_type: str,
        title: str,
        content: str,
        details: dict | None = None,
        occurred_at: datetime | None = None,
        importance: float = 0.5,
        confidence: float = 0.7,
        recurrence_count: int = 1,
        source: str = "llm",
        session_id: str | None = None,
        vector_id: str | None = None,
        expires_at: datetime | None = None,
    ) -> MemoryEntry:
        """新建一条记忆条目（调用方负责类型归一化与准入门槛判定）。"""
        row = MemoryEntry(
            memory_id=f"mem_{uuid.uuid4().hex[:20]}",
            user_id=user_id,
            session_id=session_id,
            memory_type=memory_type,
            title=(title or "")[:128],
            content=content,
            details=details or {},
            occurred_at=occurred_at,
            importance=importance,
            confidence=confidence,
            recurrence_count=max(1, int(recurrence_count or 1)),
            status="active",
            source=source,
            vector_id=vector_id,
            expires_at=expires_at,
        )
        self.db.add(row)
        await self.db.flush()
        return row

    async def update_entry(
        self,
        entry: MemoryEntry,
        *,
        content: str | None = None,
        title: str | None = None,
        details: dict | None = None,
        occurred_at: datetime | None = None,
        importance: float | None = None,
        confidence: float | None = None,
        memory_type: str | None = None,
        session_id: str | None = None,
        vector_id: str | None = None,
    ) -> MemoryEntry:
        """就地更新一条既有记忆（近重复归并 / 冲突覆盖时使用）。

        置信度与重要度**取历史与本次的较高值**：新抽取的内容更贴近用户当前状态
        （内容以本次为准），但不应把一条高价值记忆的权重压低——旧仓储同款约定。
        类型可变（例如情节记忆因复现达到门槛而升格为程序记忆）。
        """
        if content is not None:
            entry.content = content
        if title is not None:
            entry.title = title[:128]
        if details is not None:
            entry.details = details
        if occurred_at is not None:
            entry.occurred_at = occurred_at
        if memory_type is not None:
            entry.memory_type = memory_type
        if importance is not None:
            entry.importance = max(float(entry.importance or 0.0), float(importance))
        if confidence is not None:
            entry.confidence = max(float(entry.confidence or 0.0), float(confidence))
        if session_id:
            entry.session_id = session_id
        if vector_id and entry.vector_id is None:
            entry.vector_id = vector_id

        entry.status = "active"
        entry.last_active_at = func.now()
        await self.db.flush()
        return entry

    async def set_vector_id(self, user_id: str, memory_id: str, vector_id: str) -> int:
        """补写向量 ID（嵌入成功但当时未落 ID 的场景）。"""
        result = await self.db.execute(
            update(MemoryEntry)
            .where(MemoryEntry.user_id == user_id, MemoryEntry.memory_id == memory_id)
            .values(vector_id=vector_id, updated_at=func.now())
        )
        return int(result.rowcount or 0)

    async def increment_recurrence(self, user_id: str, memory_id: str, delta: int = 1) -> int:
        """累加跨会话复现次数（程序记忆准入门槛的计数来源）；返回受影响行数。"""
        result = await self.db.execute(
            update(MemoryEntry)
            .where(MemoryEntry.user_id == user_id, MemoryEntry.memory_id == memory_id)
            .values(
                recurrence_count=MemoryEntry.recurrence_count + max(1, int(delta or 1)),
                last_active_at=func.now(),
                updated_at=func.now(),
            )
        )
        return int(result.rowcount or 0)

    async def touch_entries(self, user_id: str, memory_ids: list[str]) -> int:
        """记忆被检索命中：激活计数 +1 并刷新 last_active_at（衰减依据）。

        只对 `active` 行生效——失效记忆不应被「读到即续命」。
        """
        if not memory_ids:
            return 0
        result = await self.db.execute(
            update(MemoryEntry)
            .where(
                MemoryEntry.user_id == user_id,
                MemoryEntry.memory_id.in_(memory_ids),
                MemoryEntry.status == "active",
            )
            .values(
                access_count=MemoryEntry.access_count + 1,
                last_active_at=func.now(),
                updated_at=func.now(),
            )
        )
        return int(result.rowcount or 0)

    async def mark_stale(
        self,
        user_id: str,
        memory_ids: list[str] | None = None,
        *,
        memory_id: str | None = None,
        superseded_by: str | None = None,
    ) -> int:
        """把记忆标记为失效（不物理删除），返回受影响行数。

        - `superseded_by` 记录「被哪条记忆取代」，保留可回指链路
          （可审计「这条为什么失效、被谁取代」）。
        - 幂等：已经是 `stale` 的行重复标记不会改变结果，但计数会照常返回——
          调用方若需要「本次真正失效了几条」，应先查询再标记。
        """
        targets = list(memory_ids or ([memory_id] if memory_id else []))
        if not targets:
            return 0
        values: dict = {"status": "stale", "updated_at": func.now()}
        if superseded_by:
            values["superseded_by"] = superseded_by
        result = await self.db.execute(
            update(MemoryEntry)
            .where(MemoryEntry.user_id == user_id, MemoryEntry.memory_id.in_(targets))
            .values(**values)
        )
        return int(result.rowcount or 0)



    async def get_entry(self, user_id: str, memory_id: str) -> MemoryEntry | None:
        """按 (user_id, memory_id) 取单条；user_id 过滤即权限隔离。"""
        return (
            await self.db.execute(
                select(MemoryEntry).where(
                    MemoryEntry.user_id == user_id,
                    MemoryEntry.memory_id == memory_id,
                )
            )
        ).scalar_one_or_none()

    async def get_entries_by_ids(
        self,
        user_id: str,
        memory_ids: list[str],
    ) -> list[MemoryEntry]:
        """按 memory_id 批量取某用户的条目，供检索打分（向量召回后回查 PG 元数据）。"""
        if not memory_ids:
            return []
        return list(
            (
                await self.db.execute(
                    select(MemoryEntry).where(
                        MemoryEntry.user_id == user_id,
                        MemoryEntry.memory_id.in_(memory_ids),
                    )
                )
            ).scalars().all()
        )

    async def list_entries_by_user(
        self,
        user_id: str,
        status: str = "active",
        memory_type: str | None = None,
        limit: int = 50,
    ) -> list[MemoryEntry]:
        """设置页列表 / 类型统计：按最近活跃倒序，可选按状态与类型过滤。"""
        stmt = select(MemoryEntry).where(
            MemoryEntry.user_id == user_id,
            MemoryEntry.status == status,
        )
        if memory_type:
            stmt = stmt.where(MemoryEntry.memory_type == memory_type)
        stmt = stmt.order_by(MemoryEntry.last_active_at.desc()).limit(limit)
        return list((await self.db.execute(stmt)).scalars().all())

    async def list_active_entries(self, user_id: str, limit: int = 500) -> list[MemoryEntry]:
        """读取该用户全部生效记忆（按 `last_active_at` 倒序，带上限）。

        用途：v2 健康审查的扫描输入（过期/休眠回收 + 冲突归并）。
        """
        return list(
            (
                await self.db.execute(
                    select(MemoryEntry)
                    .where(MemoryEntry.user_id == user_id, MemoryEntry.status == "active")
                    .order_by(MemoryEntry.last_active_at.desc())
                    .limit(limit)
                )
            ).scalars().all()
        )

    async def list_expired_candidates(
        self,
        user_id: str | None = None,
        cutoff: datetime | None = None,
        limit: int = 500,
    ) -> list[MemoryEntry]:
        """回收候选：已到显式过期时间，或长期未活跃的 `active` 行。

        只扫 `active`：已经是 stale/superseded 的行不需要重复处理。
        权限隔离：传 user_id 只针对该用户；不传用于后台全量扫描。
        """
        conditions: list = [
            and_(
                MemoryEntry.expires_at.isnot(None),
                MemoryEntry.expires_at < func.now(),
            )
        ]
        if cutoff is not None:
            conditions.append(MemoryEntry.last_active_at < cutoff)
        stmt = select(MemoryEntry).where(
            MemoryEntry.status == "active",
            or_(*conditions),
        )
        if user_id:
            stmt = stmt.where(MemoryEntry.user_id == user_id)
        stmt = stmt.order_by(MemoryEntry.last_active_at.asc()).limit(limit)
        return list((await self.db.execute(stmt)).scalars().all())



    async def delete_entry(self, user_id: str, memory_id: str) -> MemoryEntry | None:
        """物理删除一条：用户点了「删除这条记忆」才走这里，返回被删对象以便清向量。"""
        row = await self.get_entry(user_id, memory_id)
        if row is not None:
            await self.db.delete(row)
            await self.db.flush()
        return row

    async def delete_entries_by_user(self, user_id: str) -> list[MemoryEntry]:
        """物理删除某用户全部记忆（「清空全部记忆」），返回被删对象以便清向量。

        注意与 `mark_stale` 的区别：这是**用户明示要遗忘**，必须真删；
        系统自己判定失效（冲突、过期）只标记状态，避免静默删数据。
        """
        rows = list(
            (
                await self.db.execute(
                    select(MemoryEntry).where(MemoryEntry.user_id == user_id)
                )
            ).scalars().all()
        )
        for row in rows:
            await self.db.delete(row)
        await self.db.flush()
        return rows

    async def delete_entries_by_ids(self, memory_ids: list[str]) -> list[MemoryEntry]:
        """按 memory_id 批量物理删除（内部治理使用），返回被删对象以便清向量。"""
        if not memory_ids:
            return []
        rows = list(
            (
                await self.db.execute(
                    select(MemoryEntry).where(MemoryEntry.memory_id.in_(memory_ids))
                )
            ).scalars().all()
        )
        for row in rows:
            await self.db.delete(row)
        await self.db.flush()
        return rows
