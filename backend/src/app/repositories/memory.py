"""跨会话长期记忆 repository：按用户隔离的 PG 读写与归并。"""

from __future__ import annotations

import uuid

from datetime import datetime

from sqlalchemy import and_, func, or_, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.knowledge import ConversationMemory, UserMemoryPreference


class MemoryRepository:
    def __init__(self, db: AsyncSession):
        self.db = db

    async def get_memory(
        self,
        user_id: str,
        entity: str,
    ) -> ConversationMemory | None:
        """按 (user_id, entity) 取单条记忆；权限隔离由 user_id 过滤保证。"""
        row = (
            await self.db.execute(
                select(ConversationMemory).where(
                    ConversationMemory.user_id == user_id,
                    ConversationMemory.entity == entity,
                )
            )
        ).scalar_one_or_none()
        return row

    async def upsert_memory(
        self,
        user_id: str,
        entity: str,
        preference: str,
        memory_type: str = "semantic",
        importance: float = 0.5,
        confidence: float = 0.7,
        source: str = "llm",
        session_id: str | None = None,
        vector_id: str | None = None,
    ) -> ConversationMemory:
        """按 (user_id, entity) 归并：同名实体覆盖偏好，保留更高置信/重要度。

        - 新抽取的记忆通常比旧记忆更贴近用户当前状态，因此偏好以本次为准。
        - 置信度/重要度取历史与本次较高值，避免高价值记忆被低置信覆盖降权。
        - 已存在向量 id 时复用；仅当从未写入向量时补写新 id。
        """
        entity = (entity or "")[:128]
        existing = await self.get_memory(user_id, entity)
        if existing is None:
            row = ConversationMemory(
                memory_id=f"mem_{uuid.uuid4().hex[:20]}",
                user_id=user_id,
                session_id=session_id,
                entity=entity,
                preference=preference,
                memory_type=memory_type,
                importance=importance,
                confidence=confidence,
                source=source,
                vector_id=vector_id,
            )
            self.db.add(row)
            await self.db.flush()
            return row

        existing.preference = preference
        existing.importance = max(existing.importance or 0.0, importance)
        existing.confidence = max(existing.confidence or 0.0, confidence)
        existing.memory_type = memory_type
        if session_id:
            existing.session_id = session_id
        if existing.vector_id is None and vector_id:
            existing.vector_id = vector_id
        existing.last_active_at = func.now()
        await self.db.flush()
        return existing

    async def list_memories_by_user(
        self,
        user_id: str,
        limit: int = 50,
    ) -> list[ConversationMemory]:
        """返回某用户全部记忆，按最近活跃倒序。"""
        rows = (
            (
                await self.db.execute(
                    select(ConversationMemory)
                    .where(ConversationMemory.user_id == user_id)
                    .order_by(ConversationMemory.last_active_at.desc())
                    .limit(limit)
                )
            )
            .scalars()
            .all()
        )
        return list(rows)

    async def delete_memory(
        self,
        user_id: str,
        entity: str,
    ) -> ConversationMemory | None:
        """按 (user_id, entity) 删除一行，返回被删对象以便清理向量。"""
        existing = await self.get_memory(user_id, entity)
        if existing is not None:
            await self.db.delete(existing)
            await self.db.flush()
        return existing

    async def delete_memories_by_user(self, user_id: str) -> list[ConversationMemory]:
        """删除某用户全部记忆，返回被删对象以便清理向量。"""
        rows = (
            await self.db.execute(
                select(ConversationMemory).where(ConversationMemory.user_id == user_id)
            )
        ).scalars().all()
        for row in list(rows):
            await self.db.delete(row)
        await self.db.flush()
        return list(rows)


    async def get_memories_by_ids(
        self,
        user_id: str,
        memory_ids: list[str],
    ) -> list[ConversationMemory]:
        """按 memory_id 批量取某用户的记忆，供检索打分使用（user_id 保证权限隔离）。"""
        if not memory_ids:
            return []
        rows = (
            await self.db.execute(
                select(ConversationMemory).where(
                    ConversationMemory.user_id == user_id,
                    ConversationMemory.memory_id.in_(memory_ids),
                )
            )
        ).scalars().all()
        return list(rows)

    async def touch_memories(
        self,
        user_id: str,
        entities: list[str],
    ) -> int:
        """记忆被检索命中时：激活计数 +1，并刷新 last_active_at（用于衰减权重）。"""
        if not entities:
            return 0
        result = await self.db.execute(
            update(ConversationMemory)
            .where(
                ConversationMemory.user_id == user_id,
                ConversationMemory.entity.in_(entities),
            )
            .values(
                access_count=ConversationMemory.access_count + 1,
                last_active_at=func.now(),
            )
        )
        return int(result.rowcount or 0)

    async def list_stale_memories(
        self,
        user_id: str | None = None,
        cutoff: datetime | None = None,
        limit: int = 500,
    ) -> list[ConversationMemory]:
        """返回可能过期的候选记忆：长期未活跃 或 已到显式过期时间。

        权限隔离：传 user_id 时只针对该用户；不传用于后台全量清理。
        """
        conditions: list = []
        if cutoff is not None:
            conditions.append(ConversationMemory.last_active_at < cutoff)
        conditions.append(
            and_(
                ConversationMemory.expires_at.isnot(None),
                ConversationMemory.expires_at < func.now(),
            )
        )
        stmt = select(ConversationMemory).where(or_(*conditions))
        if user_id:
            stmt = stmt.where(ConversationMemory.user_id == user_id)
        stmt = stmt.order_by(ConversationMemory.last_active_at.asc()).limit(limit)
        return list((await self.db.execute(stmt)).scalars().all())

    async def delete_memories_by_memory_ids(
        self,
        memory_ids: list[str],
    ) -> list[ConversationMemory]:
        """按 memory_id 批量删除（内部清理/过期使用），返回被删对象以便清向量。"""
        if not memory_ids:
            return []
        rows = (
            await self.db.execute(
                select(ConversationMemory).where(ConversationMemory.memory_id.in_(memory_ids))
            )
        ).scalars().all()
        for row in list(rows):
            await self.db.delete(row)
        await self.db.flush()
        return list(rows)

    async def get_user_memory_prefs(self, user_id: str) -> UserMemoryPreference | None:
        """读取某用户的记忆偏好记录；不存在返回 None（视为全部开启）。"""
        return (
            await self.db.execute(
                select(UserMemoryPreference).where(UserMemoryPreference.user_id == user_id)
            )
        ).scalar_one_or_none()

    async def upsert_user_memory_prefs(
        self,
        user_id: str,
        memory_enabled: bool | None = None,
        store_preferences: bool | None = None,
        inject_memories: bool | None = None,
    ) -> UserMemoryPreference:
        """按 user_id 归并更新记忆偏好；不存在则创建（缺省全部开启）。"""
        row = await self.get_user_memory_prefs(user_id)
        if row is None:
            row = UserMemoryPreference(
                user_id=user_id,
                memory_enabled=True,
                store_preferences=True,
                inject_memories=True,
            )
            self.db.add(row)
        if memory_enabled is not None:
            row.memory_enabled = memory_enabled
        if store_preferences is not None:
            row.store_preferences = store_preferences
        if inject_memories is not None:
            row.inject_memories = inject_memories
        await self.db.flush()
        return row
