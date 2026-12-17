"""元数据审核与变更日志 Repository。

承接 MetadataService 的全部 SQL（逐字迁移，查询语义等价）；
`add` 只加入会话不 flush（与原实现一致，commit/flush 时机由调用方管理）。
"""

from __future__ import annotations

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.knowledge import (
    MetadataChangeLog,
    ReviewTask,
)


REVERSIBLE_OPERATIONS = {"initialize", "update", "auto_approve", "approve", "review"}


class MetadataRepository:
    """封装审核任务（ReviewTask）与变更日志（MetadataChangeLog）的数据访问。"""

    def __init__(self, session: AsyncSession):
        self.session = session

    async def add(self, row) -> None:
        """新增单行（只加入会话，不 flush）。"""
        self.session.add(row)





    async def list_review_queue(
        self,
        *,
        target_type: str | None = None,
        target_id: str | None = None,
        status: str = "pending",
        source: str | None = None,
        page: int = 1,
        page_size: int = 20,
    ) -> tuple[list[ReviewTask], int]:
        """分页列出审核任务（新者在前），返回 (rows, total)。"""
        filters = [ReviewTask.status == status]
        if target_type:
            filters.append(ReviewTask.target_type == target_type)
        if target_id:
            filters.append(ReviewTask.target_id == target_id)
        if source:
            filters.append(ReviewTask.source == source)
        count = int(await self.session.scalar(select(func.count()).select_from(ReviewTask).where(*filters)) or 0)
        rows = await self.session.execute(
            select(ReviewTask)
            .where(*filters)
            .order_by(ReviewTask.created_at.desc(), ReviewTask.id.desc())
            .offset((page - 1) * page_size)
            .limit(page_size)
        )
        return list(rows.scalars().all()), count

    async def supersede_pending_reviews(self, target_type: str, target_id: str, field: str) -> None:
        """把同对象同字段的 pending 审核项标记为 superseded（被新建议取代）。"""
        result = await self.session.execute(
            select(ReviewTask).where(
                ReviewTask.target_type == target_type,
                ReviewTask.target_id == target_id,
                ReviewTask.field == field,
                ReviewTask.status == "pending",
            )
        )
        for old_review in result.scalars().all():
            old_review.status = "superseded"

    async def get_review_by_id(self, review_id: str) -> ReviewTask | None:
        """按 review_id 查询审核任务。"""
        result = await self.session.execute(select(ReviewTask).where(ReviewTask.review_id == review_id))
        return result.scalar_one_or_none()





    async def list_change_logs(
        self,
        *,
        target_type: str | None = None,
        target_id: str | None = None,
        page: int = 1,
        page_size: int = 20,
    ) -> tuple[list[MetadataChangeLog], int]:
        """分页列出变更日志（新者在前），返回 (rows, total)。"""
        where = [MetadataChangeLog.target_type == target_type, MetadataChangeLog.target_id == target_id] if target_type and target_id else []
        count = int(await self.session.scalar(select(func.count()).select_from(MetadataChangeLog).where(*where)) or 0)
        rows = await self.session.execute(
            select(MetadataChangeLog)
            .where(*where)
            .order_by(MetadataChangeLog.id.desc())
            .offset((page - 1) * page_size)
            .limit(page_size)
        )
        return list(rows.scalars().all()), count

    async def list_reversible_changes(self, source: str) -> list[MetadataChangeLog]:
        """按来源列出可逆操作的变更事件（新的在前，后写的先回滚）。"""
        result = await self.session.execute(
            select(MetadataChangeLog)
            .where(MetadataChangeLog.source == source, MetadataChangeLog.operation.in_(REVERSIBLE_OPERATIONS))
            .order_by(MetadataChangeLog.id.desc())
        )
        return list(result.scalars().all())

    async def list_pending_changes(self, limit: int) -> list[MetadataChangeLog]:
        """取出一批 sync_status=pending 的变更事件。"""
        result = await self.session.execute(
            select(MetadataChangeLog).where(MetadataChangeLog.sync_status == "pending").limit(limit)
        )
        return list(result.scalars().all())

    async def get_change_by_id(self, change_id: str) -> MetadataChangeLog | None:
        """按 change_id 查询变更事件。"""
        result = await self.session.execute(select(MetadataChangeLog).where(MetadataChangeLog.change_id == change_id))
        return result.scalar_one_or_none()





    async def get_by_column(self, model: type, id_field, target_id: str):
        """按模型类与 ID 列定位对象（document/chunk 通用，模型选择逻辑由调用方负责）。"""
        result = await self.session.execute(select(model).where(id_field == target_id))
        return result.scalar_one_or_none()
