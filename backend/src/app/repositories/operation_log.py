"""管理操作审计日志 Repository。"""

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.knowledge import OperationLog


class OperationLogRepository:
    """封装 operation_logs 表访问；commit 由调用方管理。"""

    def __init__(self, session: AsyncSession):
        self.session = session

    async def add(self, log: OperationLog) -> OperationLog:
        """登记一条审计日志（commit 由调用方负责）。"""
        self.session.add(log)
        return log

    async def count_all(self) -> int:
        """统计审计日志总数。"""
        result = await self.session.execute(select(func.count()).select_from(OperationLog))
        return int(result.scalar_one())

    async def list_paginated(self, *, page: int = 1, page_size: int = 20) -> list[OperationLog]:
        """按日志主键倒序分页查询。"""
        result = await self.session.execute(
            select(OperationLog)
            .order_by(OperationLog.id.desc())
            .offset((page - 1) * page_size)
            .limit(page_size)
        )
        return list(result.scalars().all())
