"""平台访问统计事件 Repository。"""

from datetime import date

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.user import PlatformMetricEvent


class MetricEventRepository:
    """封装 platform_metric_events 表访问。"""

    def __init__(self, session: AsyncSession):
        self.session = session

    async def count_by_type_and_date(self, event_type: str, event_date: date) -> int:
        """统计指定类型在指定日期的事件数。"""
        result = await self.session.execute(
            select(func.count()).select_from(PlatformMetricEvent).where(
                PlatformMetricEvent.event_type == event_type,
                PlatformMetricEvent.event_date == event_date,
            )
        )
        return int(result.scalar_one())

    async def add(self, event: PlatformMetricEvent) -> PlatformMetricEvent:
        """登记一次统计事件（commit 由调用方负责）。"""
        self.session.add(event)
        return event
