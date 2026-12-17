"""可视化图谱配置 Repository。"""

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.knowledge import VisualizationGraphConfig


class VisualizationGraphRepository:
    """封装 visualization_graph_configs 表访问；commit 由调用方管理。"""

    def __init__(self, session: AsyncSession):
        self.session = session

    async def list_all(self) -> list[VisualizationGraphConfig]:
        """返回全部配置，按角色与排序号升序。"""
        result = await self.session.execute(
            select(VisualizationGraphConfig).order_by(
                VisualizationGraphConfig.role.asc(),
                VisualizationGraphConfig.sort_order.asc(),
            )
        )
        return list(result.scalars().all())

    async def replace_for_role(self, role: str, kb_ids: list[str]) -> None:
        """整体替换某角色的配置：先删除旧配置，再按传入顺序写入（sort_order 即列表下标）。"""
        await self.session.execute(delete(VisualizationGraphConfig).where(VisualizationGraphConfig.role == role))
        for index, kb_id in enumerate(kb_ids):
            self.session.add(
                VisualizationGraphConfig(role=role, kb_id=kb_id, sort_order=index, enabled=True)
            )
