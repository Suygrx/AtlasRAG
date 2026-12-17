"""专业词典 Repository。"""

from sqlalchemy import func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.knowledge import Dictionary


class DictionaryRepository:
    """封装 dictionaries 表访问；commit 由调用方管理。"""

    def __init__(self, session: AsyncSession):
        self.session = session

    async def list_active(
        self,
        *,
        dict_type: str | None = None,
        keyword: str | None = None,
        page: int = 1,
        page_size: int = 20,
    ) -> tuple[list[Dictionary], int]:
        """分页查询启用中的词条，可按类型与关键词（term/normalized_term 模糊）筛选。"""
        stmt = select(Dictionary).where(Dictionary.is_active.is_(True))
        count_stmt = select(func.count()).select_from(Dictionary).where(Dictionary.is_active.is_(True))
        if dict_type:
            stmt = stmt.where(Dictionary.dict_type == dict_type)
            count_stmt = count_stmt.where(Dictionary.dict_type == dict_type)
        if keyword:
            like = f"%{keyword}%"
            condition = or_(Dictionary.term.ilike(like), Dictionary.normalized_term.ilike(like))
            stmt = stmt.where(condition)
            count_stmt = count_stmt.where(condition)
        total_result = await self.session.execute(count_stmt)
        rows_result = await self.session.execute(
            stmt.order_by(Dictionary.dict_type, Dictionary.normalized_term)
            .offset((page - 1) * page_size)
            .limit(page_size)
        )
        return list(rows_result.scalars().all()), int(total_result.scalar_one())

    async def get_latest(self, dictionary_id: str) -> Dictionary | None:
        """按 dictionary_id 取版本号最高的词条。"""
        result = await self.session.execute(
            select(Dictionary)
            .where(Dictionary.dictionary_id == dictionary_id)
            .order_by(Dictionary.version.desc())
            .limit(1)
        )
        return result.scalar_one_or_none()

    async def list_all(self) -> list[Dictionary]:
        """返回全部词条（含停用），供版本组在应用层过滤。"""
        result = await self.session.execute(select(Dictionary).order_by(Dictionary.version.desc()))
        return list(result.scalars().all())

    async def add(self, row: Dictionary) -> Dictionary:
        """登记词条（flush 以获得主键，commit 由调用方负责）。"""
        self.session.add(row)
        await self.session.flush()
        return row
