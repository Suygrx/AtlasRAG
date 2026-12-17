"""知识库核心管理器。

管理器根据 PostgreSQL 中的知识库记录选择存储实现，不缓存业务元数据；缓存仅用于复用
无状态的存储客户端实例。
"""

from sqlalchemy.ext.asyncio import AsyncSession

from app.knowledge.base import KBNotFoundError, KnowledgeBase
from app.knowledge.factory import KnowledgeBaseFactory
from app.models.knowledge import KnowledgeBase as KnowledgeBaseModel
from app.repositories.knowledge import KnowledgeBaseRepository


class KnowledgeBaseManager:
    """协调知识库权威记录与派生存储生命周期。"""

    def __init__(
        self,
        session: AsyncSession,
        *,
        default_kb_type: str = "qdrant",
        instances: dict[str, KnowledgeBase] | None = None,
    ):
        self.session = session
        self.repo = KnowledgeBaseRepository(session)
        self.default_kb_type = default_kb_type
        self._instances = dict(instances or {})

    def get_or_create_instance(self, kb_type: str | None = None) -> KnowledgeBase:
        """获取可复用的存储实现实例。"""
        normalized_type = kb_type or self.default_kb_type
        if normalized_type not in self._instances:
            self._instances[normalized_type] = KnowledgeBaseFactory.create(normalized_type)
        return self._instances[normalized_type]

    async def get_for_database(self, kb_id: str) -> KnowledgeBase:
        """获取数据库对应的存储实现，不存在时抛领域异常。"""
        kb = await self.repo.get_by_kb_id(kb_id)
        if kb is None:
            raise KBNotFoundError(f"知识库不存在: {kb_id}")
        return self.get_or_create_instance(_kb_type(kb))

    async def initialize_database_storage(self, kb: KnowledgeBaseModel) -> dict[str, str]:
        """为新建知识库初始化派生存储。"""
        return await self.get_or_create_instance(_kb_type(kb)).initialize_storage(kb.kb_id)

    async def delete_database_storage(self, kb: KnowledgeBaseModel) -> None:
        """删除知识库对应的派生存储。"""
        await self.get_or_create_instance(_kb_type(kb)).delete_storage(kb.kb_id)


def _kb_type(kb: KnowledgeBaseModel) -> str:
    """从扩展配置读取实现类型，兼容第三阶段前的历史记录。"""
    params = kb.additional_params or {}
    return str(params.get("kb_type") or "qdrant")
