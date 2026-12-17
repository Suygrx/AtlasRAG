"""知识库实现注册与实例创建工厂。"""

from app.knowledge.base import KBNotFoundError, KnowledgeBase


class KnowledgeBaseFactory:
    """维护受支持实现类型，禁止调用方直接拼接实现类。"""

    _kb_types: dict[str, type[KnowledgeBase]] = {}

    @classmethod
    def register(cls, kb_class: type[KnowledgeBase]) -> type[KnowledgeBase]:
        """注册一个具有唯一 `kb_type` 的知识库实现。"""
        if not isinstance(kb_class, type) or not issubclass(kb_class, KnowledgeBase):
            raise ValueError("知识库实现必须继承 KnowledgeBase")
        if not kb_class.kb_type:
            raise ValueError("知识库实现必须声明 kb_type")
        cls._kb_types[kb_class.kb_type] = kb_class
        return kb_class

    @classmethod
    def create(cls, kb_type: str, **kwargs) -> KnowledgeBase:
        """创建指定类型实例，未知类型返回明确领域异常。"""
        kb_class = cls._kb_types.get(kb_type)
        if kb_class is None:
            raise KBNotFoundError(f"不支持的知识库类型: {kb_type}")
        return kb_class(**kwargs)

    @classmethod
    def get_kb_class(cls, kb_type: str) -> type[KnowledgeBase]:
        """获取指定类型的实现类。"""
        kb_class = cls._kb_types.get(kb_type)
        if kb_class is None:
            raise KBNotFoundError(f"不支持的知识库类型: {kb_type}")
        return kb_class

    @classmethod
    def is_type_supported(cls, kb_type: str) -> bool:
        """判断实现类型是否已注册。"""
        return kb_type in cls._kb_types

    @classmethod
    def get_available_types(cls) -> dict[str, dict]:
        """返回可供管理端展示的实现类型元数据。"""
        return {
            kb_type: {
                "name": kb_class.name,
                "description": kb_class.description,
                "requires_embedding_model": kb_class.requires_embedding_model,
                "supports_documents": kb_class.supports_documents,
                "create_params": kb_class.get_create_params_config(),
            }
            for kb_type, kb_class in cls._kb_types.items()
        }
