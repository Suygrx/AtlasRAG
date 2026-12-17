"""知识库核心抽象与统一异常。"""

import re
from abc import ABC, abstractmethod
from typing import Any


class KnowledgeBaseError(Exception):
    """知识库核心层统一异常。"""


class KBNotFoundError(KnowledgeBaseError):
    """知识库或实现类型不存在。"""


class KBOperationError(KnowledgeBaseError):
    """知识库存储操作失败。"""


class KnowledgeBase(ABC):
    """定义知识库存储实现必须提供的生命周期能力。"""

    kb_type = ""
    name = ""
    description = ""
    requires_embedding_model = True
    supports_documents = True

    @classmethod
    def get_create_params_config(cls) -> dict[str, Any]:
        """返回创建该类型知识库时的额外参数声明。"""
        return {"options": []}

    @staticmethod
    def _safe_kb_id(kb_id: str) -> str:
        """限制外部标识可用字符，避免其逃逸为任意索引名称。"""
        normalized = str(kb_id or "").strip().lower()
        if not normalized or not re.fullmatch(r"[a-z0-9_-]+", normalized):
            raise ValueError("kb_id 只能包含小写字母、数字、下划线和连字符")
        return normalized

    @classmethod
    def vector_collection_name(cls, kb_id: str) -> str:
        """生成每知识库独立的 Qdrant collection 名称。"""
        return f"kb_{cls._safe_kb_id(kb_id)}"

    @classmethod
    def keyword_index_name(cls, kb_id: str) -> str:
        """返回共享 Elasticsearch index；知识库隔离依赖强制 kb_id 过滤。"""
        cls._safe_kb_id(kb_id)
        return "atlasrag_chunks"

    @abstractmethod
    async def initialize_storage(self, kb_id: str) -> dict[str, str]:
        """幂等创建该知识库使用的派生存储。"""

    @abstractmethod
    async def delete_storage(self, kb_id: str) -> None:
        """幂等删除该知识库使用的派生存储。"""
