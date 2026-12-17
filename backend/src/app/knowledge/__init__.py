"""知识库核心抽象、工厂与具体存储实现。"""

from app.knowledge.factory import KnowledgeBaseFactory
from app.knowledge.implementations.qdrant import QdrantKnowledgeBase

__all__ = ["KnowledgeBaseFactory", "QdrantKnowledgeBase"]
