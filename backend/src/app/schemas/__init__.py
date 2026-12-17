"""Schema 统一导出。"""

from app.schemas.knowledge import (
    KnowledgeBaseCreate,
    KnowledgeBaseListOut,
    KnowledgeBaseOut,
    KnowledgeBaseUpdate,
    QueryParamsUpdate,
    SampleQuestionsUpdate,
)

__all__ = [
    "KnowledgeBaseCreate",
    "KnowledgeBaseListOut",
    "KnowledgeBaseOut",
    "KnowledgeBaseUpdate",
    "QueryParamsUpdate",
    "SampleQuestionsUpdate",
]
