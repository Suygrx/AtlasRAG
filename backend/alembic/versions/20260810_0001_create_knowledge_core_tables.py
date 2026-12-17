"""create knowledge core tables

Revision ID: 20260810_0001
Revises:
Create Date: 2026-08-10
"""

from collections.abc import Sequence

from alembic import op

from app.models.knowledge import (
    Document,
    DocumentProcessTask,
    KnowledgeBase,
    KnowledgeChunk,
    KnowledgeChunkContext,
    KnowledgeFile,
    MetadataChangeLog,
    ReviewTask,
)

revision: str = "20260810_0001"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

TABLES = [
    KnowledgeBase.__table__,
    KnowledgeFile.__table__,
    Document.__table__,
    DocumentProcessTask.__table__,
    KnowledgeChunkContext.__table__,
    KnowledgeChunk.__table__,
    ReviewTask.__table__,
    MetadataChangeLog.__table__,
]


def upgrade() -> None:
    """创建知识库第一阶段核心表。

    初始迁移没有历史数据搬迁，锁表风险仅来自新建表与索引。
    """
    bind = op.get_bind()
    for table in TABLES:
        table.create(bind=bind, checkfirst=True)


def downgrade() -> None:
    """删除知识库第一阶段核心表；会清除已入库知识库元数据。"""
    bind = op.get_bind()
    for table in reversed(TABLES):
        table.drop(bind=bind, checkfirst=True)
