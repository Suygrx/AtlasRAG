"""add parent-child chunk contexts

Revision ID: 20260824_0007
Revises: 20260823_0006
Create Date: 2026-08-24
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "20260824_0007"
down_revision: str | None = "20260823_0006"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None



def upgrade() -> None:
    """创建父上下文表，并为子 chunk 增加回查外键（幂等）。"""
    inspector = sa.inspect(op.get_bind())

    if not inspector.has_table("knowledge_chunk_contexts"):
        op.create_table(
            "knowledge_chunk_contexts",
            sa.Column("id", sa.Integer(), primary_key=True),
            sa.Column("context_id", sa.String(length=128), nullable=False, comment="父上下文 ID"),
            sa.Column(
                "document_id",
                sa.String(length=80),
                sa.ForeignKey("documents.document_id", ondelete="CASCADE"),
                nullable=False,
            ),
            sa.Column(
                "kb_id",
                sa.String(length=80),
                sa.ForeignKey("knowledge_bases.kb_id", ondelete="CASCADE"),
                nullable=False,
            ),
            sa.Column("context_index", sa.Integer(), nullable=False),
            sa.Column("content", sa.Text(), nullable=False),
            sa.Column("content_length", sa.Integer(), nullable=False),
            sa.Column("title_path", postgresql.JSONB(), nullable=True),
            sa.Column("section_title", sa.String(length=512), nullable=True),
            sa.Column("page_start", sa.Integer(), nullable=True),
            sa.Column("page_end", sa.Integer(), nullable=True),
            sa.Column("page_numbers", postgresql.JSONB(), nullable=True),
            sa.Column("char_start", sa.Integer(), nullable=True),
            sa.Column("char_end", sa.Integer(), nullable=True),
            sa.Column("source_file", sa.String(length=512), nullable=True),
            sa.Column("chunk_preset_id", sa.String(length=64), nullable=True),
            sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
            sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
            sa.UniqueConstraint("context_id", name="uq_knowledge_chunk_contexts_context_id"),
            sa.UniqueConstraint("document_id", "context_index", name="uq_knowledge_chunk_contexts_document_index"),
        )

    inspector = sa.inspect(op.get_bind())
    context_indexes = {item["name"] for item in inspector.get_indexes("knowledge_chunk_contexts")}
    if "ix_knowledge_chunk_contexts_document" not in context_indexes:
        op.create_index(
            "ix_knowledge_chunk_contexts_document",
            "knowledge_chunk_contexts",
            ["document_id", "context_index"],
        )
    if "ix_knowledge_chunk_contexts_kb_id" not in context_indexes:
        op.create_index("ix_knowledge_chunk_contexts_kb_id", "knowledge_chunk_contexts", ["kb_id"])

    inspector = sa.inspect(op.get_bind())
    chunk_columns = {item["name"] for item in inspector.get_columns("knowledge_chunks")}
    if "context_id" not in chunk_columns:
        op.add_column(
            "knowledge_chunks",
            sa.Column(
                "context_id",
                sa.String(length=128),
                sa.ForeignKey("knowledge_chunk_contexts.context_id", ondelete="SET NULL"),
                nullable=True,
                comment="父子分块命中的父上下文；普通分块为空",
            ),
        )
    inspector = sa.inspect(op.get_bind())
    chunk_indexes = {item["name"] for item in inspector.get_indexes("knowledge_chunks")}
    if "ix_knowledge_chunks_context_id" not in chunk_indexes:
        op.create_index("ix_knowledge_chunks_context_id", "knowledge_chunks", ["context_id"])

def downgrade() -> None:
    """回滚父子分块上下文结构。"""
    op.drop_index("ix_knowledge_chunks_context_id", table_name="knowledge_chunks")
    op.drop_column("knowledge_chunks", "context_id")
    op.drop_index("ix_knowledge_chunk_contexts_kb_id", table_name="knowledge_chunk_contexts")
    op.drop_index("ix_knowledge_chunk_contexts_document", table_name="knowledge_chunk_contexts")
    op.drop_table("knowledge_chunk_contexts")
