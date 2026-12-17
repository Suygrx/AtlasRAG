"""add retrieval context for chunks

Revision ID: 20260827_0010
Revises: 20260825_0009
Create Date: 2026-08-27
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "20260827_0010"
down_revision: str | None = "20260825_0009"
branch_labels: str | Sequence[str] = None
depends_on: str | Sequence[str] = None



def upgrade() -> None:
    """为上下文检索分块策略保存 LLM 生成的背景说明（幂等）。"""
    inspector = sa.inspect(op.get_bind())
    columns = {item["name"] for item in inspector.get_columns("knowledge_chunks")}
    if "retrieval_context" not in columns:
        op.add_column(
            "knowledge_chunks",
            sa.Column("retrieval_context", sa.Text(), nullable=True, comment="上下文检索策略生成的文档背景说明；仅用于索引，不替代原文 content"),
        )

def downgrade() -> None:
    """回滚上下文检索字段。"""
    op.drop_column("knowledge_chunks", "retrieval_context")
