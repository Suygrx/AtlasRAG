"""add chunk inherited title and year

Revision ID: 20260820_0004
Revises: 20260820_0003
Create Date: 2026-08-20
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "20260820_0004"
down_revision: str | None = "20260820_0003"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """补齐 chunk 继承文档题名与年份的字段。"""
    inspector = sa.inspect(op.get_bind())
    columns = {column["name"] for column in inspector.get_columns("knowledge_chunks")}
    if "title" not in columns:
        op.add_column(
            "knowledge_chunks",
            sa.Column("title", sa.String(length=512), nullable=True, comment="继承自文档的题名，用于列表与检索展示"),
        )
    if "year" not in columns:
        op.add_column("knowledge_chunks", sa.Column("year", sa.Integer(), nullable=True))
        op.create_index("ix_knowledge_chunks_year", "knowledge_chunks", ["year"])


def downgrade() -> None:
    """删除阶段 4 新增的 chunk 继承字段。"""
    inspector = sa.inspect(op.get_bind())
    columns = {column["name"] for column in inspector.get_columns("knowledge_chunks")}
    indexes = {index["name"] for index in inspector.get_indexes("knowledge_chunks")}
    if "year" in indexes:
        op.drop_index("ix_knowledge_chunks_year", table_name="knowledge_chunks")
    if "year" in columns:
        op.drop_column("knowledge_chunks", "year")
    if "title" in columns:
        op.drop_column("knowledge_chunks", "title")
