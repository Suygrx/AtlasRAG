"""add chunk topics

Revision ID: 20260820_0005
Revises: 20260820_0004
Create Date: 2026-08-20
"""

from collections.abc import Sequence

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

revision: str = "20260820_0005"
down_revision: str | None = "20260820_0004"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """补齐阶段 5 chunk 级语义标注所需的 topics 字段。"""
    inspector = sa.inspect(op.get_bind())
    columns = {column["name"] for column in inspector.get_columns("knowledge_chunks")}
    if "topics" not in columns:
        op.add_column(
            "knowledge_chunks",
            sa.Column("topics", postgresql.JSONB(), nullable=True, comment="chunk 级主题建议，来源与审核状态见 metadata_provenance"),
        )


def downgrade() -> None:
    """回滚阶段 5 新增的 chunk topics 字段。"""
    inspector = sa.inspect(op.get_bind())
    columns = {column["name"] for column in inspector.get_columns("knowledge_chunks")}
    if "topics" in columns:
        op.drop_column("knowledge_chunks", "topics")
