"""add mindmap columns to knowledge_bases.

mindmap / mindmap_file_ids 两列此前仅存在于模型声明，无任何迁移负责创建
（曾在标注流水线运行时因缺列导致 _resolve_kbs 崩溃，当时以手工 ALTER TABLE
临时补救）。本迁移把这两列纳入版本控制，幂等设计，可在已手工补列的库上安全重放。

Revision ID: 20260911_0025
Revises: 20260911_0024
Create Date: 2026-09-11
"""

from collections.abc import Sequence

import sqlalchemy as sa
from sqlalchemy import inspect
from sqlalchemy.dialects.postgresql import JSONB

from alembic import op

revision: str = "20260911_0025"
down_revision: str | None = "20260911_0024"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    bind = op.get_bind()
    cols = {col["name"] for col in inspect(bind).get_columns("knowledge_bases")}
    if "mindmap" not in cols:
        op.add_column("knowledge_bases", sa.Column("mindmap", JSONB(), nullable=True))
    if "mindmap_file_ids" not in cols:
        op.add_column("knowledge_bases", sa.Column("mindmap_file_ids", JSONB(), nullable=True))


def downgrade() -> None:
    bind = op.get_bind()
    cols = {col["name"] for col in inspect(bind).get_columns("knowledge_bases")}
    if "mindmap_file_ids" in cols:
        op.drop_column("knowledge_bases", "mindmap_file_ids")
    if "mindmap" in cols:
        op.drop_column("knowledge_bases", "mindmap")
