"""add heading source line

Revision ID: 20260820_0003
Revises: 20260817_0002
Create Date: 2026-08-20
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "20260820_0003"
down_revision: str | None = "20260817_0002"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """为已执行 0002 的历史库补齐标题源行号。"""
    inspector = sa.inspect(op.get_bind())
    columns = {column["name"] for column in inspector.get_columns("heading_schemas")}
    if "line_number" not in columns:
        op.add_column(
            "heading_schemas",
            sa.Column("line_number", sa.Integer(), nullable=True, comment="raw Markdown 中的 1 起始行号，用于标题修复重放"),
        )


def downgrade() -> None:
    """删除标题源行号；标题修复将退化为不可重放状态。"""
    inspector = sa.inspect(op.get_bind())
    columns = {column["name"] for column in inspector.get_columns("heading_schemas")}
    if "line_number" in columns:
        op.drop_column("heading_schemas", "line_number")
