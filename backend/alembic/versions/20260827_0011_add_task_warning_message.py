"""add warning message for document process tasks

Revision ID: 20260827_0011
Revises: 20260827_0010
Create Date: 2026-08-27
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "20260827_0011"
down_revision: str | None = "20260827_0010"
branch_labels: str | Sequence[str] = None
depends_on: str | Sequence[str] = None



def upgrade() -> None:
    """任务成功但有降级/警告时记录提示（幂等）。"""
    inspector = sa.inspect(op.get_bind())
    columns = {item["name"] for item in inspector.get_columns("document_process_tasks")}
    if "warning_message" not in columns:
        op.add_column("document_process_tasks", sa.Column("warning_message", sa.Text(), nullable=True, comment="任务成功但存在降级/警告时的提示（如关键词索引不可用）"))

def downgrade() -> None:
    """回滚任务警告字段。"""
    op.drop_column("document_process_tasks", "warning_message")
