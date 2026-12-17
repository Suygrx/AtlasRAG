"""add task management fields to document process tasks

Revision ID: 20260825_0008
Revises: 20260824_0007
Create Date: 2026-08-25
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "20260825_0008"
down_revision: str | None = "20260824_0007"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None



def upgrade() -> None:
    """为文档处理任务增加提交人、队列顺序与重新投递参数（幂等）。"""
    inspector = sa.inspect(op.get_bind())
    columns = {item["name"] for item in inspector.get_columns("document_process_tasks")}
    if "created_by" not in columns:
        op.add_column("document_process_tasks", sa.Column("created_by", sa.String(length=64), nullable=True, comment="任务提交人"))
    if "sort_order" not in columns:
        op.add_column(
            "document_process_tasks",
            sa.Column("sort_order", sa.Integer(), nullable=False, server_default=sa.text("0"), comment="任务队列顺序，数字越小越先执行"),
        )
    if "dispatch_kwargs" not in columns:
        op.add_column(
            "document_process_tasks",
            sa.Column("dispatch_kwargs", postgresql.JSONB(astext_type=sa.Text()), nullable=True, comment="重新投递 Celery 任务所需的参数"),
        )
    inspector = sa.inspect(op.get_bind())
    indexes = {item["name"] for item in inspector.get_indexes("document_process_tasks")}
    if "ix_document_process_tasks_sort" not in indexes:
        op.create_index("ix_document_process_tasks_sort", "document_process_tasks", ["status", "sort_order"])

def downgrade() -> None:
    """回滚：移除任务管理字段。"""
    op.drop_index("ix_document_process_tasks_sort", table_name="document_process_tasks")
    op.drop_column("document_process_tasks", "dispatch_kwargs")
    op.drop_column("document_process_tasks", "sort_order")
    op.drop_column("document_process_tasks", "created_by")
