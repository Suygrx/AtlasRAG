"""add evaluation task tracking fields

Revision ID: 20260825_0009
Revises: 20260825_0008
Create Date: 2026-08-25
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "20260825_0009"
down_revision: str | None = "20260825_0008"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None



def upgrade() -> None:
    """评估运行增加 Celery 任务追踪字段，并把历史 pending 状态归一为 queued（幂等）。"""
    inspector = sa.inspect(op.get_bind())
    columns = {item["name"] for item in inspector.get_columns("evaluation_runs")}
    if "celery_task_id" not in columns:
        op.add_column("evaluation_runs", sa.Column("celery_task_id", sa.String(length=255), nullable=True, comment="评估任务 Celery 任务 ID，用于取消与兜底回收"))
    if "error_message" not in columns:
        op.add_column("evaluation_runs", sa.Column("error_message", sa.Text(), nullable=True, comment="评估失败原因"))
    op.execute("UPDATE evaluation_runs SET status = 'queued' WHERE status = 'pending'")

def downgrade() -> None:
    """回滚：删除评估任务追踪字段，并把 queued 恢复为 pending。"""
    op.execute("UPDATE evaluation_runs SET status = 'pending' WHERE status = 'queued'")
    op.drop_column("evaluation_runs", "error_message")
    op.drop_column("evaluation_runs", "celery_task_id")
