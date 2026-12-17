"""add dispatched_at to evaluation_runs.

评估运行纳入串行调度循环（_dispatch_next_queued_task）后，queued 行在
被调度器实际投递前会长时间停留在 PG（排在长任务后面属于合法等待）。
dispatched_at 记录调度器真正 apply_async 的时刻，reconcile 以它区分
「排队等待（不判失败）」与「已投递但消息丢失（超时判定失败）」，
修复"排在管线积压后面的评估运行被 30 分钟兜底误杀"的问题。
幂等设计，可在已手工加列的库上安全重放。

Revision ID: 20260918_0028
Revises: 20260918_0027
Create Date: 2026-09-18
"""

from collections.abc import Sequence

import sqlalchemy as sa
from sqlalchemy import inspect

from alembic import op

revision: str = "20260918_0028"
down_revision: str | None = "20260918_0027"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    bind = op.get_bind()
    columns = {col["name"] for col in inspect(bind).get_columns("evaluation_runs")}
    if "dispatched_at" not in columns:
        op.add_column(
            "evaluation_runs",
            sa.Column(
                "dispatched_at",
                sa.DateTime(timezone=True),
                nullable=True,
                comment="调度循环实际投递时间；None 表示仍在排队等待调度器",
            ),
        )


def downgrade() -> None:
    bind = op.get_bind()
    columns = {col["name"] for col in inspect(bind).get_columns("evaluation_runs")}
    if "dispatched_at" in columns:
        op.drop_column("evaluation_runs", "dispatched_at")
