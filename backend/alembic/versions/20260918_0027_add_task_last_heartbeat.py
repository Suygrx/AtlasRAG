"""add last_heartbeat_at to document_process_tasks.

任务执行心跳：worker 在执行里程碑（MinerU 轮询、分块落库、索引/图谱
抽取批次）周期性刷新该字段，超时兜底改为按心跳判定任务是否真正卡死，
修复"合法长耗时任务被 started_at 固定 1 小时窗口误判为 failed"的隐患。
幂等设计，可在已手工加列的库上安全重放。

Revision ID: 20260918_0027
Revises: 20260912_0026
Create Date: 2026-09-18
"""

from collections.abc import Sequence

import sqlalchemy as sa
from sqlalchemy import inspect

from alembic import op

revision: str = "20260918_0027"
down_revision: str | None = "20260912_0026"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    bind = op.get_bind()
    columns = {col["name"] for col in inspect(bind).get_columns("document_process_tasks")}
    if "last_heartbeat_at" not in columns:
        op.add_column(
            "document_process_tasks",
            sa.Column(
                "last_heartbeat_at",
                sa.DateTime(timezone=True),
                nullable=True,
                comment="任务执行心跳时间，执行里程碑周期性刷新",
            ),
        )


def downgrade() -> None:
    bind = op.get_bind()
    columns = {col["name"] for col in inspect(bind).get_columns("document_process_tasks")}
    if "last_heartbeat_at" in columns:
        op.drop_column("document_process_tasks", "last_heartbeat_at")
