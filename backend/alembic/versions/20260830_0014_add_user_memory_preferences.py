"""add user memory preferences table

Revision ID: 20260830_0014
Revises: 20260830_0013
Create Date: 2026-08-30
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "20260830_0014"
down_revision: str | None = "20260830_0013"
branch_labels: str | Sequence[str] = None
depends_on: str | Sequence[str] = None


def upgrade() -> None:
    """用户记忆偏好/开关表：控制长期记忆写入、注入与可见性。"""
    op.create_table(
        "user_memory_preferences",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("user_id", sa.String(length=64), nullable=False),
        sa.Column("memory_enabled", sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column("store_preferences", sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column("inject_memories", sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.UniqueConstraint("user_id", name="uq_memory_prefs_user_id"),
        sa.Index("ix_memory_prefs_user_id", "user_id"),
    )


def downgrade() -> None:
    """回滚用户记忆偏好表。"""
    op.drop_table("user_memory_preferences")
