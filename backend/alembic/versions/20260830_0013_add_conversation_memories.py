"""add conversation memories table

Revision ID: 20260830_0013
Revises: 20260830_0012
Create Date: 2026-08-30
"""

from collections.abc import Sequence

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB

from alembic import op

revision: str = "20260830_0013"
down_revision: str | None = "20260830_0012"
branch_labels: str | Sequence[str] = None
depends_on: str | Sequence[str] = None


def upgrade() -> None:
    """跨会话长期记忆表：用户-实体-偏好 三元组。"""
    op.create_table(
        "conversation_memories",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("memory_id", sa.String(length=80), nullable=False),
        sa.Column("user_id", sa.String(length=64), nullable=False),
        sa.Column("session_id", sa.String(length=80), nullable=True),
        sa.Column("entity", sa.String(length=128), nullable=False),
        sa.Column("preference", sa.Text(), nullable=False),
        sa.Column("memory_type", sa.String(length=24), nullable=False, server_default="semantic"),
        sa.Column("importance", sa.Float(), nullable=False, server_default="0.5"),
        sa.Column("confidence", sa.Float(), nullable=False, server_default="0.7"),
        sa.Column("source", sa.String(length=64), nullable=False, server_default="llm"),
        sa.Column("vector_id", sa.String(length=64), nullable=True),
        sa.Column("last_active_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.UniqueConstraint("memory_id", name="uq_memories_memory_id"),
        sa.Index("ix_memories_user_entity", "user_id", "entity"),
    )


def downgrade() -> None:
    """回滚长期记忆表。"""
    op.drop_table("conversation_memories")
