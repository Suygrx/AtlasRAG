"""add memory_entries table (长期记忆 v2).

长期记忆 v2 重建（docs/memory-v2-rebuild-plan-20261006.md）：
新建类型化记忆表 memory_entries（semantic / episodic / procedural），
与旧三元组表 conversation_memories **并行存在**——旧链路在切换前保持服务，
本迁移只做加法，不触碰任何既有表，故对线上行为零影响。

幂等设计（沿用 0029 约定：先 inspect 判断，已存在则直接返回），
可在已手工建表的库上安全重放。

Revision ID: 20261006_0031
Revises: 20261002_0030
Create Date: 2026-10-06
"""

from collections.abc import Sequence

import sqlalchemy as sa
from sqlalchemy import inspect

from alembic import op

revision: str = "20261006_0031"
down_revision: str | None = "20261002_0030"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    bind = op.get_bind()
    tables = set(inspect(bind).get_table_names())
    if "memory_entries" in tables:
        return
    op.create_table(
        "memory_entries",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("memory_id", sa.String(length=80), nullable=False),
        sa.Column("user_id", sa.String(length=64), nullable=False),
        sa.Column("session_id", sa.String(length=80), nullable=True),
        sa.Column(
            "memory_type",
            sa.String(length=16),
            nullable=False,
            server_default="semantic",
            comment="semantic/episodic/procedural",
        ),
        sa.Column(
            "title",
            sa.String(length=128),
            nullable=False,
            comment="短标签，展示与归并主题",
        ),
        sa.Column(
            "content",
            sa.Text(),
            nullable=False,
            comment="自含完整陈述，嵌入与注入源",
        ),
        sa.Column(
            "details",
            sa.dialects.postgresql.JSONB(),
            nullable=False,
            server_default="{}",
            comment="类型专属结构（JSONB）",
        ),
        sa.Column(
            "occurred_at",
            sa.DateTime(timezone=True),
            nullable=True,
            comment="事件发生时间（情节记忆专用；无法消解为 NULL）",
        ),
        sa.Column(
            "importance",
            sa.Float(),
            nullable=False,
            server_default="0.5",
        ),
        sa.Column(
            "confidence",
            sa.Float(),
            nullable=False,
            server_default="0.7",
        ),
        sa.Column(
            "recurrence_count",
            sa.Integer(),
            nullable=False,
            server_default="1",
            comment="跨会话复现次数（程序记忆准入 >=2）",
        ),
        sa.Column(
            "status",
            sa.String(length=16),
            nullable=False,
            server_default="active",
            comment="active/stale/superseded",
        ),
        sa.Column(
            "superseded_by",
            sa.String(length=80),
            nullable=True,
            comment="被哪条记忆替代（可回指）",
        ),
        sa.Column(
            "source",
            sa.String(length=64),
            nullable=False,
            server_default="llm",
        ),
        sa.Column("vector_id", sa.String(length=64), nullable=True, comment="Qdrant point id"),
        sa.Column(
            "last_active_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.Column(
            "access_count",
            sa.Integer(),
            nullable=False,
            server_default="0",
            comment="该记忆被检索/激活的次数，用于热度加权",
        ),
        sa.Column(
            "expires_at",
            sa.DateTime(timezone=True),
            nullable=True,
            comment="记忆过期时间（TTL），为空表示不自动过期",
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.UniqueConstraint("memory_id", name="uq_memory_entries_memory_id"),
    )
    op.create_index("ix_memory_entries_user_id", "memory_entries", ["user_id"])
    op.create_index("ix_memory_entries_session_id", "memory_entries", ["session_id"])
    op.create_index(
        "ix_memory_entries_user_type_status",
        "memory_entries",
        ["user_id", "memory_type", "status"],
    )
    op.create_index(
        "ix_memory_entries_user_status",
        "memory_entries",
        ["user_id", "status"],
    )


def downgrade() -> None:
    bind = op.get_bind()
    tables = set(inspect(bind).get_table_names())
    if "memory_entries" not in tables:
        return
    op.drop_index("ix_memory_entries_user_status", table_name="memory_entries")
    op.drop_index("ix_memory_entries_user_type_status", table_name="memory_entries")
    op.drop_index("ix_memory_entries_session_id", table_name="memory_entries")
    op.drop_index("ix_memory_entries_user_id", table_name="memory_entries")
    op.drop_table("memory_entries")
