"""add user_memory_profiles table.

用户长期画像（docs/memory-profile-daily-merge-plan-20261002.md）：
从过门控三元组蒸馏的常驻画像文档，一用户一份（user_id 唯一）。
三元组库（conversation_memories）仍是事实源，本表只是蒸馏表示——
画像损坏可随时从事实源重建。stale_facts 保存时间戳裁决下架的事实，
仅设置页展示，不注入 prompt。
幂等设计，可在已手工建表的库上安全重放。

Revision ID: 20261002_0029
Revises: 20260918_0028
Create Date: 2026-10-02
"""

from collections.abc import Sequence

import sqlalchemy as sa
from sqlalchemy import inspect

from alembic import op

revision: str = "20261002_0029"
down_revision: str | None = "20260918_0028"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    bind = op.get_bind()
    tables = set(inspect(bind).get_table_names())
    if "user_memory_profiles" in tables:
        return
    op.create_table(
        "user_memory_profiles",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column(
            "user_id",
            sa.String(length=64),
            nullable=False,
            comment="JWT 声明的用户标识",
        ),
        sa.Column(
            "profile_md",
            sa.Text(),
            nullable=False,
            server_default="",
            comment="画像正文（Markdown 分节）",
        ),
        sa.Column(
            "stale_facts",
            sa.dialects.postgresql.JSONB(),
            nullable=False,
            server_default="[]",
            comment="时间戳裁决下架的事实清单",
        ),
        sa.Column(
            "version",
            sa.Integer(),
            nullable=False,
            server_default="0",
            comment="成功归并次数",
        ),
        sa.Column(
            "source_memory_count",
            sa.Integer(),
            nullable=False,
            server_default="0",
            comment="归并时三元组条数",
        ),
        sa.Column(
            "last_merged_at",
            sa.DateTime(timezone=True),
            nullable=True,
            comment="最近一次成功归并时间",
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
        sa.UniqueConstraint("user_id", name="uq_profiles_user_id"),
    )
    op.create_index(
        "ix_user_memory_profiles_user_id",
        "user_memory_profiles",
        ["user_id"],
    )


def downgrade() -> None:
    bind = op.get_bind()
    tables = set(inspect(bind).get_table_names())
    if "user_memory_profiles" in tables:
        op.drop_index("ix_user_memory_profiles_user_id", table_name="user_memory_profiles")
        op.drop_table("user_memory_profiles")
