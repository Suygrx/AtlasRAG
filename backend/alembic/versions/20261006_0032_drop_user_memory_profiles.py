"""drop user_memory_profiles table.

用户长期画像（蒸馏画像）功能下线：长期记忆只保留事实源，不再做「按主题聚类、
常驻注入」的二次蒸馏表示。20261002_0029 建的表由此迁移回收。

本迁移是**纯回收**：模型侧的 `UserMemoryProfile`、仓储画像方法、两个服务的画像读写、
门面 `profile_block`/`merge_profile`、Celery 归并任务、`PROFILE_MERGE` 提示词、
`FINAL_ANSWER` 的画像资料块、`AgentContext.profile` 与 5 项 `memory_profile_*` 配置
已在本轮一并移除（见设计文档 §12 的作废标注）。

保留 `user_memory_preferences`（记忆注入开关，与画像无关）。
幂等设计：表不存在时直接返回，可在已手工删表的库上安全重放。

Revision ID: 20261006_0032
Revises: 20261006_0031
Create Date: 2026-10-06
"""

from collections.abc import Sequence

import sqlalchemy as sa
from sqlalchemy import inspect

from alembic import op

revision: str = "20261006_0032"
down_revision: str | None = "20261006_0031"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    bind = op.get_bind()
    tables = set(inspect(bind).get_table_names())
    if "user_memory_profiles" not in tables:
        return
    op.drop_index("ix_user_memory_profiles_user_id", table_name="user_memory_profiles")
    op.drop_table("user_memory_profiles")


def downgrade() -> None:
    """回滚：按 20261002_0029 的原始定义重建表（不恢复已删除的画像数据）。"""
    bind = op.get_bind()
    tables = set(inspect(bind).get_table_names())
    if "user_memory_profiles" in tables:
        return
    op.create_table(
        "user_memory_profiles",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("user_id", sa.String(length=64), nullable=False, comment="JWT 声明的用户标识"),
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
        sa.Column("version", sa.Integer(), nullable=False, server_default="0", comment="成功归并次数"),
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
    op.create_index("ix_user_memory_profiles_user_id", "user_memory_profiles", ["user_id"])
