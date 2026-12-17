"""add memory_store table (长期记忆 v3 / LangGraph BaseStore).

方案 B（docs/记忆系统-方案B-LangGraph-BaseStore全量迁移方案.md）阶段 1：
建 LangGraph 官方 Store 同构表——namespace（text[]）+ key + value(JSONB)。
与 `memory_entries` 并行存在、互不触碰：v3 是空表起跑（当前无用户，
无存量数据迁移），旧表在观察期后由 0034 drop。

向量不落 PG：D1 已定案沿用 Qdrant（memory_store_v3 collection，
与业务文档及 v2 集合物理隔离），PG 侧只存 vector_id 回指。

幂等设计（沿用 0031 约定：先 inspect 判断，已存在则直接返回），
可在已手工建表的库上安全重放。

Revision ID: 20261014_0033
Revises: 20261006_0032
Create Date: 2026-10-14
"""

from collections.abc import Sequence

import sqlalchemy as sa
from sqlalchemy import inspect

from alembic import op

revision: str = "20261014_0033"
down_revision: str | None = "20261006_0032"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None



_NS_SEP = "\x1f"


def upgrade() -> None:
    bind = op.get_bind()
    tables = set(inspect(bind).get_table_names())
    if "memory_store" in tables:
        return
    op.create_table(
        "memory_store",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column(
            "namespace",
            sa.dialects.postgresql.ARRAY(sa.Text()),
            nullable=False,
            comment="层级路径，如 {memories,<user_id>,<memory_type>}",
        ),
        sa.Column(
            "namespace_key",
            sa.Text(),
            nullable=False,
            comment="namespace 以 0x1F 拼接的扁平键（前缀检索用）",
        ),
        sa.Column("key", sa.Text(), nullable=False, comment="namespace 内唯一键（= memory_id）"),
        sa.Column(
            "value",
            sa.dialects.postgresql.JSONB(),
            nullable=False,
            comment="条目负载（content/importance/recurrence/...），官方 Store 的 value 语义",
        ),
        sa.Column(
            "vector_id",
            sa.String(length=64),
            nullable=True,
            comment="Qdrant point id；NULL=嵌入失败（fail-open 证据）",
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
        sa.UniqueConstraint("namespace_key", "key", name="uq_memory_store_ns_key"),
    )

    op.create_index(
        "ix_memory_store_ns_key_prefix",
        "memory_store",
        ["namespace_key"],
        postgresql_ops={"namespace_key": "text_pattern_ops"},
    )
    op.create_index("ix_memory_store_vector_id", "memory_store", ["vector_id"])


def downgrade() -> None:
    bind = op.get_bind()
    tables = set(inspect(bind).get_table_names())
    if "memory_store" not in tables:
        return
    op.drop_index("ix_memory_store_vector_id", table_name="memory_store")
    op.drop_index("ix_memory_store_ns_key_prefix", table_name="memory_store")
    op.drop_table("memory_store")
