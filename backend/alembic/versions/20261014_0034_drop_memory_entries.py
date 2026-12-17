"""drop memory_entries table (长期记忆 v3 接管，旧表退役).

方案 B（docs/记忆系统-方案B-*.md）阶段 4：观察期满、`memory_v3_mode=active`
后退役旧存储。当前无用户，正常情况下表内行数为 0。

**行数守卫**：若表存在且 `memory_entries` 内仍有行，本迁移直接抛错拒绝执行
——说明有存量数据未处置（例如曾以 v2 shadow/active 写入过），必须先人工核对
（`scripts/compare_memory_v2_shadow.py` 取证 + 确认可弃）再重放。这是刻意的
fail-closed：drop 是不可逆操作，宁可挡迁移也不能静默丢数据。

幂等设计（沿用 0031 约定）：表不存在时直接返回，可安全重放。

Revision ID: 20261014_0034
Revises: 20261014_0033
Create Date: 2026-10-14
"""

from collections.abc import Sequence

import sqlalchemy as sa
from sqlalchemy import inspect, text

from alembic import op

revision: str = "20261014_0034"
down_revision: str | None = "20261014_0033"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    bind = op.get_bind()
    tables = set(inspect(bind).get_table_names())
    if "memory_entries" not in tables:
        return
    count = bind.execute(text("SELECT COUNT(*) FROM memory_entries")).scalar_one()
    if int(count or 0) > 0:
        raise RuntimeError(
            f"memory_entries 内仍有 {count} 行：drop 前必须确认可弃"
            "（对照脚本取证后手工清理，或恢复 v3 迁移路径），拒绝静默丢数据"
        )
    op.drop_index("ix_memory_entries_user_status", table_name="memory_entries")
    op.drop_index("ix_memory_entries_user_type_status", table_name="memory_entries")
    op.drop_index("ix_memory_entries_session_id", table_name="memory_entries")
    op.drop_index("ix_memory_entries_user_id", table_name="memory_entries")
    op.drop_table("memory_entries")


def downgrade() -> None:


    raise RuntimeError("0034 为不可逆退役迁移，不支持 downgrade（旧表结构见 0031）")
