"""add system_settings table.

系统级键值配置表：持久化运行时可切换的全局设置。首个使用方是
"对话管理"的对话模型选择（chat_model_key）。幂等设计，可在已手工
建表的库上安全重放。

Revision ID: 20260912_0026
Revises: 20260911_0025
Create Date: 2026-09-12
"""

from collections.abc import Sequence

import sqlalchemy as sa
from sqlalchemy import inspect

from alembic import op

revision: str = "20260912_0026"
down_revision: str | None = "20260911_0025"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    bind = op.get_bind()
    tables = set(inspect(bind).get_table_names())
    if "system_settings" not in tables:
        op.create_table(
            "system_settings",
            sa.Column("key", sa.String(length=64), primary_key=True, comment="设置键，如 chat_model_key"),
            sa.Column("value", sa.Text(), nullable=True, comment="设置值；NULL 表示未配置（跟随部署默认）"),
            sa.Column(
                "updated_at",
                sa.DateTime(timezone=True),
                server_default=sa.func.now(),
                nullable=False,
            ),
        )


def downgrade() -> None:
    bind = op.get_bind()
    tables = set(inspect(bind).get_table_names())
    if "system_settings" in tables:
        op.drop_table("system_settings")
