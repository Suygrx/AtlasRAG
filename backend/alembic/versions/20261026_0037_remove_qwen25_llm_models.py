"""remove qwen2.5 14b/32b llm models

Revision ID: 20261026_0037
Revises: 20261026_0036
Create Date: 2026-10-26

从模型注册表持久化层移除 Qwen2.5-14B / 32B 两档（2026-10-26 起下线，
注册表 model_registry.py 已同步删除条目）；同时清空 system_settings 中
仍指向这两个模型的对话模型 / 模块模型选择，使其回退部署级默认配置。
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "20261026_0037"
down_revision: str | None = "20261026_0036"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

REMOVED_KEYS = (
    "qwen2.5-14b-instruct",
    "qwen2.5-32b-instruct",
)


def upgrade() -> None:
    """删除 model_configs 中两档模型行，并清空指向它们的运行时选择。"""
    conn = op.get_bind()
    for model_key in REMOVED_KEYS:
        conn.execute(
            sa.text("DELETE FROM model_configs WHERE model_key = :model_key").bindparams(model_key=model_key)
        )


        conn.execute(
            sa.text(
                "UPDATE system_settings SET value = NULL "
                "WHERE key = 'chat_model_key' OR (key LIKE '%_model_key' AND value = :model_key)"
            ).bindparams(model_key=model_key)
        )


def downgrade() -> None:
    """恢复两档模型的注册行（启用状态不可恢复，默认启用）。"""
    conn = op.get_bind()
    for model_key, display_name in (
        ("qwen2.5-14b-instruct", "Qwen2.5-14B-Instruct"),
        ("qwen2.5-32b-instruct", "Qwen2.5-32B-Instruct"),
    ):
        conn.execute(
            sa.text(
                "INSERT INTO model_configs (model_key, display_name, model_type, enabled) "
                "VALUES (:model_key, :display_name, 'llm', true) "
                "ON CONFLICT (model_key) DO NOTHING"
            ).bindparams(model_key=model_key, display_name=display_name)
        )
