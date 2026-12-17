"""add model configs

Revision ID: 20260823_0006
Revises: 20260820_0005
Create Date: 2026-08-23
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "20260823_0006"
down_revision: str | None = "20260820_0005"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


SEED_MODELS = [
    ("qwen2.5-14b-instruct", "Qwen2.5-14B-Instruct", "llm"),
    ("qwen2.5-32b-instruct", "Qwen2.5-32B-Instruct", "llm"),
    ("deepseek-r1-distill-qwen-14b", "DeepSeek-R1-Distill-Qwen-14B", "llm"),
    ("deepseek-r1-distill-qwen-32b", "DeepSeek-R1-Distill-Qwen-32B", "llm"),
    ("qwen2.5-vl", "Qwen2.5-VL", "vlm"),
    ("bge-m3", "bge-m3", "embedding"),
    ("bge-reranker-v2-m3", "bge-reranker-v2-m3", "reranker"),
    ("mineru-ocr", "MinerU OCR", "ocr"),
]


def upgrade() -> None:
    """创建模型注册表并写入全部项目模型（默认启用）。"""
    op.create_table(
        "model_configs",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("model_key", sa.String(length=80), nullable=False, comment="模型唯一标识"),
        sa.Column("display_name", sa.String(length=255), nullable=False, comment="展示名称"),
        sa.Column("model_type", sa.String(length=32), nullable=False, comment="模型类型：llm/vlm/embedding/reranker/ocr"),
        sa.Column("enabled", sa.Boolean(), nullable=False, server_default=sa.text("true"), comment="是否启用，停用后管理员不可选用"),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )
    op.create_index("ix_model_configs_model_key", "model_configs", ["model_key"], unique=True)
    op.create_index("ix_model_configs_model_type", "model_configs", ["model_type"])

    conn = op.get_bind()
    existing = {row[0] for row in conn.exec_driver_sql("SELECT model_key FROM model_configs")}
    for model_key, display_name, model_type in SEED_MODELS:
        if model_key in existing:
            continue
        conn.execute(
            sa.text(
                "INSERT INTO model_configs (model_key, display_name, model_type, enabled) "
                "VALUES (:model_key, :display_name, :model_type, true)"
            ).bindparams(model_key=model_key, display_name=display_name, model_type=model_type)
        )


def downgrade() -> None:
    """回滚：删除模型注册表。"""
    op.drop_index("ix_model_configs_model_type", table_name="model_configs")
    op.drop_index("ix_model_configs_model_key", table_name="model_configs")
    op.drop_table("model_configs")
