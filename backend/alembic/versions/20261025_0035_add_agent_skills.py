"""add agent_skills + agent_skill_versions tables（Skill 模块 Phase 0 地基）.

依据 docs/skill-module-design-20261025.md §3：

- `agent_skills`：skill 主表（五态流转、版本指针、metadata JSONB）；
- `agent_skill_versions`：版本快照表（不可变，只插入）。

⚠️ 命名钉死（设计 §3.1）：ORM 属性叫 `skill_metadata`，**DB 列名必须是 `metadata`**
（对齐 SKILL.md frontmatter）。SQLAlchemy `DeclarativeBase.metadata` 是保留属性，
autogenerate 在字符串列名写法下不可靠，故本迁移**手写**；Phase 0 测试断言 DB 列名。

幂等设计（沿用 0034 约定）：表已存在时直接返回，可安全重放。

Revision ID: 20261025_0035
Revises: 20261014_0034
Create Date: 2026-10-25
"""

from collections.abc import Sequence

import sqlalchemy as sa
from sqlalchemy import inspect
from sqlalchemy.dialects.postgresql import JSONB

from alembic import op

revision: str = "20261025_0035"
down_revision: str | None = "20261014_0034"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def _create_agent_skills() -> None:
    op.create_table(
        "agent_skills",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("skill_key", sa.String(80), nullable=False, comment="skill 唯一标识，如 output-kaogu-style；运行链路只认 key"),
        sa.Column("stage", sa.String(32), nullable=False, comment="环节：output/review/classify/retrieve_route"),
        sa.Column("skill_type", sa.String(32), nullable=False, comment="类型：prompt_block（本期唯一合法值）/tool/script（预留）"),

        sa.Column("metadata", JSONB, nullable=False, comment="display_name/description/triggers/priority/category"),
        sa.Column("instructions", sa.Text(), nullable=False, comment="纯静态文本（format-neutral），禁止裸占位符"),
        sa.Column("status", sa.String(16), nullable=False, comment="五态：draft/shadow/active/disabled/archived"),
        sa.Column("current_version", sa.Integer(), nullable=False, comment="当前生效版本号；创建即生成 v1"),
        sa.Column("published_at", sa.DateTime(timezone=True), nullable=True, comment="首次发布时间；硬删闸门（draft 且 published_at 为空才可 DELETE）"),
        sa.Column("created_by", sa.String(64), nullable=True),
        sa.Column("updated_by", sa.String(64), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )
    op.create_index("ix_agent_skills_skill_key", "agent_skills", ["skill_key"], unique=True)
    op.create_index("ix_agent_skills_stage", "agent_skills", ["stage"])
    op.create_index("ix_agent_skills_status", "agent_skills", ["status"])


def _create_agent_skill_versions() -> None:
    op.create_table(
        "agent_skill_versions",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("skill_id", sa.Integer(), sa.ForeignKey("agent_skills.id"), nullable=False),
        sa.Column("version", sa.Integer(), nullable=False, comment="从 1 起连续；unique(skill_id, version)"),

        sa.Column("metadata", JSONB, nullable=False, comment="该版本完整快照（不可变，只插入）"),
        sa.Column("instructions", sa.Text(), nullable=False),
        sa.Column("change_note", sa.String(500), nullable=True),
        sa.Column("created_by", sa.String(64), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.UniqueConstraint("skill_id", "version", name="uq_agent_skill_versions_skill_version"),
    )
    op.create_index("ix_agent_skill_versions_skill_id", "agent_skill_versions", ["skill_id"])


def upgrade() -> None:
    bind = op.get_bind()
    tables = set(inspect(bind).get_table_names())
    if "agent_skills" not in tables:
        _create_agent_skills()
    if "agent_skill_versions" not in tables:
        _create_agent_skill_versions()


def downgrade() -> None:
    bind = op.get_bind()
    tables = set(inspect(bind).get_table_names())
    if "agent_skill_versions" in tables:
        op.drop_index("ix_agent_skill_versions_skill_id", table_name="agent_skill_versions")
        op.drop_table("agent_skill_versions")
    if "agent_skills" in tables:
        op.drop_index("ix_agent_skills_status", table_name="agent_skills")
        op.drop_index("ix_agent_skills_stage", table_name="agent_skills")
        op.drop_index("ix_agent_skills_skill_key", table_name="agent_skills")
        op.drop_table("agent_skills")
