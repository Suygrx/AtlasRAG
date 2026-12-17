"""add agent_skill_resources table（Skill 模块 Phase 5：L3 资源层）.

依据 docs/skill-module-phase5-design-20261026.md：

- `agent_skill_resources`：references/** 落库快照（版本化、不可变、只插入）；
  运行链路按触发词按需注入（独立 RESOURCE_BUDGET），不随 SKILL.md 常驻。

幂等设计（沿用 0035 约定）：表已存在时直接返回，可安全重放。

Revision ID: 20261026_0036
Revises: 20261025_0035
Create Date: 2026-10-26
"""

from collections.abc import Sequence

import sqlalchemy as sa
from sqlalchemy import inspect
from sqlalchemy.dialects.postgresql import JSONB

from alembic import op

revision: str = "20261026_0036"
down_revision: str | None = "20261025_0035"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    bind = op.get_bind()
    if "agent_skill_resources" in set(inspect(bind).get_table_names()):
        return
    op.create_table(
        "agent_skill_resources",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("skill_id", sa.Integer(), sa.ForeignKey("agent_skills.id"), nullable=False),
        sa.Column("version", sa.Integer(), nullable=False, comment="对齐 agent_skill_versions.version；unique(skill_id, version, path)"),
        sa.Column("path", sa.String(255), nullable=False, comment="references/ 下相对路径"),
        sa.Column("content", sa.Text(), nullable=False, comment="资源全文（纯静态文本，导入时逐文件过 scanner）"),
        sa.Column("triggers", JSONB, nullable=False, server_default=sa.text("'[]'::jsonb"), comment="按需加载触发词（子串匹配 question）；空 = 不自动加载"),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.UniqueConstraint("skill_id", "version", "path", name="uq_agent_skill_resources_key"),
    )
    op.create_index("ix_agent_skill_resources_skill_id", "agent_skill_resources", ["skill_id"])


def downgrade() -> None:
    bind = op.get_bind()
    if "agent_skill_resources" in set(inspect(bind).get_table_names()):
        op.drop_index("ix_agent_skill_resources_skill_id", table_name="agent_skill_resources")
        op.drop_table("agent_skill_resources")
