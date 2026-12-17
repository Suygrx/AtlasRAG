"""add knowledge graph component materialization cache.

Revision ID: 20260907_0020
Revises: 20260903_0019
Create Date: 2026-09-07
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "20260907_0020"
down_revision: str | None = "20260903_0019"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:



    op.create_table(
        "knowledge_graph_component_members",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column(
            "kb_id",
            sa.String(80),
            sa.ForeignKey("knowledge_bases.kb_id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("role", sa.String(32), nullable=False),
        sa.Column("component_id", sa.String(80), nullable=False),
        sa.Column(
            "entity_id",
            sa.String(80),
            sa.ForeignKey("knowledge_graph_entities.entity_id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("degree", sa.Integer(), nullable=False),
        sa.UniqueConstraint("kb_id", "role", "entity_id", name="uq_kg_component_members_identity"),
    )
    op.create_index(
        "ix_kg_component_members_component",
        "knowledge_graph_component_members",
        ["kb_id", "role", "component_id"],
    )
    op.create_table(
        "knowledge_graph_component_meta",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column(
            "kb_id",
            sa.String(80),
            sa.ForeignKey("knowledge_bases.kb_id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("role", sa.String(32), nullable=False),
        sa.Column("edge_count", sa.Integer(), nullable=False),
        sa.Column("visible_count", sa.Integer(), nullable=False),
        sa.Column("components_count", sa.Integer(), nullable=False),
        sa.Column("isolated_count", sa.Integer(), nullable=False),
        sa.Column("isolated_deletable_count", sa.Integer(), nullable=False),
        sa.Column("built_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint("kb_id", "role", name="uq_kg_component_meta_identity"),
    )
    op.create_index("ix_knowledge_graph_component_meta_kb_id", "knowledge_graph_component_meta", ["kb_id"])


def downgrade() -> None:
    op.drop_index("ix_knowledge_graph_component_meta_kb_id", table_name="knowledge_graph_component_meta")
    op.drop_table("knowledge_graph_component_meta")
    op.drop_index("ix_kg_component_members_component", table_name="knowledge_graph_component_members")
    op.drop_table("knowledge_graph_component_members")
