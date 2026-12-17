"""add knowledge graph tables and chunk graph columns.

修复本地/开发库知识图谱 schema 缺口：
- 8 张图谱相关表（entities / triples / 两张 mention / evidence /
  component_members / component_meta / visualization_graph_configs）此前无任何迁移
  负责创建（visualization_graph_configs 属 0018，其余从未纳入版本控制），
  由 create_all 或历史拼凑建出的库一旦缺表，图检索会持续抛 ProgrammingError。
- knowledge_chunks 补 3 个图谱列：graph_structure_indexed / graph_indexed / ent_ids。

幂等设计：建表/加列前均先检查是否已存在，可在任何漂移状态的库上安全重放。

Revision ID: 20260911_0024
Revises: 20260907_0020
Create Date: 2026-09-11
"""

from collections.abc import Sequence

import sqlalchemy as sa
from sqlalchemy import inspect
from sqlalchemy.dialects.postgresql import JSONB

from alembic import op

revision: str = "20260911_0024"
down_revision: str | None = "20260907_0020"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def _table_exists(bind, name: str) -> bool:
    return inspect(bind).has_table(name)


def _columns(bind, table: str) -> set[str]:
    return {col["name"] for col in inspect(bind).get_columns(table)}


def upgrade() -> None:
    bind = op.get_bind()


    if not _table_exists(bind, "knowledge_graph_entities"):
        op.create_table(
            "knowledge_graph_entities",
            sa.Column("id", sa.Integer(), primary_key=True),
            sa.Column("entity_id", sa.String(80), nullable=False),
            sa.Column("kb_id", sa.String(80), sa.ForeignKey("knowledge_bases.kb_id", ondelete="CASCADE"), nullable=False),
            sa.Column("name", sa.String(512), nullable=False),
            sa.Column("normalized_name", sa.String(512), nullable=False),
            sa.Column("label", sa.String(128), nullable=False),
            sa.Column("attributes", JSONB(), nullable=True),
            sa.Column("aliases", JSONB(), nullable=True),
            sa.Column("review_status", sa.String(32), nullable=False, server_default=sa.text("'pending'")),
            sa.Column("vector_status", sa.String(16), nullable=False, server_default=sa.text("'pending'")),
            sa.Column("vector_attempt_count", sa.Integer(), nullable=False, server_default=sa.text("0")),
            sa.Column("vector_last_error", sa.Text(), nullable=True),
            sa.Column("vector_next_retry_at", sa.DateTime(timezone=True), nullable=True),
            sa.Column("vector_locked_until", sa.DateTime(timezone=True), nullable=True),
            sa.Column("vector_lock_token", sa.String(32), nullable=True),
            sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
            sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
            sa.UniqueConstraint("entity_id", name="uq_knowledge_graph_entities_entity_id"),
            sa.UniqueConstraint("kb_id", "normalized_name", "label", name="uq_knowledge_graph_entities_identity"),
        )
        op.create_index("ix_knowledge_graph_entities_kb_id", "knowledge_graph_entities", ["kb_id"])
        op.create_index("ix_knowledge_graph_entities_label", "knowledge_graph_entities", ["label"])
        op.create_index("ix_knowledge_graph_entities_review_status", "knowledge_graph_entities", ["review_status"])
        op.create_index("ix_knowledge_graph_entities_vector_status", "knowledge_graph_entities", ["vector_status"])
        op.create_index(
            "ix_knowledge_graph_entities_vector_pending",
            "knowledge_graph_entities",
            ["kb_id", "vector_status", "vector_next_retry_at"],
        )


    if not _table_exists(bind, "knowledge_graph_triples"):
        op.create_table(
            "knowledge_graph_triples",
            sa.Column("id", sa.Integer(), primary_key=True),
            sa.Column("triple_id", sa.String(80), nullable=False),
            sa.Column("kb_id", sa.String(80), sa.ForeignKey("knowledge_bases.kb_id", ondelete="CASCADE"), nullable=False),
            sa.Column("source_entity_id", sa.String(80), sa.ForeignKey("knowledge_graph_entities.entity_id", ondelete="CASCADE"), nullable=False),
            sa.Column("target_entity_id", sa.String(80), sa.ForeignKey("knowledge_graph_entities.entity_id", ondelete="CASCADE"), nullable=False),
            sa.Column("relation_type", sa.String(128), nullable=False),
            sa.Column("content", sa.Text(), nullable=False),
            sa.Column("claim_type", sa.String(32), nullable=False, server_default=sa.text("'claim'")),
            sa.Column("evidence", JSONB(), nullable=True),
            sa.Column("review_status", sa.String(32), nullable=False, server_default=sa.text("'pending'")),
            sa.Column("vector_status", sa.String(16), nullable=False, server_default=sa.text("'pending'")),
            sa.Column("vector_attempt_count", sa.Integer(), nullable=False, server_default=sa.text("0")),
            sa.Column("vector_last_error", sa.Text(), nullable=True),
            sa.Column("vector_next_retry_at", sa.DateTime(timezone=True), nullable=True),
            sa.Column("vector_locked_until", sa.DateTime(timezone=True), nullable=True),
            sa.Column("vector_lock_token", sa.String(32), nullable=True),
            sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
            sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
            sa.UniqueConstraint("triple_id", name="uq_knowledge_graph_triples_triple_id"),
            sa.UniqueConstraint(
                "kb_id", "source_entity_id", "relation_type", "target_entity_id",
                name="uq_knowledge_graph_triples_identity",
            ),
        )
        op.create_index("ix_knowledge_graph_triples_kb_id", "knowledge_graph_triples", ["kb_id"])
        op.create_index("ix_knowledge_graph_triples_relation_type", "knowledge_graph_triples", ["relation_type"])
        op.create_index("ix_knowledge_graph_triples_review_status", "knowledge_graph_triples", ["review_status"])
        op.create_index("ix_knowledge_graph_triples_vector_status", "knowledge_graph_triples", ["vector_status"])
        op.create_index(
            "ix_knowledge_graph_triples_vector_pending",
            "knowledge_graph_triples",
            ["kb_id", "vector_status", "vector_next_retry_at"],
        )


    if not _table_exists(bind, "knowledge_graph_entity_mentions"):
        op.create_table(
            "knowledge_graph_entity_mentions",
            sa.Column("id", sa.Integer(), primary_key=True),
            sa.Column("mention_id", sa.String(80), nullable=False),
            sa.Column("entity_id", sa.String(80), sa.ForeignKey("knowledge_graph_entities.entity_id", ondelete="CASCADE"), nullable=False),
            sa.Column("kb_id", sa.String(80), sa.ForeignKey("knowledge_bases.kb_id", ondelete="CASCADE"), nullable=False),
            sa.Column("document_id", sa.String(80), sa.ForeignKey("documents.document_id", ondelete="CASCADE"), nullable=False),
            sa.Column("file_id", sa.String(80), sa.ForeignKey("knowledge_files.file_id", ondelete="CASCADE"), nullable=False),
            sa.Column("chunk_id", sa.String(128), sa.ForeignKey("knowledge_chunks.chunk_id", ondelete="CASCADE"), nullable=False),
            sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
            sa.UniqueConstraint("mention_id", name="uq_knowledge_graph_entity_mentions_mention_id"),
            sa.UniqueConstraint("entity_id", "chunk_id", name="uq_knowledge_graph_entity_mentions_entity_chunk"),
        )
        op.create_index("ix_knowledge_graph_entity_mentions_kb_id", "knowledge_graph_entity_mentions", ["kb_id"])
        op.create_index("ix_knowledge_graph_entity_mentions_chunk", "knowledge_graph_entity_mentions", ["chunk_id"])


    if not _table_exists(bind, "knowledge_graph_triple_mentions"):
        op.create_table(
            "knowledge_graph_triple_mentions",
            sa.Column("id", sa.Integer(), primary_key=True),
            sa.Column("mention_id", sa.String(80), nullable=False),
            sa.Column("triple_id", sa.String(80), sa.ForeignKey("knowledge_graph_triples.triple_id", ondelete="CASCADE"), nullable=False),
            sa.Column("kb_id", sa.String(80), sa.ForeignKey("knowledge_bases.kb_id", ondelete="CASCADE"), nullable=False),
            sa.Column("document_id", sa.String(80), sa.ForeignKey("documents.document_id", ondelete="CASCADE"), nullable=False),
            sa.Column("file_id", sa.String(80), sa.ForeignKey("knowledge_files.file_id", ondelete="CASCADE"), nullable=False),
            sa.Column("chunk_id", sa.String(128), sa.ForeignKey("knowledge_chunks.chunk_id", ondelete="CASCADE"), nullable=False),
            sa.Column("text", sa.Text(), nullable=True),
            sa.Column("extractor_type", sa.String(128), nullable=True),
            sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
            sa.UniqueConstraint("mention_id", name="uq_knowledge_graph_triple_mentions_mention_id"),
            sa.UniqueConstraint("triple_id", "chunk_id", name="uq_knowledge_graph_triple_mentions_triple_chunk"),
        )
        op.create_index("ix_knowledge_graph_triple_mentions_kb_id", "knowledge_graph_triple_mentions", ["kb_id"])
        op.create_index("ix_knowledge_graph_triple_mentions_chunk", "knowledge_graph_triple_mentions", ["chunk_id"])


    if not _table_exists(bind, "knowledge_graph_evidence"):
        op.create_table(
            "knowledge_graph_evidence",
            sa.Column("id", sa.Integer(), primary_key=True),
            sa.Column("evidence_id", sa.String(80), nullable=False),
            sa.Column("triple_id", sa.String(80), sa.ForeignKey("knowledge_graph_triples.triple_id", ondelete="CASCADE"), nullable=False),
            sa.Column("document_id", sa.String(80), sa.ForeignKey("documents.document_id", ondelete="CASCADE"), nullable=False),
            sa.Column("chunk_id", sa.String(128), sa.ForeignKey("knowledge_chunks.chunk_id", ondelete="CASCADE"), nullable=False),
            sa.Column("source_file", sa.String(512), nullable=True),
            sa.Column("page_start", sa.Integer(), nullable=True),
            sa.Column("page_end", sa.Integer(), nullable=True),
            sa.Column("source_text", sa.Text(), nullable=False),
            sa.Column("source_text_hash", sa.String(128), nullable=False),
            sa.Column("evidence_type", sa.String(32), nullable=False, server_default=sa.text("'direct'")),
            sa.Column("confidence", sa.Float(), nullable=True),
            sa.Column("review_status", sa.String(32), nullable=False, server_default=sa.text("'pending'")),
            sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
            sa.UniqueConstraint("evidence_id", name="uq_knowledge_graph_evidence_evidence_id"),
            sa.UniqueConstraint(
                "triple_id", "chunk_id", "source_text_hash",
                name="uq_knowledge_graph_evidence_identity",
            ),
        )
        op.create_index("ix_knowledge_graph_evidence_review_status", "knowledge_graph_evidence", ["review_status"])
        op.create_index("ix_knowledge_graph_evidence_document", "knowledge_graph_evidence", ["document_id", "chunk_id"])


    if not _table_exists(bind, "knowledge_graph_component_members"):
        op.create_table(
            "knowledge_graph_component_members",
            sa.Column("id", sa.Integer(), primary_key=True),
            sa.Column("kb_id", sa.String(80), sa.ForeignKey("knowledge_bases.kb_id", ondelete="CASCADE"), nullable=False),
            sa.Column("role", sa.String(32), nullable=False),
            sa.Column("component_id", sa.String(80), nullable=False),
            sa.Column("entity_id", sa.String(80), sa.ForeignKey("knowledge_graph_entities.entity_id", ondelete="CASCADE"), nullable=False),
            sa.Column("degree", sa.Integer(), nullable=False),
            sa.UniqueConstraint("kb_id", "role", "entity_id", name="uq_kg_component_members_identity"),
        )
        op.create_index(
            "ix_kg_component_members_component",
            "knowledge_graph_component_members",
            ["kb_id", "role", "component_id"],
        )


    if not _table_exists(bind, "knowledge_graph_component_meta"):
        op.create_table(
            "knowledge_graph_component_meta",
            sa.Column("id", sa.Integer(), primary_key=True),
            sa.Column("kb_id", sa.String(80), sa.ForeignKey("knowledge_bases.kb_id", ondelete="CASCADE"), nullable=False),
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


    if not _table_exists(bind, "visualization_graph_configs"):
        op.create_table(
            "visualization_graph_configs",
            sa.Column("id", sa.Integer(), primary_key=True),
            sa.Column("role", sa.String(32), nullable=False),
            sa.Column("kb_id", sa.String(80), sa.ForeignKey("knowledge_bases.kb_id", ondelete="CASCADE"), nullable=False),
            sa.Column("sort_order", sa.Integer(), nullable=False, server_default=sa.text("0")),
            sa.Column("enabled", sa.Boolean(), nullable=False, server_default=sa.text("true")),
            sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
            sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
            sa.UniqueConstraint("role", "kb_id", name="uq_visualization_graph_configs_role_kb"),
        )
        op.create_index("ix_visualization_graph_configs_role", "visualization_graph_configs", ["role"])


    chunk_cols = _columns(bind, "knowledge_chunks")
    if "kg_enabled" not in chunk_cols:
        op.add_column(
            "knowledge_chunks",
            sa.Column("kg_enabled", sa.Boolean(), nullable=False, server_default=sa.text("false")),
        )




        op.execute(
            "UPDATE knowledge_chunks SET kg_enabled = TRUE "
            "WHERE review_status = 'approved' AND NOT kg_enabled"
        )
    if "graph_structure_indexed" not in chunk_cols:
        op.add_column(
            "knowledge_chunks",
            sa.Column("graph_structure_indexed", sa.Boolean(), nullable=False, server_default=sa.text("false")),
        )
    if "graph_indexed" not in chunk_cols:
        op.add_column(
            "knowledge_chunks",
            sa.Column("graph_indexed", sa.Boolean(), nullable=False, server_default=sa.text("false")),
        )
    if "ent_ids" not in chunk_cols:
        op.add_column("knowledge_chunks", sa.Column("ent_ids", JSONB(), nullable=True))


def downgrade() -> None:
    bind = op.get_bind()
    chunk_cols = _columns(bind, "knowledge_chunks")
    if "ent_ids" in chunk_cols:
        op.drop_column("knowledge_chunks", "ent_ids")
    if "graph_indexed" in chunk_cols:
        op.drop_column("knowledge_chunks", "graph_indexed")
    if "graph_structure_indexed" in chunk_cols:
        op.drop_column("knowledge_chunks", "graph_structure_indexed")
    if "kg_enabled" in chunk_cols:
        op.drop_column("knowledge_chunks", "kg_enabled")

    for table, index in (
        ("visualization_graph_configs", "ix_visualization_graph_configs_role"),
        ("knowledge_graph_component_meta", "ix_knowledge_graph_component_meta_kb_id"),
        ("knowledge_graph_component_members", "ix_kg_component_members_component"),
        ("knowledge_graph_evidence", "ix_knowledge_graph_evidence_review_status"),
        ("knowledge_graph_evidence", "ix_knowledge_graph_evidence_document"),
        ("knowledge_graph_triple_mentions", "ix_knowledge_graph_triple_mentions_kb_id"),
        ("knowledge_graph_triple_mentions", "ix_knowledge_graph_triple_mentions_chunk"),
        ("knowledge_graph_entity_mentions", "ix_knowledge_graph_entity_mentions_kb_id"),
        ("knowledge_graph_entity_mentions", "ix_knowledge_graph_entity_mentions_chunk"),
        ("knowledge_graph_triples", "ix_knowledge_graph_triples_kb_id"),
        ("knowledge_graph_triples", "ix_knowledge_graph_triples_relation_type"),
        ("knowledge_graph_triples", "ix_knowledge_graph_triples_review_status"),
        ("knowledge_graph_triples", "ix_knowledge_graph_triples_vector_status"),
        ("knowledge_graph_triples", "ix_knowledge_graph_triples_vector_pending"),
        ("knowledge_graph_entities", "ix_knowledge_graph_entities_kb_id"),
        ("knowledge_graph_entities", "ix_knowledge_graph_entities_label"),
        ("knowledge_graph_entities", "ix_knowledge_graph_entities_review_status"),
        ("knowledge_graph_entities", "ix_knowledge_graph_entities_vector_status"),
        ("knowledge_graph_entities", "ix_knowledge_graph_entities_vector_pending"),
    ):
        if _table_exists(bind, table) and index in {i["name"] for i in inspect(bind).get_indexes(table)}:
            op.drop_index(index, table_name=table)

    for table in (
        "visualization_graph_configs",
        "knowledge_graph_component_meta",
        "knowledge_graph_component_members",
        "knowledge_graph_evidence",
        "knowledge_graph_triple_mentions",
        "knowledge_graph_entity_mentions",
        "knowledge_graph_triples",
        "knowledge_graph_entities",
    ):
        if _table_exists(bind, table):
            op.drop_table(table)
