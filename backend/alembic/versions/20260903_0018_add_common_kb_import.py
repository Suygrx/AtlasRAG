"""add common-kb import tracking and visualization graph config.

Revision ID: 20260903_0018
Revises: 20260902_0017
Create Date: 2026-09-03
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "20260903_0018"
down_revision: str | None = "20260902_0017"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    inspector = sa.inspect(op.get_bind())


    kb_columns = {column["name"] for column in inspector.get_columns("knowledge_bases")}
    if "is_system" not in kb_columns:
        op.add_column(
            "knowledge_bases",
            sa.Column("is_system", sa.Boolean(), nullable=False, server_default=sa.text("false")),
        )


    kf_columns = {column["name"] for column in inspector.get_columns("knowledge_files")}
    kf_indexes = {index["name"] for index in inspector.get_indexes("knowledge_files")}
    if "source_kb_id" not in kf_columns:
        op.add_column("knowledge_files", sa.Column("source_kb_id", sa.String(80), nullable=True))
    if "source_file_id" not in kf_columns:
        op.add_column("knowledge_files", sa.Column("source_file_id", sa.String(80), nullable=True))
    if "is_imported" not in kf_columns:
        op.add_column("knowledge_files", sa.Column("is_imported", sa.Boolean(), nullable=False, server_default=sa.text("false")))
    if "is_readonly" not in kf_columns:
        op.add_column("knowledge_files", sa.Column("is_readonly", sa.Boolean(), nullable=False, server_default=sa.text("false")))
    if "ix_knowledge_files_source_kb_id" not in kf_indexes:
        op.create_index("ix_knowledge_files_source_kb_id", "knowledge_files", ["source_kb_id"])
    if "ix_knowledge_files_source_file_id" not in kf_indexes:
        op.create_index("ix_knowledge_files_source_file_id", "knowledge_files", ["source_file_id"])


    doc_columns = {column["name"] for column in inspector.get_columns("documents")}
    doc_indexes = {index["name"] for index in inspector.get_indexes("documents")}
    if "source_kb_id" not in doc_columns:
        op.add_column("documents", sa.Column("source_kb_id", sa.String(80), nullable=True))
    if "source_document_id" not in doc_columns:
        op.add_column("documents", sa.Column("source_document_id", sa.String(80), nullable=True))
    if "is_imported" not in doc_columns:
        op.add_column("documents", sa.Column("is_imported", sa.Boolean(), nullable=False, server_default=sa.text("false")))
    if "ix_documents_source_kb_id" not in doc_indexes:
        op.create_index("ix_documents_source_kb_id", "documents", ["source_kb_id"])
    if "ix_documents_source_document_id" not in doc_indexes:
        op.create_index("ix_documents_source_document_id", "documents", ["source_document_id"])


    if not inspector.has_table("knowledge_file_imports"):
        op.create_table(
            "knowledge_file_imports",
            sa.Column("id", sa.Integer(), primary_key=True),
            sa.Column("import_id", sa.String(80), nullable=False),
            sa.Column("target_kb_id", sa.String(80), sa.ForeignKey("knowledge_bases.kb_id", ondelete="CASCADE"), nullable=False),
            sa.Column("target_file_id", sa.String(80), sa.ForeignKey("knowledge_files.file_id", ondelete="CASCADE"), nullable=False),
            sa.Column("target_document_id", sa.String(80), nullable=True),
            sa.Column("source_kb_id", sa.String(80), nullable=False),
            sa.Column("source_file_id", sa.String(80), nullable=False),
            sa.Column("source_document_id", sa.String(80), nullable=True),
            sa.Column("sync_status", sa.String(32), nullable=False, server_default=sa.text("'pending'")),
            sa.Column("last_error", sa.Text(), nullable=True),
            sa.Column("last_synced_at", sa.DateTime(timezone=True), nullable=True),
            sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
            sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
            sa.UniqueConstraint("import_id", name="uq_knowledge_file_imports_import_id"),
            sa.UniqueConstraint("target_kb_id", "source_file_id", name="uq_knowledge_file_imports_target_source"),
        )
        op.create_index("ix_knowledge_file_imports_target_kb_id", "knowledge_file_imports", ["target_kb_id"])
        op.create_index("ix_knowledge_file_imports_source", "knowledge_file_imports", ["source_kb_id", "source_file_id"])


    if not inspector.has_table("visualization_graph_configs"):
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


    op.execute("UPDATE knowledge_bases SET is_system = TRUE WHERE trim(name) = '常用知识库'")


def downgrade() -> None:
    op.drop_table("visualization_graph_configs")
    op.drop_table("knowledge_file_imports")

    op.drop_index("ix_documents_source_document_id", table_name="documents")
    op.drop_index("ix_documents_source_kb_id", table_name="documents")
    op.drop_column("documents", "is_imported")
    op.drop_column("documents", "source_document_id")
    op.drop_column("documents", "source_kb_id")

    op.drop_index("ix_knowledge_files_source_file_id", table_name="knowledge_files")
    op.drop_index("ix_knowledge_files_source_kb_id", table_name="knowledge_files")
    op.drop_column("knowledge_files", "is_readonly")
    op.drop_column("knowledge_files", "is_imported")
    op.drop_column("knowledge_files", "source_file_id")
    op.drop_column("knowledge_files", "source_kb_id")

    op.drop_column("knowledge_bases", "is_system")
