"""add shared reference import flags.

Revision ID: 20260903_0019
Revises: 20260903_0018
Create Date: 2026-09-03
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "20260903_0019"
down_revision: str | None = "20260903_0018"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    inspector = sa.inspect(op.get_bind())


    kf_columns = {column["name"] for column in inspector.get_columns("knowledge_files")}
    if "is_shared_ref" not in kf_columns:
        op.add_column(
            "knowledge_files",
            sa.Column("is_shared_ref", sa.Boolean(), nullable=False, server_default=sa.text("false")),
        )
    doc_columns = {column["name"] for column in inspector.get_columns("documents")}
    if "is_shared_ref" not in doc_columns:
        op.add_column(
            "documents",
            sa.Column("is_shared_ref", sa.Boolean(), nullable=False, server_default=sa.text("false")),
        )


def downgrade() -> None:
    op.drop_column("documents", "is_shared_ref")
    op.drop_column("knowledge_files", "is_shared_ref")
