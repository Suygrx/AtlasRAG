from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "20260902_0017"
down_revision: str | None = "20260831_0016"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Map the legacy whole-product engine selector to a concrete backend."""
    documents = sa.table(
        "documents",
        sa.column("ocr_engine", sa.String),
    )
    op.execute(
        documents.update()
        .where(documents.c.ocr_engine.in_(("mineru", "mineru-ocr")))
        .values(ocr_engine="pipeline")
    )


def downgrade() -> None:
    """The original generic selector cannot be restored from 'pipeline'."""
