"""add session_summary to qa_sessions

Revision ID: 20260830_0012
Revises: 20260827_0011
Create Date: 2026-08-30
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "20260830_0012"
down_revision: str | None = "20260827_0011"
branch_labels: str | Sequence[str] = None
depends_on: str | Sequence[str] = None



def upgrade() -> None:
    """会话早期历史压缩摘要，超窗时用于补全上下文（幂等）。"""
    inspector = sa.inspect(op.get_bind())
    columns = {item["name"] for item in inspector.get_columns("qa_sessions")}
    if "session_summary" not in columns:
        op.add_column("qa_sessions", sa.Column("session_summary", sa.Text(), nullable=True, comment="早期历史压缩摘要，超窗时用于补全上下文"))

def downgrade() -> None:
    """回滚会话摘要字段。"""
    op.drop_column("qa_sessions", "session_summary")
