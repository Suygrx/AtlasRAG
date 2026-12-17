"""add user_feedback table.

消息级用户反馈（点赞/点踩）：badcase 回流的用户侧事实源。
- (message_id, rating) 唯一：同类反馈幂等覆盖，resubmit 只改 reasons/comment；
- trace_id 关联 Langfuse trace，反馈提交后投 score（name=user_rating，
  comment 带用户与反馈文本）——Langfuse UI 里差评原因直接可见；
- 事实源在本表，Langfuse score 只是投影，可从本表重放。

幂等设计，可在已手工建表的库上安全重放。

Revision ID: 20261002_0030
Revises: 20261002_0029
Create Date: 2026-10-02
"""

from collections.abc import Sequence

import sqlalchemy as sa
from sqlalchemy import inspect

from alembic import op

revision: str = "20261002_0030"
down_revision: str | None = "20261002_0029"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    bind = op.get_bind()
    tables = set(inspect(bind).get_table_names())
    if "user_feedback" in tables:
        return
    op.create_table(
        "user_feedback",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("feedback_id", sa.String(length=80), nullable=False),
        sa.Column(
            "session_id",
            sa.String(length=80),
            sa.ForeignKey("qa_sessions.session_id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "message_id",
            sa.String(length=80),
            sa.ForeignKey("qa_messages.message_id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("user_id", sa.String(length=64), nullable=False, comment="反馈人用户 ID"),
        sa.Column(
            "rating",
            sa.SmallInteger(),
            nullable=False,
            comment="+1 like / -1 dislike",
        ),
        sa.Column(
            "reasons",
            sa.dialects.postgresql.JSONB(),
            nullable=True,
            comment="dislike 原因码列表，如 answer_wrong/citation_broken",
        ),
        sa.Column("comment", sa.Text(), nullable=True),
        sa.Column(
            "trace_id",
            sa.String(length=80),
            nullable=True,
            comment="Langfuse trace id，用于 score 投影",
        ),
        sa.Column(
            "score_status",
            sa.String(length=16),
            nullable=False,
            server_default="pending",
            comment="pending/synced/skipped/failed",
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.UniqueConstraint("feedback_id", name="uq_user_feedback_feedback_id"),
        sa.UniqueConstraint("message_id", "rating", name="uq_user_feedback_message_rating"),
    )
    op.create_index("ix_user_feedback_session_id", "user_feedback", ["session_id"])
    op.create_index("ix_user_feedback_message_id", "user_feedback", ["message_id"])
    op.create_index("ix_user_feedback_user_id", "user_feedback", ["user_id"])


def downgrade() -> None:
    bind = op.get_bind()
    tables = set(inspect(bind).get_table_names())
    if "user_feedback" in tables:
        op.drop_index("ix_user_feedback_user_id", table_name="user_feedback")
        op.drop_index("ix_user_feedback_message_id", table_name="user_feedback")
        op.drop_index("ix_user_feedback_session_id", table_name="user_feedback")
        op.drop_table("user_feedback")
