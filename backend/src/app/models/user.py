"""用户身份、平台访问统计与消息反馈模型。"""

from datetime import date, datetime

from sqlalchemy import Boolean, Date, DateTime, ForeignKey, Index, Integer, SmallInteger, String, Text, UniqueConstraint, func, text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.models.base import Base


class User(Base):
    """手机号登录用户。角色使用项目既有角色编码。"""

    __tablename__ = "users"
    __table_args__ = (
        Index(
            "uq_users_active_phone",
            "phone",
            unique=True,
            postgresql_where=text("deleted_at IS NULL"),
        ),
        Index("ix_users_status_created", "status", "created_at"),
    )

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    phone: Mapped[str] = mapped_column(String(11), index=True, nullable=False)
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    display_name: Mapped[str] = mapped_column(String(64), nullable=False)
    roles: Mapped[list] = mapped_column(JSONB, default=list, server_default="[]", nullable=False)
    status: Mapped[str] = mapped_column(String(16), default="active", server_default="active", nullable=False)
    is_system: Mapped[bool] = mapped_column(Boolean, default=False, server_default="false", nullable=False)
    token_version: Mapped[int] = mapped_column(Integer, default=0, server_default="0", nullable=False)
    last_login_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )
    deleted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class PlatformMetricEvent(Base):
    """独立于业务数据的平台事件，用于数据总览。"""

    __tablename__ = "platform_metric_events"
    __table_args__ = (
        Index("ix_platform_metrics_type_date", "event_type", "event_date"),
        Index("ix_platform_metrics_occurred", "occurred_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    event_type: Mapped[str] = mapped_column(String(32), nullable=False, comment="visit/chat")
    user_id: Mapped[str | None] = mapped_column(String(64), index=True)
    visitor_id: Mapped[str | None] = mapped_column(String(80), index=True)
    event_date: Mapped[date] = mapped_column(Date, nullable=False)
    occurred_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    path: Mapped[str | None] = mapped_column(Text)
    event_metadata: Mapped[dict | None] = mapped_column(JSONB)


class UserFeedback(Base):
    """消息级用户反馈（点赞/点踩）：badcase 回流的用户侧事实源（方案 A）。

    - 事实源在本表，Langfuse score 只是投影（与「数据集主权留自建」同一原则）；
    - (message_id, rating) 唯一：同一条消息可以同时存在点赞与点踩，但同类反馈
      重复提交时覆盖更新（幂等），resubmit 只改 reasons / comment；
    - trace_id 是 Langfuse trace 关联键（assistant 消息落库时写入 retrieval_trace，
      反馈提交时复制过来），缺失时仅落库不上报（fail-open，不影响反馈成功）。
    """


    __tablename__ = "user_feedback"

    __table_args__ = (
        UniqueConstraint("feedback_id", name="uq_user_feedback_feedback_id"),
        UniqueConstraint("message_id", "rating", name="uq_user_feedback_message_rating"),
    )


    id: Mapped[int] = mapped_column(Integer, primary_key=True)

    feedback_id: Mapped[str] = mapped_column(String(80), nullable=False)

    session_id: Mapped[str] = mapped_column(
        String(80), ForeignKey("qa_sessions.session_id", ondelete="CASCADE"), index=True, nullable=False
    )

    message_id: Mapped[str] = mapped_column(
        String(80), ForeignKey("qa_messages.message_id", ondelete="CASCADE"), index=True, nullable=False
    )

    user_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)

    rating: Mapped[int] = mapped_column(SmallInteger, nullable=False, comment="+1 like / -1 dislike")

    reasons: Mapped[list | None] = mapped_column(JSONB, comment=" dislike 原因码列表，如 answer_wrong/citation_broken")

    comment: Mapped[str | None] = mapped_column(Text)

    trace_id: Mapped[str | None] = mapped_column(String(80), comment="Langfuse trace id，用于 score 投影")

    score_status: Mapped[str] = mapped_column(
        String(16), default="pending", server_default="pending", nullable=False,
        comment="pending/synced/skipped/failed",
    )

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )
