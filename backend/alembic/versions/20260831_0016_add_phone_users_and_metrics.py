from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision: str = "20260831_0016"
down_revision: str | None = "20260830_0015"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


SUPER_ADMIN_PASSWORD_HASH = "$2b$12$c0i8iovrc6TjFLoiHn5KBOm9a.Zqpyx2pNgKi8Y6WTtpgbihS9FW."


def upgrade() -> None:
    """创建手机号用户表、平台统计事件表并初始化超级管理员。"""
    op.create_table(
        "users",
        sa.Column("id", sa.String(length=64), primary_key=True),
        sa.Column("phone", sa.String(length=11), nullable=False),
        sa.Column("password_hash", sa.String(length=255), nullable=False),
        sa.Column("display_name", sa.String(length=64), nullable=False),
        sa.Column("roles", JSONB(), nullable=False, server_default="[]"),
        sa.Column("status", sa.String(length=16), nullable=False, server_default="active"),
        sa.Column("is_system", sa.Boolean(), nullable=False, server_default=sa.text("false")),
        sa.Column("token_version", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("last_login_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("deleted_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_index("ix_users_phone", "users", ["phone"])
    op.create_index("ix_users_status_created", "users", ["status", "created_at"])
    op.create_index(
        "uq_users_active_phone",
        "users",
        ["phone"],
        unique=True,
        postgresql_where=sa.text("deleted_at IS NULL"),
    )

    op.create_table(
        "platform_metric_events",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("event_type", sa.String(length=32), nullable=False, comment="visit/chat"),
        sa.Column("user_id", sa.String(length=64), nullable=True),
        sa.Column("visitor_id", sa.String(length=80), nullable=True),
        sa.Column("event_date", sa.Date(), nullable=False),
        sa.Column("occurred_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("path", sa.Text(), nullable=True),
        sa.Column("event_metadata", JSONB(), nullable=True),
    )
    op.create_index("ix_platform_metrics_user_id", "platform_metric_events", ["user_id"])
    op.create_index("ix_platform_metrics_visitor_id", "platform_metric_events", ["visitor_id"])
    op.create_index("ix_platform_metrics_type_date", "platform_metric_events", ["event_type", "event_date"])
    op.create_index("ix_platform_metrics_occurred", "platform_metric_events", ["occurred_at"])

    conn = op.get_bind()
    exists = conn.execute(
        sa.text("SELECT 1 FROM users WHERE phone = :phone").bindparams(phone="17513867956")
    ).scalar_one_or_none()
    if exists is None:
        conn.execute(
            sa.text(
                "INSERT INTO users (id, phone, password_hash, display_name, roles, status, is_system) "
                "VALUES (:id, :phone, :password_hash, :display_name, CAST(:roles AS jsonb), 'active', true)"
            ).bindparams(
                id="usr_super_admin",
                phone="17513867956",
                password_hash=SUPER_ADMIN_PASSWORD_HASH,
                display_name="超级管理员",
                roles='["super_admin", "knowledge_admin", "system_admin"]',
            )
        )


def downgrade() -> None:
    """回滚用户与统计表。"""
    op.drop_index("ix_platform_metrics_occurred", table_name="platform_metric_events")
    op.drop_index("ix_platform_metrics_type_date", table_name="platform_metric_events")
    op.drop_index("ix_platform_metrics_visitor_id", table_name="platform_metric_events")
    op.drop_index("ix_platform_metrics_user_id", table_name="platform_metric_events")
    op.drop_table("platform_metric_events")
    op.drop_index("uq_users_active_phone", table_name="users")
    op.drop_index("ix_users_status_created", table_name="users")
    op.drop_index("ix_users_phone", table_name="users")
    op.drop_table("users")
