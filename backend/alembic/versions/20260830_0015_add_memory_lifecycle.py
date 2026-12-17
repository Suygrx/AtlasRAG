from collections.abc import Sequence
import sqlalchemy as sa
from alembic import op

revision: str = "20260830_0015"
down_revision: str | None = "20260830_0014"
branch_labels: str | Sequence[str] = None
depends_on: str | Sequence[str] = None



def upgrade() -> None:
    """长期记忆生命周期字段：检索激活计数 + 过期时间（幂等）。"""
    inspector = sa.inspect(op.get_bind())
    columns = {item["name"] for item in inspector.get_columns("conversation_memories")}
    if "access_count" not in columns:
        op.add_column("conversation_memories", sa.Column("access_count", sa.Integer(), server_default="0", nullable=False))
    if "expires_at" not in columns:
        op.add_column("conversation_memories", sa.Column("expires_at", sa.DateTime(timezone=True), nullable=True))

def downgrade() -> None:
    """回滚生命周期字段。"""
    op.drop_column("conversation_memories", "expires_at")
    op.drop_column("conversation_memories", "access_count")
