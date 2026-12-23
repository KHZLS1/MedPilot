"""Persist assistant reasoning, elapsed time, and trace metadata on chat_messages."""

from alembic import op
import sqlalchemy as sa

revision = "f3a9c8e1b4d2"
down_revision = "d285c7e314a0"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("chat_messages", sa.Column("meta", sa.JSON(), nullable=True))


def downgrade() -> None:
    op.drop_column("chat_messages", "meta")
