"""Persist incremental conversation summaries."""

from alembic import op
import sqlalchemy as sa

revision = "d285c7e314a0"
down_revision = "a1b2c3d4e5f6"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("conversations", sa.Column("history_summary", sa.JSON(), nullable=True))
    op.add_column(
        "conversations",
        sa.Column("history_summary_cursor", sa.Integer(), nullable=False, server_default="0"),
    )


def downgrade() -> None:
    op.drop_column("conversations", "history_summary_cursor")
    op.drop_column("conversations", "history_summary")
