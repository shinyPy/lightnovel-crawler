"""Add reading_progress table for cross-device reader sync

Revision ID: a1b2c3d4e5f7
Revises: 064c024aa744
Create Date: 2026-12-08 00:00:00.000000
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlmodel.sql.sqltypes import AutoString

# revision identifiers, used by Alembic.
revision: str = "a1b2c3d4e5f7"
down_revision: Union[str, Sequence[str], None] = "064c024aa744"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.create_table(
        "reading_progress",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("user_id", AutoString(), nullable=False),
        sa.Column("novel_id", AutoString(), nullable=False),
        sa.Column("chapter_id", AutoString(), nullable=False),
        sa.Column("is_merged", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("chapter_serial", sa.Integer(), nullable=True),
        sa.Column("chapter_title", AutoString(), nullable=True),
        sa.Column("version", AutoString(), nullable=False, server_default="paraphrased"),
        sa.Column("block_index", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("block_offset_ratio", sa.Float(), nullable=False, server_default="0"),
        sa.Column("scroll_percent", sa.Float(), nullable=False, server_default="0"),
        sa.Column("updated_at", sa.BigInteger(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["novel_id"], ["novels.id"], ondelete="CASCADE"),
        sa.UniqueConstraint("user_id", "novel_id", name="uq_reading_progress_user_novel"),
    )
    op.create_index(
        "ix_reading_progress_user_updated",
        "reading_progress",
        ["user_id", "updated_at"],
        unique=False,
    )
    op.create_index(
        op.f("ix_reading_progress_chapter_id"),
        "reading_progress",
        ["chapter_id"],
        unique=False,
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_index(op.f("ix_reading_progress_chapter_id"), table_name="reading_progress")
    op.drop_index("ix_reading_progress_user_updated", table_name="reading_progress")
    op.drop_table("reading_progress")
