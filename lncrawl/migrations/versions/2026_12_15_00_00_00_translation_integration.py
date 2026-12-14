"""Add merged_chapter_translations table and reading_progress.language column

Revision ID: b2c3d4e5f6a8
Revises: a1b2c3d4e5f7
Create Date: 2026-12-15 00:00:00.000000
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlmodel.sql.sqltypes import AutoString

# revision identifiers, used by Alembic.
revision: str = "b2c3d4e5f6a8"
down_revision: Union[str, Sequence[str], None] = "a1b2c3d4e5f7"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.create_table(
        "merged_chapter_translations",
        sa.Column("id", AutoString(), nullable=False),
        sa.Column("created_at", sa.BigInteger(), nullable=False),
        sa.Column("updated_at", sa.BigInteger(), nullable=False),
        sa.Column("extra", sa.JSON(), nullable=False),
        sa.Column("novel_id", AutoString(), nullable=False),
        sa.Column("merged_serial", sa.Integer(), nullable=False),
        sa.Column("language", AutoString(), nullable=False),
        sa.Column("chapter_title", AutoString(), nullable=False),
        sa.Column("content_hash", AutoString(), nullable=False),
        sa.ForeignKeyConstraint(["novel_id"], ["novels.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id", name="pk_merged_chapter_translations"),
        sa.UniqueConstraint(
            "novel_id",
            "merged_serial",
            "language",
            name="uq_merged_chapter_translations_novel_serial_lang",
        ),
    )
    op.create_index(
        "ix_merged_chapter_translation_lookup",
        "merged_chapter_translations",
        ["novel_id", "merged_serial", "language"],
        unique=False,
    )
    op.create_index(
        op.f("ix_merged_chapter_translations_created_at"),
        "merged_chapter_translations",
        ["created_at"],
        unique=False,
    )
    op.create_index(
        op.f("ix_merged_chapter_translations_updated_at"),
        "merged_chapter_translations",
        ["updated_at"],
        unique=False,
    )

    with op.batch_alter_table("reading_progress") as batch_op:
        batch_op.add_column(sa.Column("language", AutoString(), nullable=True))


def downgrade() -> None:
    """Downgrade schema."""
    with op.batch_alter_table("reading_progress") as batch_op:
        batch_op.drop_column("language")

    op.drop_index(
        op.f("ix_merged_chapter_translations_updated_at"),
        table_name="merged_chapter_translations",
    )
    op.drop_index(
        op.f("ix_merged_chapter_translations_created_at"),
        table_name="merged_chapter_translations",
    )
    op.drop_index(
        "ix_merged_chapter_translation_lookup",
        table_name="merged_chapter_translations",
    )
    op.drop_table("merged_chapter_translations")
