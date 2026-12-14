from typing import Optional

import sqlmodel as sa

from ..utils.time_utils import current_timestamp


class ReadHistory(sa.SQLModel, table=True):
    __tablename__ = "read_history"  # type: ignore
    __table_args__ = (
        sa.UniqueConstraint("user_id", "chapter_id"),
        sa.Index("ix_read_history_user_created", "user_id", "created_at"),
    )

    id: Optional[int] = sa.Field(
        default=None,
        primary_key=True,
    )
    created_at: int = sa.Field(default_factory=current_timestamp, sa_type=sa.BigInteger)
    user_id: str = sa.Field(foreign_key="users.id", ondelete="CASCADE")
    chapter_id: str = sa.Field(foreign_key="chapters.id", ondelete="CASCADE")
    novel_id: str = sa.Field(foreign_key="novels.id", ondelete="CASCADE")
    volume_id: Optional[str] = sa.Field(
        default=None,
        foreign_key="volumes.id",
        ondelete="SET NULL",
    )


class ReadingProgress(sa.SQLModel, table=True):
    __tablename__ = "reading_progress"  # type: ignore
    __table_args__ = (
        sa.UniqueConstraint("user_id", "novel_id", name="uq_reading_progress_user_novel"),
        sa.Index("ix_reading_progress_user_updated", "user_id", "updated_at"),
    )

    id: Optional[int] = sa.Field(
        default=None,
        primary_key=True,
    )
    user_id: str = sa.Field(foreign_key="users.id", ondelete="CASCADE")
    novel_id: str = sa.Field(foreign_key="novels.id", ondelete="CASCADE")
    chapter_id: str = sa.Field(index=True)
    is_merged: bool = sa.Field(default=False)
    chapter_serial: Optional[int] = sa.Field(default=None)
    chapter_title: Optional[str] = sa.Field(default=None)
    version: str = sa.Field(default="paraphrased")
    language: Optional[str] = sa.Field(default=None)
    block_index: int = sa.Field(default=0)
    block_offset_ratio: float = sa.Field(default=0.0)
    scroll_percent: float = sa.Field(default=0.0)
    updated_at: int = sa.Field(default_factory=current_timestamp, sa_type=sa.BigInteger)
