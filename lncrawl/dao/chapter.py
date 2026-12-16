from typing import Any, Dict, List, Optional

from pydantic import computed_field
import sqlmodel as sa

from ..context import ctx
from ._base import BaseTable


class Chapter(BaseTable, table=True):
    __tablename__ = "chapters"  # type: ignore
    __table_args__ = (
        sa.UniqueConstraint("novel_id", "serial"),
        sa.Index("ix_chapter_novel_id", "novel_id"),
        sa.Index("ix_chapter_novel_serial", "novel_id", "serial"),
        sa.Index("ix_chapter_novel_volume", "novel_id", "volume_id"),
    )

    novel_id: str = sa.Field(foreign_key="novels.id", ondelete="CASCADE")
    serial: int = sa.Field(
        description="Serial number of the chapter",
    )
    volume_id: Optional[str] = sa.Field(
        default=None,
        foreign_key="volumes.id",
        ondelete="SET NULL",
        nullable=True,
    )

    url: str = sa.Field(description="Full URL of the chapter content page")
    title: str = sa.Field(description="Title of the chapter")
    is_done: bool = sa.Field(default=False, description="Whether the content has been crawled")

    @staticmethod
    def content_path(novel_id: str, serial: int) -> str:
        """Content file path, addressable without loading the row."""
        return f"novels/{novel_id}/chapters/{serial:06}.zst"

    @staticmethod
    def paraphrased_path(
        novel_id: str, serial: int, language: Optional[str] = None
    ) -> str:
        """Paraphrased content file path, stored separately from the original."""
        if language:
            lang = language.value if hasattr(language, "value") else str(language)
            return f"novels/{novel_id}/chapters/{serial:06}.{lang}.paraphrased.zst"
        return f"novels/{novel_id}/chapters/{serial:06}.paraphrased.zst"

    @computed_field  # type: ignore[misc]
    @property
    def content_file(self) -> str:
        """Content file path"""
        return Chapter.content_path(self.novel_id, self.serial)

    @computed_field  # type: ignore[misc]
    @property
    def is_available(self) -> bool:
        """Content file is available"""
        return ctx.files.exists(self.content_file)

    @computed_field  # type: ignore[misc]
    @property
    def has_paraphrased(self) -> bool:
        """Paraphrased content file is available"""
        return ctx.files.exists(Chapter.paraphrased_path(self.novel_id, self.serial))

    @computed_field  # type: ignore[misc]
    @property
    def translated_languages(self) -> List[str]:
        """Languages with an available translation for this chapter"""
        return list(self.__dict__.get("_translated_languages") or [])

    @computed_field  # type: ignore[misc]
    @property
    def has_translated_paraphrased(self) -> bool:
        """Whether a translated+paraphrased (transphrased) version is available"""
        return bool(self.__dict__.get("_has_translated_paraphrased", False))


class ChapterTranslation(BaseTable, table=True):
    __tablename__ = "chapter_translations"  # type: ignore
    __table_args__ = (
        sa.UniqueConstraint("novel_id", "chapter_serial", "language"),
        sa.Index("ix_chapter_translation_lookup", "novel_id", "chapter_serial", "language"),
    )

    novel_id: str = sa.Field(foreign_key="novels.id", ondelete="CASCADE")
    chapter_serial: int = sa.Field(description="Chapter serial number within the novel")
    language: str = sa.Field(description="Target language code, e.g. 'fr'")
    chapter_title: str = sa.Field(description="Translated title of the chapter")
    content_hash: str = sa.Field(description="SHA256 of original content for cache invalidation")

    @computed_field  # type: ignore[misc]
    @property
    def content_file(self) -> str:
        """Translation content file path"""
        return f"novels/{self.novel_id}/chapters/{self.chapter_serial:06}.{self.language}.zst"

    @computed_field  # type: ignore[misc]
    @property
    def is_available(self) -> bool:
        """Translation content file is available"""
        return ctx.files.exists(self.content_file)


class MergedChapter(BaseTable, table=True):
    __tablename__ = "merged_chapters"  # type: ignore
    __table_args__ = (
        sa.UniqueConstraint("novel_id", "serial"),
        sa.Index("ix_merged_chapter_novel_id", "novel_id"),
        sa.Index("ix_merged_chapter_novel_serial", "novel_id", "serial"),
    )

    novel_id: str = sa.Field(foreign_key="novels.id", ondelete="CASCADE")
    serial: int = sa.Field(description="Logical serial number of the merged chapter")
    title: str = sa.Field(description="Detected title of the merged chapter")
    source_start_serial: int = sa.Field(description="First raw section serial included")
    source_end_serial: int = sa.Field(description="Last raw section serial included")
    source_spans: List[Dict[str, Any]] = sa.Field(
        default=[],
        sa_type=sa.JSON,
        description="Provenance spans mapping back to raw sections",
    )
    stitched_seams: int = sa.Field(
        default=0,
        description="Number of mid-sentence/mid-paragraph seams healed across raw sections",
    )
    word_count: int = sa.Field(default=0, description="Approximate word count")
    content_hash: str = sa.Field(default="", description="SHA256 hash of merged HTML content")
    warnings: List[str] = sa.Field(
        default=[],
        sa_type=sa.JSON,
        description="Detection anomalies or warnings for user review",
    )

    @staticmethod
    def content_path(novel_id: str, serial: int) -> str:
        """Merged chapter content file path."""
        return f"novels/{novel_id}/merged/{serial:06}.zst"

    @staticmethod
    def paraphrased_path(
        novel_id: str, serial: int, language: Optional[str] = None
    ) -> str:
        """Paraphrased merged chapter content file path."""
        if language:
            lang = language.value if hasattr(language, "value") else str(language)
            return f"novels/{novel_id}/merged/{serial:06}.{lang}.paraphrased.zst"
        return f"novels/{novel_id}/merged/{serial:06}.paraphrased.zst"

    @computed_field  # type: ignore[misc]
    @property
    def content_file(self) -> str:
        """Merged content file path"""
        return MergedChapter.content_path(self.novel_id, self.serial)

    @computed_field  # type: ignore[misc]
    @property
    def is_available(self) -> bool:
        """Merged content file is available"""
        return ctx.files.exists(self.content_file)

    @computed_field  # type: ignore[misc]
    @property
    def has_paraphrased(self) -> bool:
        """Paraphrased merged content file is available"""
        return ctx.files.exists(MergedChapter.paraphrased_path(self.novel_id, self.serial))

    @computed_field  # type: ignore[misc]
    @property
    def translated_languages(self) -> List[str]:
        """Languages with an available translation for this merged chapter"""
        return list(self.__dict__.get("_translated_languages") or [])

    @computed_field  # type: ignore[misc]
    @property
    def has_translated_paraphrased(self) -> bool:
        """Whether a translated+paraphrased (transphrased) version is available"""
        return bool(self.__dict__.get("_has_translated_paraphrased", False))


class MergedChapterTranslation(BaseTable, table=True):
    __tablename__ = "merged_chapter_translations"  # type: ignore
    __table_args__ = (
        sa.UniqueConstraint("novel_id", "merged_serial", "language"),
        sa.Index(
            "ix_merged_chapter_translation_lookup",
            "novel_id",
            "merged_serial",
            "language",
        ),
    )

    novel_id: str = sa.Field(foreign_key="novels.id", ondelete="CASCADE")
    merged_serial: int = sa.Field(description="Merged chapter serial number within the novel")
    language: str = sa.Field(description="Target language code, e.g. 'en', 'id'")
    chapter_title: str = sa.Field(description="Translated title of the merged chapter")
    content_hash: str = sa.Field(description="SHA256 of merged original content for cache invalidation")

    @computed_field  # type: ignore[misc]
    @property
    def content_file(self) -> str:
        """Translated merged chapter content file path"""
        return f"novels/{self.novel_id}/merged/{self.merged_serial:06}.{self.language}.zst"

    @computed_field  # type: ignore[misc]
    @property
    def is_available(self) -> bool:
        """Translated merged chapter content file is available"""
        return ctx.files.exists(self.content_file)
