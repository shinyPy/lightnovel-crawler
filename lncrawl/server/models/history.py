from typing import Optional

from pydantic import BaseModel, Field

from ...dao import Novel


class ContinueReadingResponse(BaseModel):
    chapter_id: Optional[str] = Field(
        description="Chapter to (re)start reading from; None if the novel has no chapters"
    )
    has_history: bool = Field(description="Whether the user has read any chapter of this novel")


class ReadHistoryNovel(BaseModel):
    novel: Novel = Field(description="The novel that was read")
    last_read_at: int = Field(description="Timestamp of the most recent read chapter")
    last_chapter_id: Optional[str] = Field(
        default=None, description="Most recently read chapter; resume target for the reader"
    )
    read_count: int = Field(description="Number of chapters of this novel the user has read")


class ReadingProgressUpdate(BaseModel):
    chapter_id: str = Field(description="Chapter or merged chapter id")
    is_merged: bool = Field(default=False, description="Whether chapter_id refers to a merged chapter")
    chapter_serial: Optional[int] = Field(default=None, description="Chapter serial number")
    chapter_title: Optional[str] = Field(default=None, description="Chapter title")
    version: str = Field(default="paraphrased", description="Active version: paraphrased or original")
    language: Optional[str] = Field(default=None, description="Active reading language code (None for original)")
    block_index: int = Field(default=0, ge=0, description="Anchor paragraph/block index inside reader prose")
    block_offset_ratio: float = Field(
        default=0.0, ge=0.0, le=1.0, description="Offset ratio within the anchor block"
    )
    scroll_percent: float = Field(
        default=0.0, ge=0.0, le=1.0, description="Overall scroll percentage (0..1)"
    )
    updated_at: Optional[int] = Field(
        default=None, description="Client timestamp in epoch ms for conflict resolution"
    )


class ReadingProgressItem(BaseModel):
    novel_id: str
    chapter_id: str
    is_merged: bool = False
    chapter_serial: Optional[int] = None
    chapter_title: Optional[str] = None
    version: str = "paraphrased"
    language: Optional[str] = None
    block_index: int = 0
    block_offset_ratio: float = 0.0
    scroll_percent: float = 0.0
    updated_at: int


class ContinueReadingEntry(ReadingProgressItem):
    novel: Novel = Field(description="The novel being read")
