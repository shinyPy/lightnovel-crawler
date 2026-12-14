from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from ...dao import Chapter, Job, MergedChapter, Novel


class ReadChapterResponse(BaseModel):
    novel: Novel = Field(description="Novel details")
    chapter: Chapter = Field(description="Chapter details")
    job: Optional[Job] = Field(description="Job details")
    content: Optional[str] = Field(description="Chapter content")
    next_id: Optional[str] = Field(description="Next chapter id")
    previous_id: Optional[str] = Field(description="Previous chapter id")
    language: Optional[str] = Field(description="Current content language code (None if original)")
    word_count: Optional[int] = Field(description="Word count of the current content")
    translation_engine: Optional[str] = Field(
        default=None,
        description="Translator engine that produced the current translation (None if original)",
    )
    is_localized: bool = Field(
        default=False,
        description="Whether the current translation was produced in 1-pass AI localize mode",
    )
    has_paraphrased: bool = Field(
        default=False,
        description="Whether a paraphrased version of this chapter exists",
    )
    is_paraphrased: bool = Field(
        default=False,
        description="Whether the returned content is the paraphrased version",
    )
    paraphrase_job: Optional[Job] = Field(
        default=None,
        description="Active background paraphrase job for this chapter, if any",
    )


class MergeChaptersRequest(BaseModel):
    start_serial: Optional[int] = Field(
        default=None,
        ge=1,
        description="Optional first raw section serial to include",
    )
    end_serial: Optional[int] = Field(
        default=None,
        ge=1,
        description="Optional last raw section serial to include",
    )


class MergedChapterPreviewItem(BaseModel):
    serial: int = Field(description="Proposed logical chapter serial")
    title: str = Field(description="Detected chapter title")
    detected_number: Optional[int] = Field(
        default=None,
        description="Parsed chapter number if a numbered heading was detected",
    )
    source_start_serial: int = Field(description="First raw section serial")
    source_end_serial: int = Field(description="Last raw section serial")
    source_spans: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="Provenance spans from raw sections",
    )
    stitched_seams: int = Field(default=0, description="Mid-sentence/paragraph seams healed")
    word_count: int = Field(default=0, description="Approximate word count")
    warnings: List[str] = Field(default_factory=list, description="Detection warnings")
    snippet: str = Field(default="", description="Opening text preview of the merged chapter")
    has_paraphrased: bool = Field(
        default=False,
        description="Whether a paraphrased track will be carried over from paraphrased raw sections",
    )


class MergeChaptersPreviewResponse(BaseModel):
    scanned_sections: int = Field(description="Number of crawled raw sections scanned")
    skipped_sections: int = Field(
        default=0,
        description="Number of un-downloaded/empty sections skipped in range",
    )
    detected_chapters: int = Field(description="Number of merged chapters detected")
    total_stitched_seams: int = Field(default=0, description="Total seams stitched")
    total_warnings: int = Field(default=0, description="Total warnings across chapters")
    items: List[MergedChapterPreviewItem] = Field(default_factory=list)


class ReadMergedChapterResponse(BaseModel):
    novel: Novel = Field(description="Novel details")
    chapter: MergedChapter = Field(description="Merged chapter details")
    job: Optional[Job] = Field(
        default=None,
        description="Active background translation job for this merged chapter, if any",
    )
    content: Optional[str] = Field(default=None, description="Merged chapter HTML content")
    next_id: Optional[str] = Field(default=None, description="Next merged chapter id")
    previous_id: Optional[str] = Field(default=None, description="Previous merged chapter id")
    language: Optional[str] = Field(
        default=None,
        description="Current content language code (None if original)",
    )
    translation_engine: Optional[str] = Field(
        default=None,
        description="Translator engine that produced the current translation (None if original)",
    )
    is_localized: bool = Field(
        default=False,
        description="Whether the current translation was produced in 1-pass AI localize mode",
    )
    word_count: int = Field(default=0, description="Word count of the merged content")
    has_paraphrased: bool = Field(
        default=False,
        description="Whether a paraphrased version of this merged chapter exists",
    )
    is_paraphrased: bool = Field(
        default=False,
        description="Whether the returned content is the paraphrased version",
    )
    paraphrase_job: Optional[Job] = Field(
        default=None,
        description="Active background paraphrase job for this merged chapter, if any",
    )


class PrepareChapterResponse(BaseModel):
    chapter_id: str = Field(description="Prepared chapter (or merged chapter) id")
    is_available: bool = Field(description="Whether raw chapter content is already downloaded")
    has_translation: bool = Field(
        default=False,
        description="Whether translated content already exists for the requested language",
    )
    is_localized: bool = Field(
        default=False,
        description="Whether existing or queued translation is 1-pass AI-localized",
    )
    has_paraphrased: bool = Field(description="Whether paraphrased content already exists")
    fetch_job: Optional[Job] = Field(
        default=None,
        description="Active fetch job if the chapter is being downloaded",
    )
    translate_job: Optional[Job] = Field(
        default=None,
        description="Active or queued translation job (may depend on fetch_job)",
    )
    translate_skipped_reason: Optional[str] = Field(
        default=None,
        description="Reason translation was skipped (e.g. engine not configured)",
    )
    paraphrase_job: Optional[Job] = Field(
        default=None,
        description="Active or queued paraphrase job (may depend on fetch_job or translate_job)",
    )
    paraphrase_skipped_reason: Optional[str] = Field(
        default=None,
        description="Reason paraphrasing was skipped (e.g. provider not configured or 1-pass localized)",
    )
