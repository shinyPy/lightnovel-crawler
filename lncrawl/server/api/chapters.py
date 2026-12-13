from typing import List, Literal, Optional

from fastapi import APIRouter, HTTPException, Path, Query, Security

from ...context import ctx
from ...dao import ActivityType, Chapter, ChapterImage, Job, LanguageCode, MergedChapter, User
from ...exceptions import ServerErrors
from ..models import PrepareChapterResponse, ReadChapterResponse, ReadMergedChapterResponse
from ..security import ensure_user

# The root router
router = APIRouter()


@router.get(
    "/merged/{merged_id}/read",
    summary="Get merged chapter content for reading",
)
def read_merged_chapter(
    merged_id: str = Path(),
    user: User = Security(ensure_user),
    version: Optional[Literal["original", "paraphrased"]] = Query(
        default=None,
        description="Which version of the merged chapter to return ('original' or 'paraphrased')",
    ),
) -> ReadMergedChapterResponse:
    return ctx.merged_chapters.read(user, merged_id, version=version)


@router.post(
    "/merged/{merged_id}/paraphrase",
    summary="Create a job to AI-paraphrase a merged chapter",
)
def paraphrase_merged_chapter(
    user: User = Security(ensure_user),
    merged_id: str = Path(),
    force: bool = Query(
        default=False,
        description="Regenerate even if a paraphrased version already exists",
    ),
) -> Job:
    fresh_user = ctx.users.get(user.id)
    chapter = ctx.merged_chapters.get(merged_id)
    try:
        ctx.paraphraser.resolve_provider_config(fresh_user, novel_id=chapter.novel_id)
    except ValueError as err:
        raise HTTPException(status_code=400, detail=str(err)) from err

    if not chapter.is_available:
        raise HTTPException(status_code=400, detail="Merged chapter content is not available.")

    existing = ctx.jobs.get_chapter_paraphrase_job(user.id, merged_id, None)
    if existing:
        return existing

    return ctx.jobs.paraphrase_merged_chapter(
        fresh_user,
        merged_id,
        force=force,
    )


@router.post(
    "/merged/{merged_id}/prepare",
    summary="Idempotently prepare (paraphrase) a merged chapter in the background",
)
def prepare_merged_chapter(
    user: User = Security(ensure_user),
    merged_id: str = Path(),
    paraphrase: bool = Query(
        default=True,
        description="Also queue an AI paraphrase job if not already paraphrased",
    ),
) -> PrepareChapterResponse:
    fresh_user = ctx.users.get(user.id)
    chapter = ctx.merged_chapters.get(merged_id)
    is_available = chapter.is_available
    paraphrased_path = MergedChapter.paraphrased_path(chapter.novel_id, chapter.serial)
    has_paraphrased = ctx.files.exists(paraphrased_path)

    paraphrase_job: Optional[Job] = None
    paraphrase_skipped_reason: Optional[str] = None

    if paraphrase and is_available and not has_paraphrased:
        try:
            ctx.paraphraser.resolve_provider_config(fresh_user, novel_id=chapter.novel_id)
        except ValueError as err:
            paraphrase_skipped_reason = str(err)
        else:
            existing = ctx.jobs.get_chapter_paraphrase_job(user.id, merged_id, None)
            if existing:
                paraphrase_job = existing
            else:
                paraphrase_job = ctx.jobs.paraphrase_merged_chapter(
                    fresh_user,
                    merged_id,
                    force=False,
                )

    return PrepareChapterResponse(
        chapter_id=merged_id,
        is_available=is_available,
        has_paraphrased=has_paraphrased,
        fetch_job=None,
        paraphrase_job=paraphrase_job,
        paraphrase_skipped_reason=paraphrase_skipped_reason,
    )


@router.get("/{chapter_id}", summary="Returns a chapter details")
def get_chapter(
    chapter_id: str = Path(),
    language: Optional[LanguageCode] = Query(
        default=None,
        description="Target language code, e.g. 'fr', 'zh-CN'",
    ),
) -> Chapter:
    return ctx.chapters.get_translated(chapter_id, language)


@router.get("/{chapter_id}/images", summary="Gets list of chapter images")
async def get_chapter_images(
    chapter_id: str = Path(),
    available_only: bool = Query(default=False, description="List only available images"),
) -> List[ChapterImage]:
    return ctx.images.list(
        chapter_id=chapter_id,
        is_crawled=available_only,
    )


@router.get("/{chapter_id}/read", summary="Get chapter content for reading")
def read_chapter(
    chapter_id: str = Path(),
    user: User = Security(ensure_user),
    language: Optional[LanguageCode] = Query(
        default=None,
        description="Target language code, e.g. 'fr', 'zh-CN'",
    ),
    auto_fetch: Optional[bool] = Query(
        default=None,
        description="Fetch content automatically if not available",
    ),
    version: Optional[Literal["original", "paraphrased"]] = Query(
        default=None,
        description="Which version of the chapter to return ('original' or 'paraphrased')",
    ),
) -> ReadChapterResponse:
    ctx.activity.record(user.id, ActivityType.CHAPTER, chapter_id)
    if language:
        ctx.activity.record(user.id, ActivityType.CHAPTER_TRANSLATION, chapter_id)
    return ctx.chapters.read(
        user,
        chapter_id,
        language=language,
        auto_fetch=auto_fetch,
        version=version,
    )


@router.get("/{chapter_id}/fetch", summary="Create a job to fetch chapter content")
def fetch_chapter(
    user: User = Security(ensure_user),
    chapter_id: str = Path(),
    force: bool = Query(
        default=False,
        description="Force creating a new fetch job to re-download the chapter from source",
    ),
) -> Job:
    job = ctx.jobs.get_chapter_job(user.id, chapter_id)
    if force and job and job.is_done:
        job = None
    if not job:
        job = ctx.jobs.fetch_chapter(user, chapter_id)
    return job


@router.get("/{chapter_id}/translate", summary="Create a job to translate chapter content")
def translate_chapter(
    user: User = Security(ensure_user),
    chapter_id: str = Path(),
    language: LanguageCode = Query(description="Target language code, e.g. 'fr', 'zh-CN'"),
) -> Job:
    if not ctx.config.translator.enabled:
        raise ServerErrors.translation_disabled
    if not ctx.tier.translation_enabled(user):
        raise ServerErrors.tier_not_allowed
    job = ctx.jobs.get_chapter_translation_job(user.id, chapter_id, language)
    if not job:
        job = ctx.jobs.translate_chapter(user, chapter_id, language)
    return job


@router.post("/{chapter_id}/paraphrase", summary="Create a job to AI-paraphrase chapter content")
def paraphrase_chapter(
    user: User = Security(ensure_user),
    chapter_id: str = Path(),
    language: Optional[LanguageCode] = Query(
        default=None,
        description="Optional translated language code to paraphrase",
    ),
    force: bool = Query(
        default=False,
        description="Regenerate even if a paraphrased version already exists",
    ),
) -> Job:
    fresh_user = ctx.users.get(user.id)
    chapter = ctx.chapters.get(chapter_id)
    try:
        ctx.paraphraser.resolve_provider_config(fresh_user, novel_id=chapter.novel_id)
    except ValueError as err:
        raise HTTPException(status_code=400, detail=str(err)) from err

    if not language and not chapter.is_available:
        raise HTTPException(status_code=400, detail="Chapter content is not downloaded yet.")

    existing = ctx.jobs.get_chapter_paraphrase_job(user.id, chapter_id, language)
    if existing:
        return existing

    return ctx.jobs.paraphrase_chapter(
        fresh_user,
        chapter_id,
        language=language,
        force=force,
    )


@router.post(
    "/{chapter_id}/prepare",
    summary="Idempotently prefetch and paraphrase a chapter in the background",
)
def prepare_chapter(
    user: User = Security(ensure_user),
    chapter_id: str = Path(),
    language: Optional[LanguageCode] = Query(
        default=None,
        description="Optional translated language code to prepare",
    ),
    paraphrase: bool = Query(
        default=True,
        description="Also queue an AI paraphrase job (chained after fetch if needed)",
    ),
) -> PrepareChapterResponse:
    fresh_user = ctx.users.get(user.id)
    chapter = ctx.chapters.get(chapter_id)

    is_available = chapter.is_available
    fetch_job: Optional[Job] = None
    if not is_available:
        existing_fetch = ctx.jobs.get_chapter_job(user.id, chapter_id)
        if existing_fetch and not existing_fetch.is_done:
            fetch_job = existing_fetch
        else:
            fetch_job = ctx.jobs.fetch_chapter(fresh_user, chapter_id)

    paraphrased_path = Chapter.paraphrased_path(chapter.novel_id, chapter.serial, language)
    has_paraphrased = ctx.files.exists(paraphrased_path)

    paraphrase_job: Optional[Job] = None
    paraphrase_skipped_reason: Optional[str] = None

    if paraphrase and not has_paraphrased:
        try:
            ctx.paraphraser.resolve_provider_config(fresh_user, novel_id=chapter.novel_id)
        except ValueError as err:
            paraphrase_skipped_reason = str(err)
        else:
            existing_para = ctx.jobs.get_chapter_paraphrase_job(user.id, chapter_id, language)
            if existing_para:
                paraphrase_job = existing_para
            else:
                paraphrase_job = ctx.jobs.paraphrase_chapter(
                    fresh_user,
                    chapter_id,
                    language=language,
                    force=False,
                    depends_on=fetch_job.id if fetch_job else None,
                )

    return PrepareChapterResponse(
        chapter_id=chapter_id,
        is_available=is_available,
        has_paraphrased=has_paraphrased,
        fetch_job=fetch_job,
        paraphrase_job=paraphrase_job,
        paraphrase_skipped_reason=paraphrase_skipped_reason,
    )
