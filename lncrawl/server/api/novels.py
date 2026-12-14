from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Body, HTTPException, Path, Query, Security
from pydantic import BaseModel, Field

from ...context import ctx
from ...dao import (
    ActivityType,
    Artifact,
    Chapter,
    LanguageCode,
    MergedChapter,
    Novel,
    NovelSort,
    User,
    Volume,
)
from ...exceptions import ServerErrors
from ..models import (
    MergeChaptersPreviewResponse,
    MergeChaptersRequest,
    Paginated,
    UpdateRequest,
)
from ...services.paraphraser import DEFAULT_SYSTEM_PROMPT, PROVIDER_PRESETS
from .settings import ParaphraseSettingsUpdateRequest, TranslationSettingsUpdateRequest
from ..security import ensure_admin, ensure_user

# The root router
router = APIRouter()


@router.get(
    "s",
    summary="Returns a list of novels",
)
def list_novels(
    search: str = Query(default="", help="Search query"),
    offset: int = Query(default=0, help="Offset"),
    limit: int = Query(default=20, le=100, help="Limit"),
    domain: str = Query(default="", help="Domain name"),
    language: Optional[LanguageCode] = Query(default=None, help="Language code"),
    tags: List[str] = Query(default=[], help="Match novels having all of these tags"),
    manga: Optional[bool] = Query(default=None, help="Filter manga/comic entries"),
    mtl: Optional[bool] = Query(default=None, help="Filter machine-translated entries"),
    min_chapters: int = Query(default=0, ge=0, help="Minimum chapter count"),
    sort: NovelSort = Query(default=NovelSort.updated, help="Sort order"),
) -> Paginated[Novel]:
    return ctx.novels.list(
        limit=limit,
        offset=offset,
        search=search.strip(),
        domain=domain.strip(),
        language=language.value if language else None,
        tags=[t.strip() for t in tags if t.strip()],
        manga=manga,
        mtl=mtl,
        min_chapters=min_chapters,
        sort=sort,
    )


@router.get(
    "/domains",
    summary="Returns a list of sources that are used in available novels",
)
def list_sources() -> Dict[str, int]:
    return ctx.novels.list_domains()


@router.get(
    "/tags",
    summary="Returns tags used across available novels with their counts",
)
def list_tags() -> Dict[str, int]:
    return ctx.novels.list_tags()


@router.get(
    "/wtrlab/search",
    summary="Searches WTR-Lab series to link a fandom/novel glossary",
)
def search_wtrlab_novels(
    q: str = Query(min_length=1, description="Search query (novel title)"),
    user: User = Security(ensure_user),
) -> List[Dict[str, Any]]:
    return ctx.novels.search_wtrlab(q)


@router.get("/{novel_id}", summary="Returns a novel")
def get_novel(
    novel_id: str = Path(),
    language: Optional[LanguageCode] = Query(default=None),
    user: User = Security(ensure_user),
) -> Novel:
    ctx.activity.record(user.id, ActivityType.NOVEL, novel_id)
    if language:
        ctx.activity.record(user.id, ActivityType.NOVEL_TRANSLATION, novel_id)
    return ctx.novels.get(novel_id, language)


@router.get("/{novel_id}/languages", summary="Gets available translation languages")
def get_novel_languages(
    novel_id: str = Path(),
) -> List[LanguageCode]:
    return ctx.novels.list_translation_languages(novel_id)


@router.get("/{novel_id}/volumes", summary="Gets volumes")
async def get_novel_volumes(
    novel_id: str = Path(),
    language: Optional[LanguageCode] = Query(default=None),
) -> List[Volume]:
    return ctx.volumes.list(novel_id, language)


@router.get("/{novel_id}/chapters", summary="Gets all chapters")
async def get_novel_chapters(
    novel_id: str = Path(),
    offset: int = Query(default=0),
    limit: int = Query(default=20, le=100),
    language: Optional[LanguageCode] = Query(default=None),
) -> Paginated[Chapter]:
    return ctx.chapters.list_page(
        limit=limit,
        offset=offset,
        novel_id=novel_id,
        language=language,
    )


@router.get("/{novel_id}/merged-chapters", summary="Gets virtual merged chapters")
async def get_novel_merged_chapters(
    novel_id: str = Path(),
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=50, le=200),
    language: Optional[LanguageCode] = Query(default=None),
) -> Paginated[MergedChapter]:
    return ctx.merged_chapters.list_page(
        novel_id=novel_id,
        offset=offset,
        limit=limit,
        language=language,
    )


@router.post(
    "/{novel_id}/merged-chapters/preview",
    summary="Dry-run auto-detection of chapter headings across crawled sections",
    dependencies=[Security(ensure_user)],
)
def preview_novel_merged_chapters(
    novel_id: str = Path(),
    body: Optional[MergeChaptersRequest] = Body(default=None),
) -> MergeChaptersPreviewResponse:
    req = body or MergeChaptersRequest()
    return ctx.merged_chapters.preview(
        novel_id=novel_id,
        start_serial=req.start_serial,
        end_serial=req.end_serial,
    )


@router.post(
    "/{novel_id}/merged-chapters/apply",
    summary="Materialize merged chapters into the non-destructive merged layer",
    dependencies=[Security(ensure_user)],
)
def apply_novel_merged_chapters(
    novel_id: str = Path(),
    body: Optional[MergeChaptersRequest] = Body(default=None),
) -> List[MergedChapter]:
    req = body or MergeChaptersRequest()
    return ctx.merged_chapters.apply(
        novel_id=novel_id,
        start_serial=req.start_serial,
        end_serial=req.end_serial,
    )


@router.delete(
    "/{novel_id}/merged-chapters",
    summary="Clears all merged chapters for a novel without touching raw chapters",
    dependencies=[Security(ensure_user)],
)
def clear_novel_merged_chapters(
    novel_id: str = Path(),
) -> Dict[str, int]:
    deleted = ctx.merged_chapters.clear(novel_id)
    return {"deleted": deleted}


@router.get(
    "/{novel_id}/paraphrase-settings",
    summary="Get effective AI Editor / Paraphrasing settings for a specific novel",
)
def get_novel_paraphrase_settings(
    novel_id: str = Path(),
    user: User = Security(ensure_user),
) -> Dict[str, Any]:
    ctx.novels.get(novel_id)
    fresh_user = ctx.users.get(user.id)
    return ctx.paraphraser.get_user_settings_public(fresh_user, novel_id=novel_id)


@router.put(
    "/{novel_id}/paraphrase-settings",
    summary="Save per-novel AI Editor / Paraphrasing settings override",
)
def put_novel_paraphrase_settings(
    novel_id: str = Path(),
    user: User = Security(ensure_user),
    body: ParaphraseSettingsUpdateRequest = Body(),
) -> Dict[str, Any]:
    ctx.novels.get(novel_id)
    fresh_user = ctx.users.get(user.id)
    current = ctx.paraphraser.get_user_settings_raw(fresh_user, novel_id=novel_id)

    provider = body.provider or current["provider"]
    if provider not in PROVIDER_PRESETS:
        raise HTTPException(status_code=400, detail=f"Unknown LLM provider: {provider}")
    preset = PROVIDER_PRESETS[provider]

    models = dict(current["models"])
    base_urls = dict(current["base_urls"])

    if body.model is not None:
        cleaned_model = body.model.strip()
        if cleaned_model:
            models[provider] = cleaned_model
        else:
            models.pop(provider, None)

    if body.base_url is not None:
        cleaned_url = body.base_url.strip().rstrip("/")
        if cleaned_url:
            base_urls[provider] = cleaned_url
        else:
            base_urls.pop(provider, None)

    # API keys are always stored per-user (never on the shared novel row)
    if body.clear_api_key or (body.api_key is not None and body.api_key.strip()):
        user_raw = ctx.paraphraser.get_user_settings_raw(fresh_user)
        user_keys = dict(user_raw["api_keys"])
        if body.clear_api_key:
            user_keys.pop(provider, None)
        elif body.api_key is not None and body.api_key.strip():
            user_keys[provider] = body.api_key.strip()
        user_stored = dict((fresh_user.extra or {}).get("paraphrase_settings") or {})
        user_stored["api_keys"] = user_keys
        ctx.users.update(user.id, UpdateRequest(extra={"paraphrase_settings": user_stored}))
        fresh_user = ctx.users.get(user.id)

    system_prompt = (
        body.system_prompt.strip()
        if body.system_prompt is not None and body.system_prompt.strip()
        else (DEFAULT_SYSTEM_PROMPT if body.system_prompt is not None else current["system_prompt"])
    )

    novel_override = {
        "provider": provider,
        "model": models.get(provider, preset.default_model),
        "base_url": base_urls.get(provider, preset.default_base_url),
        "models": models,
        "base_urls": base_urls,
        "system_prompt": system_prompt,
        "temperature": (
            float(body.temperature) if body.temperature is not None else current["temperature"]
        ),
        "max_chunk_chars": (
            int(body.max_chunk_chars)
            if body.max_chunk_chars is not None
            else current["max_chunk_chars"]
        ),
    }

    ctx.paraphraser.save_novel_settings(novel_id, novel_override)
    return ctx.paraphraser.get_user_settings_public(fresh_user, novel_id=novel_id)


@router.delete(
    "/{novel_id}/paraphrase-settings",
    summary="Reset a novel's AI Editor settings back to global defaults",
)
def reset_novel_paraphrase_settings(
    novel_id: str = Path(),
    user: User = Security(ensure_user),
) -> Dict[str, Any]:
    ctx.novels.get(novel_id)
    ctx.paraphraser.save_novel_settings(novel_id, None)
    fresh_user = ctx.users.get(user.id)
    return ctx.paraphraser.get_user_settings_public(fresh_user, novel_id=novel_id)


@router.get(
    "/{novel_id}/translation-settings",
    summary="Get effective Translation settings for a specific novel",
)
def get_novel_translation_settings(
    novel_id: str = Path(),
    user: User = Security(ensure_user),
) -> Dict[str, Any]:
    ctx.novels.get(novel_id)
    fresh_user = ctx.users.get(user.id)
    return ctx.paraphraser.get_translation_settings_public(fresh_user, novel_id=novel_id)


@router.put(
    "/{novel_id}/translation-settings",
    summary="Save per-novel Translation settings override",
)
def put_novel_translation_settings(
    novel_id: str = Path(),
    user: User = Security(ensure_user),
    body: TranslationSettingsUpdateRequest = Body(),
) -> Dict[str, Any]:
    ctx.novels.get(novel_id)
    fresh_user = ctx.users.get(user.id)
    current = ctx.paraphraser.get_translation_settings_raw(fresh_user, novel_id=novel_id)

    engine = body.engine or current["engine"]
    if engine not in ("auto", "llm", "embedded"):
        raise HTTPException(status_code=400, detail=f"Unknown translation engine: {engine}")

    mode = body.mode or current["mode"]
    if mode not in ("localize", "literal"):
        raise HTTPException(status_code=400, detail=f"Unknown translation mode: {mode}")

    provider = body.provider or current["provider"]
    if provider not in PROVIDER_PRESETS:
        raise HTTPException(status_code=400, detail=f"Unknown LLM provider: {provider}")
    preset = PROVIDER_PRESETS[provider]

    models = dict(current["models"])
    base_urls = dict(current["base_urls"])
    if body.model is not None:
        cleaned_model = body.model.strip()
        if cleaned_model:
            models[provider] = cleaned_model
        else:
            models.pop(provider, None)
    if body.base_url is not None:
        cleaned_url = body.base_url.strip().rstrip("/")
        if cleaned_url:
            base_urls[provider] = cleaned_url
        else:
            base_urls.pop(provider, None)

    system_prompt = (
        body.system_prompt.strip()
        if body.system_prompt is not None
        else current["system_prompt"]
    )

    novel_override = {
        "engine": engine,
        "mode": mode,
        "default_target_language": (
            body.default_target_language
            if body.default_target_language is not None
            else current["default_target_language"]
        ),
        "inherit_paraphrase_model": (
            bool(body.inherit_paraphrase_model)
            if body.inherit_paraphrase_model is not None
            else current["inherit_paraphrase_model"]
        ),
        "auto_extract_glossary": (
            bool(body.auto_extract_glossary)
            if body.auto_extract_glossary is not None
            else current["auto_extract_glossary"]
        ),
        "provider": provider,
        "model": models.get(provider, preset.default_model),
        "base_url": base_urls.get(provider, preset.default_base_url),
        "models": models,
        "base_urls": base_urls,
        "system_prompt": system_prompt,
        "temperature": (
            float(body.temperature) if body.temperature is not None else current["temperature"]
        ),
        "max_chunk_chars": (
            int(body.max_chunk_chars)
            if body.max_chunk_chars is not None
            else current["max_chunk_chars"]
        ),
    }

    ctx.paraphraser.save_novel_translation_settings(novel_id, novel_override)
    return ctx.paraphraser.get_translation_settings_public(fresh_user, novel_id=novel_id)


@router.delete(
    "/{novel_id}/translation-settings",
    summary="Reset a novel's Translation settings back to global defaults",
)
def reset_novel_translation_settings(
    novel_id: str = Path(),
    user: User = Security(ensure_user),
) -> Dict[str, Any]:
    ctx.novels.get(novel_id)
    ctx.paraphraser.save_novel_translation_settings(novel_id, None)
    fresh_user = ctx.users.get(user.id)
    return ctx.paraphraser.get_translation_settings_public(fresh_user, novel_id=novel_id)


@router.post(
    "/{novel_id}/translate",
    summary="Create a job to translate novel metadata (title, author, synopsis)",
)
def translate_novel_metadata(
    novel_id: str = Path(),
    user: User = Security(ensure_user),
    language: LanguageCode = Query(description="Target language code, e.g. 'en', 'id'"),
    force: bool = Query(default=False, description="Regenerate even if translation exists"),
):
    fresh_user = ctx.users.get(user.id)
    ctx.novels.get(novel_id)
    try:
        resolved = ctx.paraphraser.resolve_translation_config(fresh_user, novel_id=novel_id)
    except ValueError as err:
        raise HTTPException(status_code=400, detail=str(err)) from err

    if resolved["engine"] == "embedded":
        if not ctx.config.translator.enabled:
            raise ServerErrors.translation_disabled
        if not ctx.tier.translation_enabled(user):
            raise ServerErrors.tier_not_allowed

    return ctx.jobs.translate_novel(fresh_user, novel_id, language, force=force)


@router.get("/{novel_id}/artifacts", summary="Gets latest artifacts")
async def get_novel_artifacts(
    novel_id: str = Path(),
    language: Optional[LanguageCode] = Query(default=None),
    volume: Optional[int] = Query(default=None),
) -> List[Artifact]:
    return ctx.artifacts.list_latest(novel_id, language, volume)


@router.get("/{novel_id}/glossaries", summary="Gets translation glossaries by language")
def get_novel_glossaries(
    novel_id: str = Path(),
    language: Optional[LanguageCode] = Query(default=None),
) -> Dict[str, Dict[str, str]]:
    return ctx.novels.list_glossaries(novel_id, language)


@router.get(
    "/{novel_id}/glossary/options",
    summary="Gets community-voted translation options for a glossary term",
)
def get_novel_glossary_term_options(
    novel_id: str = Path(),
    term: str = Query(description="Raw source term (e.g. '李林')"),
    language: Optional[LanguageCode] = Query(default=None),
) -> Dict[str, Any]:
    return ctx.novels.get_glossary_term_options(novel_id, term, language)


class WtrLabLinkRequest(BaseModel):
    url_or_raw_id: str = Field(
        min_length=1,
        description="WTR-Lab novel URL (e.g. https://wtr-lab.com/en/serie-12345/...) or numeric raw_id",
    )
    mode: str = Field(
        default="highlight",
        description="'highlight' keeps source wording until overridden; 'replace' applies WTR-Lab defaults",
    )
    title: Optional[str] = Field(
        default=None,
        description="Optional WTR-Lab series title for display",
    )
    force_refresh: bool = Field(
        default=False,
        description="Bypass the in-memory WTR-Lab terms index cache",
    )


@router.get(
    "/{novel_id}/glossary/wtrlab-link",
    summary="Gets linked WTR-Lab glossary metadata for a novel",
)
def get_novel_wtrlab_glossary_link(
    novel_id: str = Path(),
    language: Optional[LanguageCode] = Query(default=None),
) -> Dict[str, Any]:
    return ctx.novels.get_wtrlab_glossary_link(novel_id, language)


@router.post(
    "/{novel_id}/glossary/wtrlab-link",
    summary="Links a WTR-Lab series (and its fandom/FF glossaries) to this novel",
)
def link_novel_wtrlab_glossary(
    novel_id: str = Path(),
    language: Optional[LanguageCode] = Query(default=None),
    body: WtrLabLinkRequest = Body(),
    user: User = Security(ensure_user),
) -> Dict[str, Any]:
    if not ctx.tier.translation_enabled(user):
        raise ServerErrors.tier_not_allowed
    try:
        return ctx.novels.link_wtrlab_glossary(
            novel_id,
            body.url_or_raw_id,
            language=language,
            mode=body.mode,
            title=body.title,
            force_refresh=body.force_refresh,
        )
    except ValueError as err:
        raise HTTPException(status_code=400, detail=str(err))


@router.delete(
    "/{novel_id}/glossary/wtrlab-link",
    summary="Unlinks WTR-Lab glossary from this novel (preserves manual overrides)",
)
def unlink_novel_wtrlab_glossary(
    novel_id: str = Path(),
    language: Optional[LanguageCode] = Query(default=None),
    user: User = Security(ensure_user),
) -> Dict[str, Any]:
    if not ctx.tier.translation_enabled(user):
        raise ServerErrors.tier_not_allowed
    return ctx.novels.unlink_wtrlab_glossary(novel_id, language)


@router.put("/{novel_id}/glossary", summary="Replaces the translation glossary of a language")
def update_novel_glossary(
    novel_id: str = Path(),
    language: LanguageCode = Query(),
    terms: Dict[str, str] = Body(),
    user: User = Security(ensure_user),
) -> Dict[str, str]:
    # Glossary terms are injected into translations, so editing is gated the
    # same way as requesting a translation.
    if not ctx.tier.translation_enabled(user):
        raise ServerErrors.tier_not_allowed
    return ctx.novels.update_glossary(novel_id, language, terms)


@router.get("/{novel_id}/recommended", summary="Gets recommended novels based on similarity")
def get_novel_recommended(
    novel_id: str = Path(),
    limit: int = Query(default=8, ge=4, le=20),
) -> List[Novel]:
    return ctx.recommendations.get(novel_id, limit)


@router.delete(
    "/{novel_id}",
    summary="Removes a novel, or only one translation of it when a language is given",
    dependencies=[Security(ensure_admin)],
)
def delete_novel(
    novel_id: str = Path(),
    language: Optional[LanguageCode] = Query(default=None),
) -> bool:
    ctx.novels.delete(novel_id, language)
    return True
