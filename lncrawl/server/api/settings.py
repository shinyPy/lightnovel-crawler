from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Body, HTTPException, Query, Security
from pydantic import BaseModel, Field

from ...context import ctx
from ...dao import NotificationItem, User
from ...server.models import LoginData, PutNotificationRequest, UpdateRequest
from ...services.paraphraser import DEFAULT_SYSTEM_PROMPT, PROVIDER_PRESETS
from ..security import ensure_user

# The root router
router = APIRouter()


class ParaphraseSettingsUpdateRequest(BaseModel):
    provider: Optional[str] = Field(default=None, description="Active LLM provider id")
    model: Optional[str] = Field(default=None, description="Model name for the active provider")
    base_url: Optional[str] = Field(default=None, description="Base URL for the active provider")
    api_key: Optional[str] = Field(
        default=None,
        description="API key to save for the active provider (omit or leave None to keep existing)",
    )
    clear_api_key: bool = Field(
        default=False,
        description="Remove the stored API key for the active provider",
    )
    system_prompt: Optional[str] = Field(default=None, description="Editorial system prompt")
    temperature: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    max_chunk_chars: Optional[int] = Field(default=None, ge=1500, le=48000)


class TranslationSettingsUpdateRequest(BaseModel):
    engine: Optional[str] = Field(
        default=None,
        description="Translation engine: 'auto', 'llm', or 'embedded'",
    )
    mode: Optional[str] = Field(
        default=None,
        description="LLM translation mode: 'localize' (1-pass) or 'literal' (2-stage)",
    )
    default_target_language: Optional[str] = Field(
        default=None,
        description="Default target language code (e.g. 'en', 'id')",
    )
    inherit_paraphrase_model: Optional[bool] = Field(
        default=None,
        description="Use the same provider and model as AI Editor (Paraphrase)",
    )
    auto_extract_glossary: Optional[bool] = Field(
        default=None,
        description="Automatically extract new proper nouns into the novel glossary during LLM translation",
    )
    provider: Optional[str] = Field(default=None, description="Dedicated translation LLM provider id")
    model: Optional[str] = Field(default=None, description="Dedicated translation model name")
    base_url: Optional[str] = Field(default=None, description="Dedicated translation base URL")
    system_prompt: Optional[str] = Field(
        default=None,
        description="Custom translation system prompt (empty string resets to mode default)",
    )
    temperature: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    max_chunk_chars: Optional[int] = Field(default=None, ge=1500, le=48000)


class SourceCookieUpdateRequest(BaseModel):
    domain: str = Field(default="wtr-lab.com", description="Source hostname, e.g. wtr-lab.com")
    cookie: str = Field(
        default="",
        description="Raw browser Cookie header value (empty string clears the saved cookie)",
    )


def _extract_cookie_names(raw_cookie: str) -> List[str]:
    text = raw_cookie.strip()
    if text.lower().startswith("cookie:"):
        text = text.split(":", 1)[1].strip()
    names: List[str] = []
    for part in text.split(";"):
        item = part.strip()
        if "=" in item:
            name = item.split("=", 1)[0].strip()
            if name:
                names.append(name)
    return names


@router.get(
    "/source-cookie",
    summary="Check whether a session cookie is saved for a crawler source",
)
def get_source_cookie_status(
    user: User = Security(ensure_user),
    domain: str = Query(default="wtr-lab.com", description="Source hostname"),
) -> Dict[str, Any]:
    clean_domain = domain.strip().lower().removeprefix("https://").removeprefix("http://").strip("/")
    login = ctx.secrets.get_login(user.id, f"https://{clean_domain}")
    raw = (login.password or login.username) if login else ""
    names = _extract_cookie_names(raw) if raw else []
    return {
        "domain": clean_domain,
        "has_cookie": bool(names),
        "cookie_names": names,
    }


@router.put(
    "/source-cookie",
    summary="Save or clear an encrypted browser session cookie for a crawler source",
)
def put_source_cookie(
    user: User = Security(ensure_user),
    body: SourceCookieUpdateRequest = Body(),
) -> Dict[str, Any]:
    clean_domain = (
        body.domain.strip().lower().removeprefix("https://").removeprefix("http://").strip("/")
    )
    if not clean_domain or "/" in clean_domain:
        raise HTTPException(status_code=400, detail="Invalid domain name")

    raw_cookie = body.cookie.strip()
    if raw_cookie.lower().startswith("cookie:"):
        raw_cookie = raw_cookie.split(":", 1)[1].strip()

    # Clear existing entry first so upsert never hits a duplicate-key error
    ctx.secrets.delete(user.id, clean_domain)

    if not raw_cookie:
        return {
            "domain": clean_domain,
            "has_cookie": False,
            "cookie_names": [],
        }

    names = _extract_cookie_names(raw_cookie)
    if not names:
        raise HTTPException(
            status_code=400,
            detail="Could not parse any name=value cookies from the provided string.",
        )

    ctx.secrets.add_login(
        user.id,
        f"https://{clean_domain}",
        LoginData(username="cookie", password=raw_cookie),
    )
    return {
        "domain": clean_domain,
        "has_cookie": True,
        "cookie_names": names,
    }


@router.put(
    "/notifications",
    summary="Save user notification settings",
)
def put_notification_settings(
    user: User = Security(ensure_user), body: PutNotificationRequest = Body()
) -> bool:
    request = UpdateRequest(
        extra=dict(
            email_alerts={
                NotificationItem(int(k)): 1 if v else 0
                for k, v in body.email_alerts.items()
                if v and int(k) in list(NotificationItem)
            }
        )
    )
    ctx.users.update(user.id, request)
    return True


@router.get(
    "/paraphrase",
    summary="Get AI Light Novel Editor / Paraphrasing settings",
)
def get_paraphrase_settings(
    user: User = Security(ensure_user),
) -> Dict[str, Any]:
    fresh_user = ctx.users.get(user.id)
    return ctx.paraphraser.get_user_settings_public(fresh_user)


@router.put(
    "/paraphrase",
    summary="Update AI Light Novel Editor / Paraphrasing settings",
)
def put_paraphrase_settings(
    user: User = Security(ensure_user),
    body: ParaphraseSettingsUpdateRequest = Body(),
) -> Dict[str, Any]:
    fresh_user = ctx.users.get(user.id)
    current = ctx.paraphraser.get_user_settings_raw(fresh_user)

    provider = body.provider or current["provider"]
    if provider not in PROVIDER_PRESETS:
        raise HTTPException(status_code=400, detail=f"Unknown LLM provider: {provider}")
    preset = PROVIDER_PRESETS[provider]

    models = dict(current["models"])
    base_urls = dict(current["base_urls"])
    api_keys = dict(current["api_keys"])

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

    if body.clear_api_key:
        api_keys.pop(provider, None)
    elif body.api_key is not None and body.api_key.strip():
        api_keys[provider] = body.api_key.strip()

    system_prompt = (
        body.system_prompt.strip()
        if body.system_prompt is not None and body.system_prompt.strip()
        else (DEFAULT_SYSTEM_PROMPT if body.system_prompt is not None else current["system_prompt"])
    )

    updated_settings = {
        "provider": provider,
        "model": models.get(provider, preset.default_model),
        "base_url": base_urls.get(provider, preset.default_base_url),
        "models": models,
        "base_urls": base_urls,
        "api_keys": api_keys,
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

    ctx.users.update(
        user.id,
        UpdateRequest(extra={"paraphrase_settings": updated_settings}),
    )
    updated_user = ctx.users.get(user.id)
    return ctx.paraphraser.get_user_settings_public(updated_user)


@router.get(
    "/translation",
    summary="Get Translation settings (hybrid LLM + embedded engine)",
)
def get_translation_settings(
    user: User = Security(ensure_user),
) -> Dict[str, Any]:
    fresh_user = ctx.users.get(user.id)
    return ctx.paraphraser.get_translation_settings_public(fresh_user)


@router.put(
    "/translation",
    summary="Update Translation settings (hybrid LLM + embedded engine)",
)
def put_translation_settings(
    user: User = Security(ensure_user),
    body: TranslationSettingsUpdateRequest = Body(),
) -> Dict[str, Any]:
    fresh_user = ctx.users.get(user.id)
    current = ctx.paraphraser.get_translation_settings_raw(fresh_user)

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

    updated_settings = {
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

    ctx.users.update(
        user.id,
        UpdateRequest(extra={"translation_settings": updated_settings}),
    )
    updated_user = ctx.users.get(user.id)
    return ctx.paraphraser.get_translation_settings_public(updated_user)
