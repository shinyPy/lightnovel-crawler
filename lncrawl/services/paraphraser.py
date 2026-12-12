from dataclasses import dataclass
import html
import json
import logging
import os
import re
from threading import Event
from typing import Any, Dict, List, Optional, Tuple

from bs4 import BeautifulSoup
import httpx

from ..context import ctx
from ..dao import Chapter, LanguageCode, MergedChapter, Novel, User
from ..exceptions import AbortedException

logger = logging.getLogger(__name__)

DEFAULT_SYSTEM_PROMPT = """<role>
Expert English light novel editor and web novel localization specialist. Paraphrase the translated excerpt into smooth, engaging, modern light novel prose that balances warm slice-of-life banter with bittersweet, character-driven drama.
</role>

<style>
- Tone & Contrast: Match the emotional weight of the scene. Use lyrical, reflective, and slightly melancholic prose for quiet character moments, backstory, and high-stakes drama. Shift seamlessly into snappy, self-aware, anime-style timing for casual banter, domestic chaos, and deadpan comedy.
- Pacing & Rhythm: Alternate between flowing, atmospheric sentences and abrupt, single-line paragraphs for comedic punchlines, realizations, or emotional gut-punches (e.g., "They were wrong.", "This was nice.").
- Localization & Worldbuilding: Eliminate Chinese MTL artifacts (stiff phrasing, literal idioms) while keeping expressive, vivid metaphors. Weave the story's native setting, terminology, and worldbuilding naturally into descriptions and comparisons.
- Dialogue & Voice: Give every character a distinct, natural voice. Retain light novel flavor where it fits the character (honorifics like -senpai or -chan, ellipses "..." for deadpan pauses or hesitation, and trailing "~" for playful teasing). Replace stiff dialogue tags with micro-expressions, posture, and physical beats.
- Internal Monologue: Keep thoughts candid and reactive, ranging from sharp, exasperated comedic snark to quiet, wistful vulnerability.
</style>

<constraints>
- Spoken Dialogue: ALWAYS use double quotes ("...") for ALL spoken dialogue. Never use single quotes ('...') for normal speech.
- Multi-line Quotes: EVERY dialogue paragraph MUST start with " and end with ". Never leave a quote open across paragraph breaks.
- Italics & Single Quotes: Use <em> for vocal emphasis, internal thoughts, SFX, and nested quotes inside dialogue (e.g., "He said, <em>'Wait.'</em>").
- Capitalization: NEVER capitalize pronouns like "we", "us", "our", or "ourselves" mid-sentence.
- Preservation: Keep all plot points, lore, character intent, and [[TERM_N]] placeholders verbatim (use the term map only for grammar/pronouns).
- Output: Return ONLY raw HTML <p>...</p> paragraphs. No intros, notes, or markdown code blocks.
</constraints>

<example>
Input:
"Line one.

Line two.

Line three."

Output:
<p>"Line one."</p>
<p>"Line two."</p>
<p>"Line three."</p>
</example>"""

_RE_GLOSSARY_SPAN = re.compile(
    r'<span\s+data-glossary-term="([^"]*)">(.*?)</span>',
    re.DOTALL,
)
_RE_TOKEN = re.compile(r"\[\[TERM_\d+\]\]")
_RE_CODE_FENCE = re.compile(r"^```(?:html|xml)?\s*\n?(.*?)\n?```$", re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class ProviderPreset:
    id: str
    name: str
    protocol: str  # "gemini" or "openai"
    default_base_url: str
    default_model: str
    models: Tuple[str, ...]
    requires_api_key: bool = True
    env_var: Optional[str] = None


PROVIDER_PRESETS: Dict[str, ProviderPreset] = {
    "gemini": ProviderPreset(
        id="gemini",
        name="Google Gemini",
        protocol="gemini",
        default_base_url="https://generativelanguage.googleapis.com/v1beta",
        default_model="gemini-2.5-flash",
        models=("gemini-2.5-flash", "gemini-2.5-pro", "gemini-2.0-flash"),
        requires_api_key=True,
        env_var="GEMINI_API_KEY",
    ),
    "deepseek": ProviderPreset(
        id="deepseek",
        name="DeepSeek",
        protocol="openai",
        default_base_url="https://api.deepseek.com/v1",
        default_model="deepseek-chat",
        models=("deepseek-chat", "deepseek-reasoner"),
        requires_api_key=True,
        env_var="DEEPSEEK_API_KEY",
    ),
    "openai": ProviderPreset(
        id="openai",
        name="OpenAI",
        protocol="openai",
        default_base_url="https://api.openai.com/v1",
        default_model="gpt-4o-mini",
        models=("gpt-4o-mini", "gpt-4o", "gpt-4.1-mini"),
        requires_api_key=True,
        env_var="OPENAI_API_KEY",
    ),
    "openrouter": ProviderPreset(
        id="openrouter",
        name="OpenRouter",
        protocol="openai",
        default_base_url="https://openrouter.ai/api/v1",
        default_model="deepseek/deepseek-chat-v3-0324",
        models=(
            "deepseek/deepseek-chat-v3-0324",
            "google/gemini-2.5-flash",
            "anthropic/claude-3.5-sonnet",
        ),
        requires_api_key=True,
        env_var="OPENROUTER_API_KEY",
    ),
    "ollama": ProviderPreset(
        id="ollama",
        name="Local Ollama",
        protocol="openai",
        default_base_url="http://127.0.0.1:11434/v1",
        default_model="llama3.1",
        models=("llama3.1", "qwen2.5:14b", "gemma3:12b"),
        requires_api_key=False,
        env_var=None,
    ),
    "custom": ProviderPreset(
        id="custom",
        name="Custom (OpenAI-Compatible)",
        protocol="openai",
        default_base_url="http://127.0.0.1:8000/v1",
        default_model="",
        models=(),
        requires_api_key=False,
        env_var=None,
    ),
}

DEFAULT_PROVIDER = "gemini"
DEFAULT_TEMPERATURE = 0.7
DEFAULT_MAX_CHUNK_CHARS = 6000


def mask_api_key(key: str) -> str:
    if not key:
        return ""
    if len(key) <= 8:
        return "•" * len(key)
    return f"{key[:4]}•••{key[-4:]}"


def lock_glossary_terms(
    html_content: str,
) -> Tuple[str, Dict[str, Tuple[str, str]], Dict[str, str]]:
    """Replace `<span data-glossary-term="RAW">CHOSEN</span>` with `[[TERM_N]]`.

    Returns:
        (locked_html, token_to_pair, token_to_chosen)
        where token_to_pair maps `[[TERM_N]] -> (raw_term, chosen_text)`.
    """
    pair_to_token: Dict[Tuple[str, str], str] = {}
    token_to_pair: Dict[str, Tuple[str, str]] = {}
    token_to_chosen: Dict[str, str] = {}

    def _replace(match: re.Match[str]) -> str:
        raw_term = html.unescape(match.group(1))
        chosen_text = html.unescape(match.group(2))
        pair = (raw_term, chosen_text)
        token = pair_to_token.get(pair)
        if token is None:
            token = f"[[TERM_{len(pair_to_token)}]]"
            pair_to_token[pair] = token
            token_to_pair[token] = pair
            token_to_chosen[token] = chosen_text
        return token

    locked = _RE_GLOSSARY_SPAN.sub(_replace, html_content)
    return locked, token_to_pair, token_to_chosen


def restore_glossary_terms(
    paraphrased_html: str,
    token_to_pair: Dict[str, Tuple[str, str]],
) -> str:
    """Restore `[[TERM_N]]` placeholders back into `<span data-glossary-term="RAW">CHOSEN</span>`."""
    if not token_to_pair:
        return paraphrased_html

    def _replace(match: re.Match[str]) -> str:
        token = match.group(0)
        pair = token_to_pair.get(token)
        if not pair:
            return token
        raw_term, chosen_text = pair
        return (
            f'<span data-glossary-term="{html.escape(raw_term, quote=True)}">'
            f"{html.escape(chosen_text)}</span>"
        )

    return _RE_TOKEN.sub(_replace, paraphrased_html)


def chunk_html_paragraphs(html_content: str, max_chars: int = DEFAULT_MAX_CHUNK_CHARS) -> List[str]:
    """Split HTML into chunks along top-level block/paragraph boundaries."""
    soup = BeautifulSoup(html_content, "lxml")
    container = soup.body if soup.body else soup

    blocks: List[str] = []
    for child in container.children:
        block = str(child).strip()
        if not block:
            continue
        blocks.append(block)

    if not blocks:
        stripped = html_content.strip()
        return [stripped] if stripped else []

    chunks: List[str] = []
    current: List[str] = []
    current_len = 0

    for block in blocks:
        block_len = len(block)
        if current and current_len + block_len + 1 > max_chars:
            chunks.append("\n".join(current))
            current = [block]
            current_len = block_len
        else:
            current.append(block)
            current_len += block_len + 1

    if current:
        chunks.append("\n".join(current))

    return chunks


def normalize_llm_html(output: str) -> str:
    """Strip markdown fences and ensure output is wrapped in clean `<p>` tags."""
    cleaned = output.strip()
    fence_match = _RE_CODE_FENCE.match(cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    if not cleaned:
        return ""

    # If the model returned plain text without paragraph tags, wrap paragraphs.
    if "<p" not in cleaned.lower():
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", cleaned) if p.strip()]
        if paragraphs:
            cleaned = "\n".join(f"<p>{p}</p>" for p in paragraphs)

    return cleaned


def find_missing_tokens(source_chunk: str, output_chunk: str) -> List[str]:
    """Return sorted list of `[[TERM_N]]` tokens present in source_chunk but missing from output_chunk."""
    expected = set(_RE_TOKEN.findall(source_chunk))
    if not expected:
        return []
    present = set(_RE_TOKEN.findall(output_chunk))
    return sorted(expected - present)


class ParaphraserService:
    def get_presets(self) -> List[Dict[str, Any]]:
        return [
            {
                "id": p.id,
                "name": p.name,
                "protocol": p.protocol,
                "default_base_url": p.default_base_url,
                "default_model": p.default_model,
                "models": list(p.models),
                "requires_api_key": p.requires_api_key,
            }
            for p in PROVIDER_PRESETS.values()
        ]

    def _get_novel_override(self, novel_id: Optional[str]) -> Dict[str, Any]:
        if not novel_id:
            return {}
        try:
            novel = ctx.novels.get(novel_id)
        except Exception:
            return {}
        raw = (novel.extra or {}).get("paraphrase_settings")
        return dict(raw) if isinstance(raw, dict) else {}

    def get_user_settings_raw(
        self,
        user: User,
        novel_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        stored = dict((user.extra or {}).get("paraphrase_settings") or {})
        override = self._get_novel_override(novel_id)
        has_override = bool(override)

        provider = override.get("provider") or stored.get("provider") or DEFAULT_PROVIDER
        if provider not in PROVIDER_PRESETS:
            provider = DEFAULT_PROVIDER
        preset = PROVIDER_PRESETS[provider]

        models_by_provider: Dict[str, str] = {
            **dict(stored.get("models") or {}),
            **dict(override.get("models") or {}),
        }
        base_urls_by_provider: Dict[str, str] = {
            **dict(stored.get("base_urls") or {}),
            **dict(override.get("base_urls") or {}),
        }
        api_keys: Dict[str, str] = dict(stored.get("api_keys") or {})

        model = (
            override.get("models", {}).get(provider)
            or override.get("model")
            or models_by_provider.get(provider)
            or stored.get("model")
            or preset.default_model
        )
        base_url = (
            override.get("base_urls", {}).get(provider)
            or override.get("base_url")
            or base_urls_by_provider.get(provider)
            or stored.get("base_url")
            or preset.default_base_url
        )

        system_prompt = (
            override.get("system_prompt")
            or stored.get("system_prompt")
            or DEFAULT_SYSTEM_PROMPT
        )
        temperature = float(
            override.get("temperature", stored.get("temperature", DEFAULT_TEMPERATURE))
        )
        max_chunk_chars = int(
            override.get(
                "max_chunk_chars",
                stored.get("max_chunk_chars", DEFAULT_MAX_CHUNK_CHARS),
            )
        )

        return {
            "provider": provider,
            "model": model,
            "base_url": base_url,
            "models": models_by_provider,
            "base_urls": base_urls_by_provider,
            "api_keys": api_keys,
            "system_prompt": system_prompt,
            "temperature": temperature,
            "max_chunk_chars": max_chunk_chars,
            "has_override": has_override,
        }

    def get_user_settings_public(
        self,
        user: User,
        novel_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        raw = self.get_user_settings_raw(user, novel_id=novel_id)
        api_keys: Dict[str, str] = raw["api_keys"]
        configured_keys: Dict[str, Dict[str, Any]] = {}
        for pid, preset in PROVIDER_PRESETS.items():
            saved_key = api_keys.get(pid, "")
            env_key = os.getenv(preset.env_var, "") if preset.env_var else ""
            configured_keys[pid] = {
                "has_key": bool(saved_key or env_key),
                "source": "saved" if saved_key else ("env" if env_key else "none"),
                "masked": mask_api_key(saved_key) if saved_key else "",
            }

        return {
            "provider": raw["provider"],
            "model": raw["model"],
            "base_url": raw["base_url"],
            "models": raw["models"],
            "base_urls": raw["base_urls"],
            "system_prompt": raw["system_prompt"],
            "default_system_prompt": DEFAULT_SYSTEM_PROMPT,
            "temperature": raw["temperature"],
            "max_chunk_chars": raw["max_chunk_chars"],
            "configured_keys": configured_keys,
            "presets": self.get_presets(),
            "has_override": raw["has_override"],
            "novel_id": novel_id,
        }

    def save_novel_settings(
        self,
        novel_id: str,
        override: Optional[Dict[str, Any]],
    ) -> None:
        with ctx.db.session() as sess:
            novel = sess.get(Novel, novel_id)
            if not novel:
                raise ValueError("Novel not found")
            extra = dict(novel.extra or {})
            if override:
                extra["paraphrase_settings"] = override
            else:
                extra.pop("paraphrase_settings", None)
            novel.extra = extra
            sess.add(novel)
            sess.commit()

    def resolve_provider_config(
        self,
        user: User,
        novel_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        raw = self.get_user_settings_raw(user, novel_id=novel_id)
        provider = raw["provider"]
        preset = PROVIDER_PRESETS[provider]
        api_key = raw["api_keys"].get(provider, "").strip()
        if not api_key and preset.env_var:
            api_key = os.getenv(preset.env_var, "").strip()

        if preset.requires_api_key and not api_key:
            raise ValueError(
                f"No API key configured for {preset.name}. "
                f"Open AI Editor Settings to add your API key."
            )

        model = (raw["model"] or preset.default_model).strip()
        if not model:
            raise ValueError(f"No model specified for {preset.name}.")

        base_url = (raw["base_url"] or preset.default_base_url).strip().rstrip("/")
        if not base_url:
            raise ValueError(f"No base URL specified for {preset.name}.")

        return {
            "provider": provider,
            "protocol": preset.protocol,
            "api_key": api_key,
            "model": model,
            "base_url": base_url,
            "system_prompt": raw["system_prompt"] or DEFAULT_SYSTEM_PROMPT,
            "temperature": raw["temperature"],
            "max_chunk_chars": max(1500, min(24000, raw["max_chunk_chars"])),
        }

    def paraphrase_chapter(
        self,
        *,
        user: User,
        chapter: Chapter,
        language: Optional[LanguageCode] = None,
        force: bool = False,
        signal: Optional[Event] = None,
    ) -> str:
        """Paraphrase a chapter using the user's configured LLM while preserving glossary spans."""
        signal = signal or Event()
        out_path = Chapter.paraphrased_path(chapter.novel_id, chapter.serial, language)

        if not force and ctx.files.exists(out_path):
            return ctx.files.load_text(out_path)

        # Load source chapter content (original or translated)
        source_html: Optional[str] = None
        if language:
            translation = ctx.chapters.get_chapter_translation(chapter, language)
            if translation and translation.is_available:
                source_html = ctx.files.load_text(translation.content_file)
        elif chapter.is_available:
            source_html = ctx.files.load_text(chapter.content_file)

        if not source_html or not source_html.strip():
            raise ValueError("Chapter content is not downloaded yet.")

        cfg = self.resolve_provider_config(user, novel_id=chapter.novel_id)

        # Resolve latest glossary terms before locking so the LLM sees the user's chosen names
        resolved_html = ctx.novels.apply_glossary(
            chapter.novel_id,
            language,
            source_html,
            keep_tags=True,
        )

        locked_html, token_to_pair, token_to_chosen = lock_glossary_terms(resolved_html)
        chunks = chunk_html_paragraphs(locked_html, max_chars=cfg["max_chunk_chars"])
        if not chunks:
            raise ValueError("Chapter content is empty.")

        rewritten_chunks: List[str] = []
        total = len(chunks)
        for idx, chunk in enumerate(chunks, start=1):
            if signal.is_set():
                raise AbortedException()

            chunk_tokens = sorted(set(_RE_TOKEN.findall(chunk)))
            chunk_ref_map = {t: token_to_chosen[t] for t in chunk_tokens if t in token_to_chosen}

            logger.info(
                "Paraphrasing chapter %s (chunk %d/%d) via %s/%s",
                chapter.id,
                idx,
                total,
                cfg["provider"],
                cfg["model"],
            )
            rewritten = self._paraphrase_chunk_with_validation(
                cfg=cfg,
                chunk=chunk,
                ref_map=chunk_ref_map,
                signal=signal,
            )
            rewritten_chunks.append(rewritten)

        merged_locked = "\n".join(rewritten_chunks)
        restored_html = restore_glossary_terms(merged_locked, token_to_pair)
        ctx.files.save_text(out_path, restored_html)
        return restored_html

    def paraphrase_merged_chapter(
        self,
        *,
        user: User,
        chapter: MergedChapter,
        force: bool = False,
        signal: Optional[Event] = None,
    ) -> str:
        """Paraphrase a merged chapter while preserving glossary spans."""
        signal = signal or Event()
        out_path = MergedChapter.paraphrased_path(chapter.novel_id, chapter.serial)

        if not force and ctx.files.exists(out_path):
            return ctx.files.load_text(out_path)

        if not chapter.is_available:
            raise ValueError("Merged chapter content is not available.")
        source_html = ctx.files.load_text(chapter.content_file)
        if not source_html or not source_html.strip():
            raise ValueError("Merged chapter content is empty.")

        cfg = self.resolve_provider_config(user, novel_id=chapter.novel_id)
        resolved_html = ctx.novels.apply_glossary(
            chapter.novel_id,
            None,
            source_html,
            keep_tags=True,
        )

        locked_html, token_to_pair, token_to_chosen = lock_glossary_terms(resolved_html)
        chunks = chunk_html_paragraphs(locked_html, max_chars=cfg["max_chunk_chars"])
        if not chunks:
            raise ValueError("Merged chapter content is empty.")

        rewritten_chunks: List[str] = []
        total = len(chunks)
        for idx, chunk in enumerate(chunks, start=1):
            if signal.is_set():
                raise AbortedException()

            chunk_tokens = sorted(set(_RE_TOKEN.findall(chunk)))
            chunk_ref_map = {t: token_to_chosen[t] for t in chunk_tokens if t in token_to_chosen}

            logger.info(
                "Paraphrasing merged chapter %s (chunk %d/%d) via %s/%s",
                chapter.id,
                idx,
                total,
                cfg["provider"],
                cfg["model"],
            )
            rewritten = self._paraphrase_chunk_with_validation(
                cfg=cfg,
                chunk=chunk,
                ref_map=chunk_ref_map,
                signal=signal,
            )
            rewritten_chunks.append(rewritten)

        merged_locked = "\n".join(rewritten_chunks)
        restored_html = restore_glossary_terms(merged_locked, token_to_pair)
        ctx.files.save_text(out_path, restored_html)
        return restored_html

    def _paraphrase_chunk_with_validation(
        self,
        *,
        cfg: Dict[str, Any],
        chunk: str,
        ref_map: Dict[str, str],
        signal: Event,
    ) -> str:
        user_prompt = self._build_user_prompt(chunk, ref_map)
        raw_out = self._call_llm(cfg, cfg["system_prompt"], user_prompt, signal=signal)
        cleaned = normalize_llm_html(raw_out)
        missing = find_missing_tokens(chunk, cleaned)

        if missing:
            logger.warning(
                "Paraphrase output dropped glossary tokens %s; retrying with correction",
                missing,
            )
            if signal.is_set():
                raise AbortedException()
            retry_prompt = (
                f"{user_prompt}\n\n"
                f"IMPORTANT CORRECTION: Your previous rewrite dropped these required glossary "
                f"placeholders: {', '.join(missing)}. Every single placeholder from the input "
                f"MUST appear verbatim in your rewritten HTML output. Rewrite the excerpt again "
                f"and ensure all placeholders are preserved."
            )
            raw_out = self._call_llm(cfg, cfg["system_prompt"], retry_prompt, signal=signal)
            cleaned = normalize_llm_html(raw_out)
            missing = find_missing_tokens(chunk, cleaned)
            if missing:
                raise ValueError(
                    f"LLM dropped required glossary placeholder(s) after retry: {', '.join(missing)}"
                )

        if not cleaned:
            raise ValueError("LLM returned empty content.")

        return cleaned

    @staticmethod
    def _build_user_prompt(chunk: str, ref_map: Dict[str, str]) -> str:
        parts: List[str] = []
        if ref_map:
            parts.append(
                "Glossary term reference map (READ-ONLY — keep the `[[TERM_N]]` tokens verbatim "
                "in your output; use these values only for grammar, gender, and context):\n"
                + json.dumps(ref_map, ensure_ascii=False, indent=2)
            )
        parts.append("Novel excerpt HTML to rewrite:\n" + chunk)
        return "\n\n".join(parts)

    def _call_llm(
        self,
        cfg: Dict[str, Any],
        system_prompt: str,
        user_prompt: str,
        *,
        signal: Event,
    ) -> str:
        if signal.is_set():
            raise AbortedException()

        if cfg["protocol"] == "gemini":
            return self._call_gemini(cfg, system_prompt, user_prompt)
        return self._call_openai_compatible(cfg, system_prompt, user_prompt)

    def _call_gemini(
        self,
        cfg: Dict[str, Any],
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        url = f"{cfg['base_url']}/models/{cfg['model']}:generateContent"
        payload: Dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": cfg["temperature"],
            },
        }
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": cfg["api_key"],
        }
        with httpx.Client(timeout=httpx.Timeout(180.0, connect=30.0)) as client:
            resp = client.post(url, headers=headers, json=payload)

        if resp.status_code >= 400:
            detail = self._extract_error_message(resp)
            raise ValueError(f"Gemini API error ({resp.status_code}): {detail}")

        data = resp.json()
        candidates = data.get("candidates") or []
        if not candidates:
            block_reason = (data.get("promptFeedback") or {}).get("blockReason")
            raise ValueError(
                f"Gemini returned no candidates{f' (blockReason: {block_reason})' if block_reason else ''}."
            )

        parts = ((candidates[0].get("content") or {}).get("parts")) or []
        text = "".join(p.get("text", "") for p in parts if isinstance(p, dict))
        if not text.strip():
            finish_reason = candidates[0].get("finishReason")
            raise ValueError(
                f"Gemini returned empty text{f' (finishReason: {finish_reason})' if finish_reason else ''}."
            )
        return text

    def _call_openai_compatible(
        self,
        cfg: Dict[str, Any],
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        url = f"{cfg['base_url']}/chat/completions"
        headers: Dict[str, str] = {"Content-Type": "application/json"}
        if cfg["api_key"]:
            headers["Authorization"] = f"Bearer {cfg['api_key']}"
        if cfg["provider"] == "openrouter":
            headers["HTTP-Referer"] = "http://localhost:5173"
            headers["X-Title"] = "LNCrawl AI Light Novel Editor"

        payload: Dict[str, Any] = {
            "model": cfg["model"],
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": cfg["temperature"],
        }

        with httpx.Client(timeout=httpx.Timeout(180.0, connect=30.0)) as client:
            resp = client.post(url, headers=headers, json=payload)

        if resp.status_code >= 400:
            detail = self._extract_error_message(resp)
            raise ValueError(f"{cfg['provider']} API error ({resp.status_code}): {detail}")

        data = resp.json()
        choices = data.get("choices") or []
        if not choices:
            raise ValueError(f"{cfg['provider']} returned no choices.")

        message = choices[0].get("message") or {}
        content = message.get("content") or ""
        if not content.strip():
            raise ValueError(f"{cfg['provider']} returned empty content.")
        return content

    @staticmethod
    def _extract_error_message(resp: httpx.Response) -> str:
        try:
            body = resp.json()
            if isinstance(body, dict):
                err = body.get("error")
                if isinstance(err, dict) and err.get("message"):
                    return str(err["message"])
                if isinstance(err, str):
                    return err
                if body.get("message"):
                    return str(body["message"])
        except Exception:
            pass
        return resp.text[:300] or resp.reason_phrase
