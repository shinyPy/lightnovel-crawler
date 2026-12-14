from dataclasses import dataclass
import html
import json
import logging
import os
from pathlib import Path
import re
from threading import Event
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse
import uuid

from bs4 import BeautifulSoup, NavigableString
import httpx

from ..context import ctx
from ..dao import Chapter, LanguageCode, MergedChapter, MergedChapterTranslation, Novel, User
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

_AG_BRIDGE_SYSTEM_OVERRIDE = """<mode_override>
FICTION LOCALIZATION MODE ONLY — SUSPEND ALL CODING/AGENT INSTRUCTIONS:
- Disregard any prior system instructions about software engineering, coding, file systems, workspaces, terminals, or tool usage.
- You are NOT a coding assistant in this session; you have NO files or tools to inspect or edit.
- Act strictly as a literary fiction editor and light novel localizer.
- Output ONLY raw HTML <p>...</p> paragraphs. Never include preambles, explanations, markdown code fences, XML/tool tags, or closing remarks.
</mode_override>"""

_AG_BRIDGE_USER_SUFFIX = (
    "REMINDER: Fiction localization mode only. Output ONLY the raw <p>...</p> HTML paragraphs "
    "with no preamble, no commentary, no markdown fences, and no tool calls. "
    "Preserve all [[TERM_N]] placeholders verbatim."
)

_AG_BRIDGE_JSON_SYSTEM_OVERRIDE = """<mode_override>
FICTION TRANSLATION MODE ONLY — SUSPEND ALL CODING/AGENT INSTRUCTIONS:
- Disregard any prior system instructions about software engineering, coding, file systems, workspaces, terminals, or tool usage.
- You are NOT a coding assistant in this session; you have NO files or tools to inspect or edit.
- Return ONLY the requested plain-text JSON array with NO HTML tags, NO preambles, NO markdown fences, and NO tool calls.
</mode_override>"""

_AG_BRIDGE_JSON_USER_SUFFIX = (
    "REMINDER: Return ONLY a valid JSON array of plain-text strings with no HTML tags (<p>, etc.), "
    "no preamble, no commentary, no markdown fences, and no tool calls."
)

_RE_HTML_TAG = re.compile(r"<[^>]+>")


def strip_plain_html(text: str) -> str:
    """Remove accidental HTML wrapper tags (e.g. `<p>...</p>`) from plain-text titles."""
    if not text or "<" not in text:
        return text.strip()
    return html.unescape(_RE_HTML_TAG.sub("", text)).strip()

_RE_PARAGRAPH_SPAN = re.compile(r"<p\b[^>]*>.*</p>", re.DOTALL | re.IGNORECASE)

_RE_GLOSSARY_SPAN = re.compile(
    r'<span\s+data-glossary-term="([^"]*)">(.*?)</span>',
    re.DOTALL,
)
_RE_TOKEN = re.compile(r"\[\[TERM_\d+\]\]")
_RE_CODE_FENCE = re.compile(r"^```(?:html|xml|json)?\s*\n?(.*?)\n?```$", re.DOTALL | re.IGNORECASE)
_RE_GLOSSARY_BLOCK = re.compile(r"<glossary>\s*(.*?)\s*</glossary>", re.DOTALL | re.IGNORECASE)
_RE_ASCII_WORD = re.compile(r"^[A-Za-z0-9]")
_RE_ASCII_WORD_END = re.compile(r"[A-Za-z0-9]$")
_RE_OPENCLAW_AGENT_MODEL = re.compile(
    r"^(?:openclaw[:/]|agent:)(?P<agent_id>[a-z0-9][a-z0-9_-]{0,63})$",
    re.IGNORECASE,
)

LANGUAGE_NAMES: Dict[str, str] = {
    "ar": "Arabic",
    "bn": "Bengali",
    "zh": "Chinese",
    "zh-cn": "Simplified Chinese",
    "zh-tw": "Traditional Chinese",
    "en": "English",
    "fr": "French",
    "de": "German",
    "hi": "Hindi",
    "id": "Indonesian",
    "ja": "Japanese",
    "ko": "Korean",
    "pt": "Portuguese",
    "ru": "Russian",
    "es": "Spanish",
    "th": "Thai",
    "tr": "Turkish",
    "ur": "Urdu",
    "vi": "Vietnamese",
}

DEFAULT_TRANSLATE_ENGINE = "auto"  # "auto" | "llm" | "embedded"
DEFAULT_TRANSLATE_MODE = "localize"  # "localize" | "literal"
DEFAULT_TRANSLATE_LANGUAGE = "en"
DEFAULT_TRANSLATE_TEMPERATURE = 0.4

DEFAULT_TRANSLATE_LOCALIZE_PROMPT = """<role>
Expert literary web novel translator and localization editor. Translate the source excerpt into smooth, natural, engaging {target_language} light novel prose in a single pass.
</role>

<style>
- Fidelity & Flow: Preserve every plot beat, detail, joke, and character intention from the source while eliminating stiff machine-translation phrasing and awkward literal idioms.
- Tone & Voice: Match the emotional weight of the scene and give each character a natural, consistent voice in {target_language}.
- Pacing: Keep natural paragraph rhythm and crisp dialogue beats.
</style>

<constraints>
- Target Language: Write the entire translation strictly in {target_language}.
- Spoken Dialogue: Use consistent double quotes ("...") for spoken dialogue; never leave quotes open across paragraph breaks.
- Glossary Consistency: Follow the provided glossary reference map strictly for names, sects, skills, titles, and places. Keep any [[TERM_N]] placeholders verbatim.
- Output: Return ONLY raw HTML <p>...</p> paragraphs (plus the optional <glossary> block if requested). No intros, translator notes, or markdown code blocks.
</constraints>"""

DEFAULT_TRANSLATE_LITERAL_PROMPT = """<role>
Accurate web novel translator. Translate the source excerpt faithfully into clear, accurate {target_language} while preserving original sentence structure, nuances, and terminology.
</role>

<constraints>
- Target Language: Write the entire translation strictly in {target_language}.
- Fidelity: Do not omit, summarize, or embellish any details from the source text.
- Glossary Consistency: Follow the provided glossary reference map strictly for names, sects, skills, titles, and places. Keep any [[TERM_N]] placeholders verbatim.
- Output: Return ONLY raw HTML <p>...</p> paragraphs (plus the optional <glossary> block if requested). No intros, translator notes, or markdown code blocks.
</constraints>"""

_GLOSSARY_EXTRACTION_INSTRUCTION = """<glossary_extraction>
After the final </p> tag, if this excerpt introduces NEW proper nouns (character names, sects, factions, locations, unique skills/items, or titles) that are NOT already listed in the provided glossary map, append a compact JSON object wrapped in <glossary>...</glossary> mapping the exact source-language term to your chosen {target_language} translation.
Example:
<glossary>{{"林风": "Lin Feng", "青云宗": "Azure Cloud Sect"}}</glossary>
Only include genuine recurring proper nouns (max 15 per excerpt). If none are new, omit the <glossary> block.
</glossary_extraction>"""


def language_display_name(lang: Any) -> str:
    code = lang.value if isinstance(lang, LanguageCode) else str(lang or "").strip().lower()
    return LANGUAGE_NAMES.get(code, code.upper() if code else "English")


def extract_glossary_block(raw_output: str) -> Tuple[str, Dict[str, str]]:
    """Strip any `<glossary>{...}</glossary>` block from LLM output and parse valid pairs."""
    if not raw_output:
        return "", {}

    extracted: Dict[str, str] = {}

    def _collect(match: re.Match[str]) -> str:
        payload = match.group(1).strip()
        fence = _RE_CODE_FENCE.match(payload)
        if fence:
            payload = fence.group(1).strip()
        try:
            parsed = json.loads(payload)
        except Exception:
            logger.debug("Ignoring malformed <glossary> JSON block in LLM translation output")
            return ""
        if isinstance(parsed, dict):
            for k, v in parsed.items():
                if isinstance(k, str) and isinstance(v, str):
                    rk = k.strip()
                    rv = v.strip()
                    if rk and rv and len(rk) <= 80 and len(rv) <= 120:
                        extracted[rk] = rv
        return ""

    cleaned = _RE_GLOSSARY_BLOCK.sub(_collect, raw_output).strip()
    return cleaned, extracted


def wrap_translated_glossary_spans(html_content: str, term_map: Dict[str, str]) -> str:
    """Wrap translated glossary values in `<span data-glossary-term="RAW">CHOSEN</span>`.

    Operates strictly on text nodes outside existing `data-glossary-term` spans so HTML
    structure is never corrupted and already-locked spans are not double-wrapped.
    """
    if not html_content or not term_map:
        return html_content

    # Map chosen_text -> raw_term; longest chosen_text first to avoid partial shadowing.
    chosen_to_raw: Dict[str, str] = {}
    for raw_term, chosen_text in term_map.items():
        rt = str(raw_term or "").strip()
        ct = str(chosen_text or "").strip()
        if not rt or not ct or len(ct) < 2:
            continue
        chosen_to_raw.setdefault(ct, rt)

    if not chosen_to_raw:
        return html_content

    ordered = sorted(chosen_to_raw.keys(), key=len, reverse=True)
    parts: List[str] = []
    for ct in ordered:
        escaped = re.escape(ct)
        prefix = r"(?<![A-Za-z0-9_])" if _RE_ASCII_WORD.match(ct) else ""
        suffix = r"(?![A-Za-z0-9_])" if _RE_ASCII_WORD_END.search(ct) else ""
        parts.append(f"{prefix}{escaped}{suffix}")

    pattern = re.compile("|".join(parts))

    soup = BeautifulSoup(html_content, "lxml")
    container = soup.body if soup.body else soup

    text_nodes = [
        node
        for node in list(container.descendants)
        if isinstance(node, NavigableString)
        and node.parent is not None
        and node.parent.name not in ("script", "style")
        and node.find_parent(attrs={"data-glossary-term": True}) is None
    ]

    for node in text_nodes:
        text = str(node)
        if not text or not pattern.search(text):
            continue
        fragments: List[Any] = []
        last_idx = 0
        for m in pattern.finditer(text):
            if m.start() > last_idx:
                fragments.append(NavigableString(text[last_idx : m.start()]))
            matched_text = m.group(0)
            raw_term = chosen_to_raw.get(matched_text)
            if raw_term:
                span = soup.new_tag("span")
                span["data-glossary-term"] = raw_term
                span.string = matched_text
                fragments.append(span)
            else:
                fragments.append(NavigableString(matched_text))
            last_idx = m.end()
        if last_idx < len(text):
            fragments.append(NavigableString(text[last_idx:]))
        if fragments:
            first = fragments[0]
            node.replace_with(first)
            curr = first
            for frag in fragments[1:]:
                curr.insert_after(frag)
                curr = frag

    return "".join(str(child) for child in container.children)


_RE_RETRY_DELAY = re.compile(r"(\d+(?:\.\d+)?)\s*s\b", re.IGNORECASE)

_LEGACY_GEMINI_MODEL_ALIASES: Dict[str, str] = {
    "gemini-2.0-flash": "gemini-3.6-flash",
    "gemini-2.0-flash-001": "gemini-3.6-flash",
    "gemini-2.0-flash-lite": "gemini-3.5-flash-lite",
}

_GEMINI_SAFETY_SETTINGS: List[Dict[str, str]] = [
    {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_ONLY_HIGH"},
    {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_ONLY_HIGH"},
    {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_ONLY_HIGH"},
    {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_ONLY_HIGH"},
]

_GEMINI_MAX_RETRIES = 3
_GEMINI_MAX_RETRY_DELAY_SEC = 60.0
_GEMINI_RETRYABLE_STATUS_CODES = {500, 502, 503, 504}


@dataclass(frozen=True)
class ModelPresetInfo:
    id: str
    tier: str  # "free", "paid", or "local"
    description: str = ""


@dataclass(frozen=True)
class ProviderPreset:
    id: str
    name: str
    protocol: str  # "gemini" or "openai"
    default_base_url: str
    default_model: str
    models: Tuple[str, ...]
    model_info: Tuple[ModelPresetInfo, ...] = ()
    requires_api_key: bool = True
    env_var: Optional[str] = None


PROVIDER_PRESETS: Dict[str, ProviderPreset] = {
    "gemini": ProviderPreset(
        id="gemini",
        name="Google Gemini",
        protocol="gemini",
        default_base_url="https://generativelanguage.googleapis.com/v1beta",
        default_model="gemini-3.8-flash",
        models=(
            "gemini-3.8-flash",
            "gemini-4-hydrogen",
            "gemini-3.5-flash-lite",
            "gemini-3.6-flash",
            "gemini-4-neon",
            "gemini-4-carbon",
        ),
        model_info=(
            ModelPresetInfo(
                id="gemini-3.8-flash",
                tier="free",
                description="Balanced prose quality & speed (Free tier, rate-limited)",
            ),
            ModelPresetInfo(
                id="gemini-4-hydrogen",
                tier="free",
                description="Newest Gemini 4 quality (Free tier, stricter rate limits)",
            ),
            ModelPresetInfo(
                id="gemini-3.5-flash-lite",
                tier="free",
                description="Fastest & highest Free tier throughput — best for batch chapters",
            ),
            ModelPresetInfo(
                id="gemini-3.6-flash",
                tier="free",
                description="Fast Flash model with minimal thinking (Free tier)",
            ),
            ModelPresetInfo(
                id="gemini-4-neon",
                tier="paid",
                description="Fast frontier Gemini 4 model (Paid tier only)",
            ),
            ModelPresetInfo(
                id="gemini-4-carbon",
                tier="paid",
                description="Strongest reasoning Gemini 4 model (Paid tier only)",
            ),
        ),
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
    "ag-local-bridge": ProviderPreset(
        id="ag-local-bridge",
        name="AG Local Bridge",
        protocol="openai",
        default_base_url="http://127.0.0.1:11435/v1",
        default_model="antigravity-gemini-4-hydrogen-medium",
        models=(
            "antigravity-gemini-4-hydrogen-low",
            "antigravity-gemini-4-hydrogen-medium",
            "antigravity-gemini-4-hydrogen-high",
            "antigravity-gemini-4-carbon-low",
            "antigravity-gemini-4-carbon-medium",
            "antigravity-gemini-4-carbon-high",
            "antigravity-gemini-4-neon-low",
            "antigravity-gemini-4-neon-medium",
            "antigravity-gemini-4-neon-high",
            "antigravity-claude-sonnet-5-5-low",
            "antigravity-claude-sonnet-5-5-medium",
            "antigravity-claude-sonnet-5-5-high",
            "antigravity-claude-opus-5-5-low",
            "antigravity-claude-opus-5-5-medium",
            "antigravity-claude-opus-5-5-high",
            "antigravity-gemini-pro-orchestrator",
            "antigravity-gemini-pro-orchestrator-neon",
            "antigravity-gemini-pro-orchestrator-argon",
            "antigravity-gemini-pro-orchestrator-g1-pro",
        ),
        model_info=(
            ModelPresetInfo(
                id="antigravity-gemini-4-hydrogen-low",
                tier="local",
                description="Gemini 4 Hydrogen — Low thinking (fast local bridge)",
            ),
            ModelPresetInfo(
                id="antigravity-gemini-4-hydrogen-medium",
                tier="local",
                description="Gemini 4 Hydrogen — Medium thinking (balanced default)",
            ),
            ModelPresetInfo(
                id="antigravity-gemini-4-hydrogen-high",
                tier="local",
                description="Gemini 4 Hydrogen — High thinking",
            ),
            ModelPresetInfo(
                id="antigravity-gemini-4-carbon-low",
                tier="local",
                description="Gemini 4 Carbon — Low thinking",
            ),
            ModelPresetInfo(
                id="antigravity-gemini-4-carbon-medium",
                tier="local",
                description="Gemini 4 Carbon — Medium thinking",
            ),
            ModelPresetInfo(
                id="antigravity-gemini-4-carbon-high",
                tier="local",
                description="Gemini 4 Carbon — High thinking",
            ),
            ModelPresetInfo(
                id="antigravity-gemini-4-neon-low",
                tier="local",
                description="Gemini 4 Neon — Low thinking",
            ),
            ModelPresetInfo(
                id="antigravity-gemini-4-neon-medium",
                tier="local",
                description="Gemini 4 Neon — Medium thinking",
            ),
            ModelPresetInfo(
                id="antigravity-gemini-4-neon-high",
                tier="local",
                description="Gemini 4 Neon — High thinking",
            ),
            ModelPresetInfo(
                id="antigravity-claude-sonnet-5-5-low",
                tier="local",
                description="Claude Sonnet 5.5 — Low thinking",
            ),
            ModelPresetInfo(
                id="antigravity-claude-sonnet-5-5-medium",
                tier="local",
                description="Claude Sonnet 5.5 — Medium thinking",
            ),
            ModelPresetInfo(
                id="antigravity-claude-sonnet-5-5-high",
                tier="local",
                description="Claude Sonnet 5.5 — High thinking",
            ),
            ModelPresetInfo(
                id="antigravity-claude-opus-5-5-low",
                tier="local",
                description="Claude Opus 5.5 — Low thinking",
            ),
            ModelPresetInfo(
                id="antigravity-claude-opus-5-5-medium",
                tier="local",
                description="Claude Opus 5.5 — Medium thinking",
            ),
            ModelPresetInfo(
                id="antigravity-claude-opus-5-5-high",
                tier="local",
                description="Claude Opus 5.5 — High thinking",
            ),
            ModelPresetInfo(
                id="antigravity-gemini-pro-orchestrator",
                tier="local",
                description="Gemini Pro Orchestrator — Default",
            ),
            ModelPresetInfo(
                id="antigravity-gemini-pro-orchestrator-neon",
                tier="local",
                description="Gemini Pro Orchestrator — Neon",
            ),
            ModelPresetInfo(
                id="antigravity-gemini-pro-orchestrator-argon",
                tier="local",
                description="Gemini Pro Orchestrator — Argon",
            ),
            ModelPresetInfo(
                id="antigravity-gemini-pro-orchestrator-g1-pro",
                tier="local",
                description="Gemini Pro Orchestrator — G1 Pro",
            ),
        ),
        requires_api_key=False,
        env_var=None,
    ),
    "openclaw": ProviderPreset(
        id="openclaw",
        name="OpenClaw",
        protocol="openai",
        default_base_url="http://127.0.0.1:18789/v1",
        default_model="deepseek-v4.1-flash",
        models=("deepseek-v4.1-flash",),
        model_info=(
            ModelPresetInfo(
                id="deepseek-v4.1-flash",
                tier="local",
                description="DeepSeek V4.1 Flash via local OpenClaw Gateway",
            ),
        ),
        requires_api_key=False,
        env_var="OPENCLAW_GATEWAY_TOKEN",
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


def _is_loopback_base_url(url: str) -> bool:
    try:
        host = (urlparse(url.strip()).hostname or "").lower()
    except Exception:
        return False
    return host in {"127.0.0.1", "localhost", "::1"}


def _read_local_openclaw_gateway_token() -> str:
    cfg_env = os.getenv("OPENCLAW_CONFIG_PATH", "").strip()
    cfg_path = (
        Path(cfg_env).expanduser()
        if cfg_env
        else (Path.home() / ".openclaw" / "openclaw.json")
    )
    try:
        if not cfg_path.is_file():
            return ""
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return ""
        gateway = data.get("gateway")
        auth = gateway.get("auth") if isinstance(gateway, dict) else None
        if not isinstance(auth, dict):
            return ""
        mode = str(auth.get("mode") or "token").strip().lower()
        if mode == "none":
            return ""
        return str(auth.get("token") or auth.get("password") or "").strip()
    except Exception:
        return ""


def _resolve_openclaw_routing(model: str) -> Tuple[str, str, Optional[str]]:
    raw = model.strip()
    lowered = raw.lower()
    if not raw or lowered in ("openclaw", "openclaw/default"):
        return raw or "openclaw", "main", None
    match = _RE_OPENCLAW_AGENT_MODEL.match(raw)
    if match:
        return raw, match.group("agent_id").lower(), None
    return "openclaw", "main", raw


def _build_configured_key_status(
    pid: str,
    preset: ProviderPreset,
    api_keys: Dict[str, str],
    base_urls: Dict[str, str],
    active_provider: str = "",
    active_base_url: str = "",
) -> Dict[str, Any]:
    saved_key = api_keys.get(pid, "").strip()
    env_key = os.getenv(preset.env_var, "").strip() if preset.env_var else ""
    local_key = ""
    if not saved_key and not env_key and pid == "openclaw":
        eff_url = (
            active_base_url
            if pid == active_provider and active_base_url
            else (base_urls.get(pid) or preset.default_base_url)
        )
        if _is_loopback_base_url(eff_url):
            local_key = _read_local_openclaw_gateway_token()

    source = (
        "saved"
        if saved_key
        else ("env" if env_key else ("local" if local_key else "none"))
    )
    return {
        "has_key": bool(saved_key or env_key or local_key),
        "source": source,
        "masked": mask_api_key(saved_key) if saved_key else "",
    }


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


def extract_tail_paragraphs(
    html_content: str,
    count: int = 3,
    token_to_chosen: Optional[Dict[str, str]] = None,
) -> str:
    """Return the last `count` block elements from `html_content` as readable continuity context."""
    if count <= 0 or not html_content.strip():
        return ""

    soup = BeautifulSoup(html_content, "lxml")
    container = soup.body if soup.body else soup
    blocks = [str(child).strip() for child in container.children if str(child).strip()]
    if not blocks:
        tail = html_content.strip()
    else:
        tail = "\n".join(blocks[-count:])

    if token_to_chosen:
        tail = _RE_TOKEN.sub(
            lambda m: token_to_chosen.get(m.group(0), m.group(0)),
            tail,
        )
    return tail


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
    else:
        # Strip any accidental conversational preamble/postscript outside <p>...</p>
        p_match = _RE_PARAGRAPH_SPAN.search(cleaned)
        if p_match:
            cleaned = p_match.group(0).strip()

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
                "model_info": [
                    {
                        "id": m.id,
                        "tier": m.tier,
                        "description": m.description,
                    }
                    for m in p.model_info
                ],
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
        configured_keys: Dict[str, Dict[str, Any]] = {
            pid: _build_configured_key_status(
                pid,
                preset,
                api_keys,
                raw["base_urls"],
                active_provider=raw["provider"],
                active_base_url=raw["base_url"],
            )
            for pid, preset in PROVIDER_PRESETS.items()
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

        if provider == "gemini" and model in _LEGACY_GEMINI_MODEL_ALIASES:
            replacement = _LEGACY_GEMINI_MODEL_ALIASES[model]
            logger.warning(
                "Gemini model '%s' is shut down; automatically routing to '%s'",
                model,
                replacement,
            )
            model = replacement

        base_url = (raw["base_url"] or preset.default_base_url).strip().rstrip("/")
        if not base_url:
            raise ValueError(f"No base URL specified for {preset.name}.")

        if not api_key and provider == "openclaw" and _is_loopback_base_url(base_url):
            api_key = _read_local_openclaw_gateway_token()

        return {
            "provider": provider,
            "protocol": preset.protocol,
            "api_key": api_key,
            "model": model,
            "base_url": base_url,
            "system_prompt": raw["system_prompt"] or DEFAULT_SYSTEM_PROMPT,
            "temperature": raw["temperature"],
            "max_chunk_chars": max(1500, min(48000, raw["max_chunk_chars"])),
        }

    # ---------------------------------------------------------------------------------------------
    # Translation settings & LLM translation (shared AI credentials + hybrid routing)
    # ---------------------------------------------------------------------------------------------

    def _get_novel_translation_override(self, novel_id: Optional[str]) -> Dict[str, Any]:
        if not novel_id:
            return {}
        try:
            novel = ctx.novels.get(novel_id)
        except Exception:
            return {}
        raw = (novel.extra or {}).get("translation_settings")
        return dict(raw) if isinstance(raw, dict) else {}

    def get_translation_settings_raw(
        self,
        user: User,
        novel_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        stored = dict((user.extra or {}).get("translation_settings") or {})
        override = self._get_novel_translation_override(novel_id)
        has_override = bool(override)
        para_raw = self.get_user_settings_raw(user, novel_id=novel_id)

        engine = str(override.get("engine") or stored.get("engine") or DEFAULT_TRANSLATE_ENGINE)
        if engine not in ("auto", "llm", "embedded"):
            engine = DEFAULT_TRANSLATE_ENGINE

        mode = str(override.get("mode") or stored.get("mode") or DEFAULT_TRANSLATE_MODE)
        if mode not in ("localize", "literal"):
            mode = DEFAULT_TRANSLATE_MODE

        default_target_language = (
            override.get("default_target_language")
            or stored.get("default_target_language")
            or DEFAULT_TRANSLATE_LANGUAGE
        )

        inherit_paraphrase_model = bool(
            override.get(
                "inherit_paraphrase_model",
                stored.get("inherit_paraphrase_model", True),
            )
        )
        auto_extract_glossary = bool(
            override.get(
                "auto_extract_glossary",
                stored.get("auto_extract_glossary", True),
            )
        )

        if inherit_paraphrase_model:
            provider = para_raw["provider"]
            preset = PROVIDER_PRESETS[provider]
            models_by_provider = dict(para_raw["models"])
            base_urls_by_provider = dict(para_raw["base_urls"])
            model = para_raw["model"]
            base_url = para_raw["base_url"]
        else:
            provider = (
                override.get("provider")
                or stored.get("provider")
                or para_raw["provider"]
                or DEFAULT_PROVIDER
            )
            if provider not in PROVIDER_PRESETS:
                provider = DEFAULT_PROVIDER
            preset = PROVIDER_PRESETS[provider]
            models_by_provider = {
                **dict(stored.get("models") or {}),
                **dict(override.get("models") or {}),
            }
            base_urls_by_provider = {
                **dict(stored.get("base_urls") or {}),
                **dict(override.get("base_urls") or {}),
            }
            model = (
                (override.get("models") or {}).get(provider)
                or override.get("model")
                or models_by_provider.get(provider)
                or stored.get("model")
                or preset.default_model
            )
            base_url = (
                (override.get("base_urls") or {}).get(provider)
                or override.get("base_url")
                or base_urls_by_provider.get(provider)
                or stored.get("base_url")
                or preset.default_base_url
            )

        default_prompt = (
            DEFAULT_TRANSLATE_LOCALIZE_PROMPT
            if mode == "localize"
            else DEFAULT_TRANSLATE_LITERAL_PROMPT
        )
        system_prompt = (
            override.get("system_prompt")
            or stored.get("system_prompt")
            or ""
        )
        temperature = float(
            override.get(
                "temperature",
                stored.get("temperature", DEFAULT_TRANSLATE_TEMPERATURE),
            )
        )
        max_chunk_chars = int(
            override.get(
                "max_chunk_chars",
                stored.get("max_chunk_chars", para_raw["max_chunk_chars"]),
            )
        )

        return {
            "engine": engine,
            "mode": mode,
            "default_target_language": default_target_language,
            "inherit_paraphrase_model": inherit_paraphrase_model,
            "auto_extract_glossary": auto_extract_glossary,
            "provider": provider,
            "model": model,
            "base_url": base_url,
            "models": models_by_provider,
            "base_urls": base_urls_by_provider,
            "api_keys": para_raw["api_keys"],
            "system_prompt": system_prompt,
            "default_system_prompt": default_prompt,
            "temperature": temperature,
            "max_chunk_chars": max_chunk_chars,
            "has_override": has_override,
        }

    def get_translation_settings_public(
        self,
        user: User,
        novel_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        raw = self.get_translation_settings_raw(user, novel_id=novel_id)
        api_keys: Dict[str, str] = raw["api_keys"]
        configured_keys: Dict[str, Dict[str, Any]] = {
            pid: _build_configured_key_status(
                pid,
                preset,
                api_keys,
                raw["base_urls"],
                active_provider=raw["provider"],
                active_base_url=raw["base_url"],
            )
            for pid, preset in PROVIDER_PRESETS.items()
        }

        return {
            "engine": raw["engine"],
            "mode": raw["mode"],
            "default_target_language": raw["default_target_language"],
            "inherit_paraphrase_model": raw["inherit_paraphrase_model"],
            "auto_extract_glossary": raw["auto_extract_glossary"],
            "provider": raw["provider"],
            "model": raw["model"],
            "base_url": raw["base_url"],
            "models": raw["models"],
            "base_urls": raw["base_urls"],
            "system_prompt": raw["system_prompt"],
            "default_system_prompt": raw["default_system_prompt"],
            "default_localize_prompt": DEFAULT_TRANSLATE_LOCALIZE_PROMPT,
            "default_literal_prompt": DEFAULT_TRANSLATE_LITERAL_PROMPT,
            "temperature": raw["temperature"],
            "max_chunk_chars": raw["max_chunk_chars"],
            "configured_keys": configured_keys,
            "presets": self.get_presets(),
            "embedded_enabled": bool(ctx.config.translator.enabled),
            "has_override": raw["has_override"],
            "novel_id": novel_id,
        }

    def save_novel_translation_settings(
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
                extra["translation_settings"] = override
            else:
                extra.pop("translation_settings", None)
            novel.extra = extra
            sess.add(novel)
            sess.commit()

    def _resolve_translation_llm_config(
        self,
        raw: Dict[str, Any],
    ) -> Dict[str, Any]:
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

        if provider == "gemini" and model in _LEGACY_GEMINI_MODEL_ALIASES:
            model = _LEGACY_GEMINI_MODEL_ALIASES[model]

        base_url = (raw["base_url"] or preset.default_base_url).strip().rstrip("/")
        if not base_url:
            raise ValueError(f"No base URL specified for {preset.name}.")

        if not api_key and provider == "openclaw" and _is_loopback_base_url(base_url):
            api_key = _read_local_openclaw_gateway_token()

        return {
            "provider": provider,
            "protocol": preset.protocol,
            "api_key": api_key,
            "model": model,
            "base_url": base_url,
            "system_prompt": raw["system_prompt"] or raw["default_system_prompt"],
            "temperature": raw["temperature"],
            "max_chunk_chars": max(1500, min(48000, raw["max_chunk_chars"])),
        }

    def resolve_translation_config(
        self,
        user: User,
        novel_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Resolve effective translation engine ('llm' or 'embedded'), mode, and provider config."""
        raw = self.get_translation_settings_raw(user, novel_id=novel_id)
        engine = raw["engine"]
        mode = raw["mode"]
        auto_extract = raw["auto_extract_glossary"]

        if engine == "embedded":
            if not ctx.config.translator.enabled:
                raise ValueError("Built-in translator engine is disabled on this server.")
            return {
                "engine": "embedded",
                "mode": "literal",
                "auto_extract_glossary": True,
                "llm_cfg": None,
            }

        if engine == "llm":
            llm_cfg = self._resolve_translation_llm_config(raw)
            return {
                "engine": "llm",
                "mode": mode,
                "auto_extract_glossary": auto_extract,
                "llm_cfg": llm_cfg,
            }

        # engine == "auto": prefer LLM if configured, else fall back to embedded translator
        try:
            llm_cfg = self._resolve_translation_llm_config(raw)
            return {
                "engine": "llm",
                "mode": mode,
                "auto_extract_glossary": auto_extract,
                "llm_cfg": llm_cfg,
            }
        except ValueError:
            if ctx.config.translator.enabled:
                return {
                    "engine": "embedded",
                    "mode": "literal",
                    "auto_extract_glossary": True,
                    "llm_cfg": None,
                }
            raise

    @staticmethod
    def _apply_target_language_to_prompt(prompt: str, language: Any) -> str:
        lang_name = language_display_name(language)
        if "{target_language}" in prompt:
            return prompt.replace("{target_language}", lang_name)
        return (
            f"{prompt}\n\n"
            f"<target_language>\n"
            f"Write your entire output strictly in {lang_name}.\n"
            f"</target_language>"
        )

    def translate_html_llm(
        self,
        *,
        user: User,
        html_content: str,
        target_language: LanguageCode,
        novel_id: Optional[str] = None,
        source_language: Optional[str] = None,
        glossary: Optional[Dict[str, str]] = None,
        previous_context: str = "",
        context_meta: Optional[Dict[str, str]] = None,
        mode_override: Optional[str] = None,
        signal: Optional[Event] = None,
    ) -> Tuple[str, str, Dict[str, str]]:
        """Translate HTML content using the user's LLM provider with glossary locking & extraction.

        Returns:
            (translated_html, engine_label, extracted_new_terms)
        """
        signal = signal or Event()
        resolved = self.resolve_translation_config(user, novel_id=novel_id)
        llm_cfg = resolved.get("llm_cfg")
        if not llm_cfg:
            raise ValueError("LLM translation is not configured.")

        mode = mode_override if mode_override in ("localize", "literal") else resolved["mode"]
        auto_extract = bool(resolved.get("auto_extract_glossary", True))
        lang_name = language_display_name(target_language)

        base_prompt = llm_cfg["system_prompt"]
        if mode_override == "literal":
            base_prompt = DEFAULT_TRANSLATE_LITERAL_PROMPT
        elif mode_override == "localize":
            base_prompt = DEFAULT_TRANSLATE_LOCALIZE_PROMPT

        system_prompt = self._apply_target_language_to_prompt(base_prompt, target_language)
        if auto_extract:
            system_prompt = (
                f"{system_prompt}\n\n"
                + _GLOSSARY_EXTRACTION_INSTRUCTION.format(target_language=lang_name)
            )

        cfg = {**llm_cfg, "system_prompt": system_prompt}
        locked_html, token_to_pair, token_to_chosen = lock_glossary_terms(html_content)
        chunks = chunk_html_paragraphs(locked_html, max_chars=cfg["max_chunk_chars"])
        if not chunks:
            raise ValueError("Chapter content is empty.")

        known_glossary: Dict[str, str] = dict(glossary or {})
        accumulated_new_terms: Dict[str, str] = {}
        matched_terms_for_wrap: Dict[str, str] = {}
        translated_chunks: List[str] = []
        rolling_context = previous_context.strip()
        total = len(chunks)

        for idx, chunk in enumerate(chunks, start=1):
            if signal.is_set():
                raise AbortedException()

            chunk_tokens = sorted(set(_RE_TOKEN.findall(chunk)))
            chunk_ref_map = {t: token_to_chosen[t] for t in chunk_tokens if t in token_to_chosen}

            # Filter glossary to terms present in this chunk (including terms discovered in earlier chunks)
            active_glossary: Dict[str, str] = {}
            for raw_term, target_term in known_glossary.items():
                if raw_term and target_term and raw_term in chunk:
                    active_glossary[raw_term] = target_term
                    matched_terms_for_wrap[raw_term] = target_term

            logger.info(
                "LLM translating %s -> %s (mode=%s, chunk %d/%d) via %s/%s",
                novel_id or "chapter",
                target_language,
                mode,
                idx,
                total,
                cfg["provider"],
                cfg["model"],
            )

            translated_chunk, chunk_new_terms = self._translate_chunk_with_validation(
                cfg=cfg,
                chunk=chunk,
                target_language=lang_name,
                source_language=source_language,
                ref_map=chunk_ref_map,
                glossary_map=active_glossary,
                previous_context=rolling_context,
                context_meta=context_meta if idx == 1 else None,
                signal=signal,
            )

            for raw_term, target_term in chunk_new_terms.items():
                if raw_term not in known_glossary:
                    known_glossary[raw_term] = target_term
                    accumulated_new_terms[raw_term] = target_term
                matched_terms_for_wrap.setdefault(raw_term, known_glossary[raw_term])

            translated_chunks.append(translated_chunk)
            rolling_context = extract_tail_paragraphs(
                translated_chunk,
                count=3,
                token_to_chosen=token_to_chosen,
            )

        merged_locked = "\n".join(translated_chunks)
        restored_html = restore_glossary_terms(merged_locked, token_to_pair)
        wrapped_html = wrap_translated_glossary_spans(restored_html, matched_terms_for_wrap)
        engine_label = f"llm:{cfg['provider']}/{cfg['model']}"
        return wrapped_html, engine_label, accumulated_new_terms

    def _translate_chunk_with_validation(
        self,
        *,
        cfg: Dict[str, Any],
        chunk: str,
        target_language: str,
        source_language: Optional[str],
        ref_map: Dict[str, str],
        glossary_map: Dict[str, str],
        previous_context: str = "",
        context_meta: Optional[Dict[str, str]] = None,
        signal: Event,
    ) -> Tuple[str, Dict[str, str]]:
        user_prompt = self._build_translate_user_prompt(
            chunk=chunk,
            target_language=target_language,
            source_language=source_language,
            ref_map=ref_map,
            glossary_map=glossary_map,
            previous_context=previous_context,
            context_meta=context_meta,
        )
        raw_out = self._call_llm(cfg, cfg["system_prompt"], user_prompt, signal=signal)
        stripped_out, new_terms = extract_glossary_block(raw_out)
        cleaned = normalize_llm_html(stripped_out)
        missing = find_missing_tokens(chunk, cleaned)

        if missing:
            logger.warning(
                "Translation output dropped glossary tokens %s; retrying with correction",
                missing,
            )
            if signal.is_set():
                raise AbortedException()
            retry_prompt = (
                f"{user_prompt}\n\n"
                f"IMPORTANT CORRECTION: Your previous translation dropped these required glossary "
                f"placeholders: {', '.join(missing)}. Every single placeholder from the input "
                f"MUST appear verbatim in your translated HTML output. Translate the excerpt again "
                f"and ensure all placeholders are preserved."
            )
            raw_out = self._call_llm(cfg, cfg["system_prompt"], retry_prompt, signal=signal)
            stripped_out, retry_terms = extract_glossary_block(raw_out)
            if retry_terms:
                new_terms = retry_terms
            cleaned = normalize_llm_html(stripped_out)
            missing = find_missing_tokens(chunk, cleaned)
            if missing:
                raise ValueError(
                    f"LLM dropped required glossary placeholder(s) after retry: {', '.join(missing)}"
                )

        if not cleaned:
            raise ValueError("LLM returned empty translation.")

        return cleaned, new_terms

    @staticmethod
    def _build_translate_user_prompt(
        *,
        chunk: str,
        target_language: str,
        source_language: Optional[str] = None,
        ref_map: Optional[Dict[str, str]] = None,
        glossary_map: Optional[Dict[str, str]] = None,
        previous_context: str = "",
        context_meta: Optional[Dict[str, str]] = None,
    ) -> str:
        parts: List[str] = []
        header = f"Translate the following web novel excerpt into {target_language}."
        if source_language:
            header = (
                f"Translate the following web novel excerpt from "
                f"{language_display_name(source_language)} into {target_language}."
            )
        parts.append(header)

        if context_meta:
            meta_lines = [
                f"- {k}: {v}"
                for k, v in context_meta.items()
                if v and k in ("novel_title", "chapter_title")
            ]
            if meta_lines:
                parts.append("Story context:\n" + "\n".join(meta_lines))

        if glossary_map:
            parts.append(
                "Glossary (use these exact translations for matching terms):\n"
                + json.dumps(glossary_map, ensure_ascii=False, indent=2)
            )
        if ref_map:
            parts.append(
                "Locked placeholder reference (keep `[[TERM_N]]` tokens verbatim):\n"
                + json.dumps(ref_map, ensure_ascii=False, indent=2)
            )
        if previous_context:
            parts.append(
                "Previous translated paragraphs (READ-ONLY continuity context — do NOT repeat):\n"
                + previous_context
            )
        parts.append("Source HTML to translate:\n" + chunk)
        return "\n\n".join(parts)

    def translate_texts_llm(
        self,
        *,
        user: User,
        texts: List[str],
        target_language: LanguageCode,
        novel_id: Optional[str] = None,
        source_language: Optional[str] = None,
        glossary: Optional[Dict[str, str]] = None,
        context: str = "",
        signal: Optional[Event] = None,
    ) -> Tuple[List[str], str]:
        """Translate a small list of plain strings (e.g. novel/chapter titles) via LLM."""
        signal = signal or Event()
        if not texts:
            return [], ""

        resolved = self.resolve_translation_config(user, novel_id=novel_id)
        llm_cfg = resolved.get("llm_cfg")
        if not llm_cfg:
            raise ValueError("LLM translation is not configured.")

        lang_name = language_display_name(target_language)
        system_prompt = (
            f"You are a concise web novel translator. Translate each string in the input JSON array "
            f"into natural {lang_name}. Return ONLY a valid JSON array of translated strings with "
            f"the exact same length and order. No commentary or markdown fences."
        )
        parts: List[str] = []
        if context:
            parts.append(f"Context: {context}")
        if source_language:
            parts.append(f"Source language: {language_display_name(source_language)}")
        if glossary:
            relevant = {k: v for k, v in glossary.items() if any(k in t for t in texts)}
            if relevant:
                parts.append("Glossary:\n" + json.dumps(relevant, ensure_ascii=False))
        parts.append("Input JSON array:\n" + json.dumps(texts, ensure_ascii=False))

        raw_out = self._call_llm(
            llm_cfg,
            system_prompt,
            "\n\n".join(parts),
            signal=signal,
            expect_html=False,
        )
        cleaned = raw_out.strip()
        fence = _RE_CODE_FENCE.match(cleaned)
        if fence:
            cleaned = fence.group(1).strip()

        engine_label = f"llm:{llm_cfg['provider']}/{llm_cfg['model']}"
        try:
            parsed = json.loads(cleaned)
            if isinstance(parsed, list) and len(parsed) == len(texts):
                return [
                    strip_plain_html(str(x)) or orig for x, orig in zip(parsed, texts)
                ], engine_label
        except Exception:
            pass

        # Fallback: single string or line-by-line
        if len(texts) == 1 and cleaned:
            stripped = strip_plain_html(cleaned.strip('"').strip())
            return [stripped or texts[0]], engine_label
        lines = [strip_plain_html(line) for line in cleaned.splitlines() if line.strip()]
        if len(lines) == len(texts):
            return [l or orig for l, orig in zip(lines, texts)], engine_label
        return list(texts), engine_label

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
        if language:
            cfg = {
                **cfg,
                "system_prompt": self._apply_target_language_to_prompt(
                    cfg["system_prompt"], language
                ),
            }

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

        merged_locked = self._paraphrase_chunks(
            cfg=cfg,
            chunks=chunks,
            token_to_chosen=token_to_chosen,
            label=f"chapter {chapter.id}",
            signal=signal,
        )
        restored_html = restore_glossary_terms(merged_locked, token_to_pair)
        ctx.files.save_text(out_path, restored_html)
        return restored_html

    def paraphrase_merged_chapter(
        self,
        *,
        user: User,
        chapter: MergedChapter,
        language: Optional[LanguageCode] = None,
        force: bool = False,
        signal: Optional[Event] = None,
    ) -> str:
        """Paraphrase a merged chapter (original or translated) while preserving glossary spans."""
        signal = signal or Event()
        out_path = MergedChapter.paraphrased_path(chapter.novel_id, chapter.serial, language)

        if not force and ctx.files.exists(out_path):
            return ctx.files.load_text(out_path)

        source_html: Optional[str] = None
        if language:
            translation = ctx.merged_chapters.get_translation(chapter, language)
            if translation and translation.is_available:
                source_html = ctx.files.load_text(translation.content_file)
        elif chapter.is_available:
            source_html = ctx.files.load_text(chapter.content_file)

        if not source_html or not source_html.strip():
            raise ValueError("Merged chapter content is not available.")

        cfg = self.resolve_provider_config(user, novel_id=chapter.novel_id)
        if language:
            cfg = {
                **cfg,
                "system_prompt": self._apply_target_language_to_prompt(
                    cfg["system_prompt"], language
                ),
            }

        resolved_html = ctx.novels.apply_glossary(
            chapter.novel_id,
            language,
            source_html,
            keep_tags=True,
        )

        locked_html, token_to_pair, token_to_chosen = lock_glossary_terms(resolved_html)
        chunks = chunk_html_paragraphs(locked_html, max_chars=cfg["max_chunk_chars"])
        if not chunks:
            raise ValueError("Merged chapter content is empty.")

        merged_locked = self._paraphrase_chunks(
            cfg=cfg,
            chunks=chunks,
            token_to_chosen=token_to_chosen,
            label=f"merged chapter {chapter.id}",
            signal=signal,
        )
        restored_html = restore_glossary_terms(merged_locked, token_to_pair)
        ctx.files.save_text(out_path, restored_html)
        return restored_html

    def _paraphrase_chunks(
        self,
        *,
        cfg: Dict[str, Any],
        chunks: List[str],
        token_to_chosen: Dict[str, str],
        label: str,
        signal: Event,
    ) -> str:
        rewritten_chunks: List[str] = []
        previous_context = ""
        total = len(chunks)

        for idx, chunk in enumerate(chunks, start=1):
            if signal.is_set():
                raise AbortedException()

            chunk_tokens = sorted(set(_RE_TOKEN.findall(chunk)))
            chunk_ref_map = {t: token_to_chosen[t] for t in chunk_tokens if t in token_to_chosen}

            logger.info(
                "Paraphrasing %s (chunk %d/%d) via %s/%s",
                label,
                idx,
                total,
                cfg["provider"],
                cfg["model"],
            )
            rewritten = self._paraphrase_chunk_with_validation(
                cfg=cfg,
                chunk=chunk,
                ref_map=chunk_ref_map,
                previous_context=previous_context,
                signal=signal,
            )
            rewritten_chunks.append(rewritten)
            previous_context = extract_tail_paragraphs(
                rewritten,
                count=3,
                token_to_chosen=token_to_chosen,
            )

        return "\n".join(rewritten_chunks)

    def _paraphrase_chunk_with_validation(
        self,
        *,
        cfg: Dict[str, Any],
        chunk: str,
        ref_map: Dict[str, str],
        previous_context: str = "",
        signal: Event,
    ) -> str:
        user_prompt = self._build_user_prompt(
            chunk,
            ref_map,
            previous_context=previous_context,
        )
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
    def _build_user_prompt(
        chunk: str,
        ref_map: Dict[str, str],
        previous_context: str = "",
    ) -> str:
        parts: List[str] = []
        if ref_map:
            parts.append(
                "Glossary term reference map (READ-ONLY — keep the `[[TERM_N]]` tokens verbatim "
                "in your output; use these values only for grammar, gender, and context):\n"
                + json.dumps(ref_map, ensure_ascii=False, indent=2)
            )
        if previous_context:
            parts.append(
                "Previous localized paragraphs (READ-ONLY context for continuity, tone, and "
                "pronouns — do NOT repeat or include these in your output):\n"
                + previous_context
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
        expect_html: bool = True,
    ) -> str:
        if signal.is_set():
            raise AbortedException()

        if cfg["provider"] in ("ag-local-bridge", "openclaw"):
            if expect_html:
                system_prompt = f"{_AG_BRIDGE_SYSTEM_OVERRIDE}\n\n{system_prompt}"
                user_prompt = f"{user_prompt}\n\n{_AG_BRIDGE_USER_SUFFIX}"
            else:
                system_prompt = f"{_AG_BRIDGE_JSON_SYSTEM_OVERRIDE}\n\n{system_prompt}"
                user_prompt = f"{user_prompt}\n\n{_AG_BRIDGE_JSON_USER_SUFFIX}"

        if cfg["protocol"] == "gemini":
            return self._call_gemini(cfg, system_prompt, user_prompt, signal=signal)
        return self._call_openai_compatible(cfg, system_prompt, user_prompt, signal=signal)

    @staticmethod
    def _is_gemini_4(model: str) -> bool:
        return model.lower().startswith("gemini-4-")

    @staticmethod
    def _gemini_thinking_level(model: str) -> Optional[str]:
        m = model.lower()
        if m.startswith("gemini-4-") or m.startswith("gemini-3.8-"):
            return "low"
        if m.startswith(("gemini-3.6-", "gemini-3.5-", "gemini-3.1-", "gemini-3-flash")):
            return "minimal"
        return None

    @staticmethod
    def _parse_retry_delay_seconds(resp: httpx.Response, attempt: int) -> float:
        retry_after = resp.headers.get("retry-after")
        if retry_after:
            try:
                return max(1.0, min(_GEMINI_MAX_RETRY_DELAY_SEC, float(retry_after.strip())))
            except ValueError:
                pass

        try:
            body = resp.json()
            if isinstance(body, dict):
                details = (body.get("error") or {}).get("details") or []
                for item in details:
                    if isinstance(item, dict) and item.get("retryDelay"):
                        match = _RE_RETRY_DELAY.search(str(item["retryDelay"]))
                        if match:
                            return max(
                                1.0,
                                min(_GEMINI_MAX_RETRY_DELAY_SEC, float(match.group(1))),
                            )
                message = str((body.get("error") or {}).get("message") or "")
                match = _RE_RETRY_DELAY.search(message)
                if match:
                    return max(1.0, min(_GEMINI_MAX_RETRY_DELAY_SEC, float(match.group(1))))
        except Exception:
            pass

        return min(_GEMINI_MAX_RETRY_DELAY_SEC, 2.0 * (2**attempt))

    @staticmethod
    def _classify_gemini_429(resp: httpx.Response, detail: str, model: str) -> Optional[str]:
        raw_lower = f"{detail} {resp.text[:1000]}".lower()
        if "limit: 0" in raw_lower or "not available on the free tier" in raw_lower:
            return (
                f"Gemini model '{model}' is not available on the Free Tier (quota limit is 0). "
                f"Switch to a Free Tier model such as gemini-3.8-flash or gemini-3.5-flash-lite, "
                f"or enable billing in Google AI Studio. ({detail})"
            )
        if (
            "generaterequestsperday" in raw_lower
            or "requestsperday" in raw_lower
            or "per day" in raw_lower
            or "daily" in raw_lower
        ):
            return (
                f"Gemini daily Free Tier quota (RPD) exhausted for '{model}'. "
                f"Daily limits reset at midnight Pacific, or try switching to another Free Tier "
                f"model (e.g., gemini-3.5-flash-lite). ({detail})"
            )
        return None

    def _call_gemini(
        self,
        cfg: Dict[str, Any],
        system_prompt: str,
        user_prompt: str,
        *,
        signal: Optional[Event] = None,
    ) -> str:
        signal = signal or Event()
        model = cfg["model"]
        url = f"{cfg['base_url']}/models/{model}:generateContent"

        generation_config: Dict[str, Any] = {}
        # Gemini 4 ignores in-range temperature and returns 400 for out-of-range values
        if not self._is_gemini_4(model):
            generation_config["temperature"] = cfg["temperature"]

        thinking_level = self._gemini_thinking_level(model)
        if thinking_level:
            generation_config["thinkingConfig"] = {"thinkingLevel": thinking_level}

        payload: Dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": generation_config,
            "safetySettings": _GEMINI_SAFETY_SETTINGS,
        }
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": cfg["api_key"],
        }

        resp: Optional[httpx.Response] = None
        for attempt in range(_GEMINI_MAX_RETRIES + 1):
            if signal.is_set():
                raise AbortedException()

            try:
                with httpx.Client(timeout=httpx.Timeout(180.0, connect=30.0)) as client:
                    resp = client.post(url, headers=headers, json=payload)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                if attempt < _GEMINI_MAX_RETRIES:
                    delay = min(_GEMINI_MAX_RETRY_DELAY_SEC, 2.0 * (2**attempt))
                    logger.warning(
                        "Gemini request failed (%s); retrying in %.1fs (%d/%d)",
                        exc,
                        delay,
                        attempt + 1,
                        _GEMINI_MAX_RETRIES,
                    )
                    if signal.wait(delay):
                        raise AbortedException()
                    continue
                raise ValueError(f"Gemini API network error: {exc}") from exc

            if resp.status_code == 429:
                detail = self._extract_error_message(resp)
                non_retryable = self._classify_gemini_429(resp, detail, model)
                if non_retryable:
                    raise ValueError(non_retryable)
                if attempt < _GEMINI_MAX_RETRIES:
                    delay = self._parse_retry_delay_seconds(resp, attempt)
                    logger.warning(
                        "Gemini rate limited (429) for %s; waiting %.1fs before retry (%d/%d)",
                        model,
                        delay,
                        attempt + 1,
                        _GEMINI_MAX_RETRIES,
                    )
                    if signal.wait(delay):
                        raise AbortedException()
                    continue
                raise ValueError(
                    f"Gemini API rate limited (429) after {_GEMINI_MAX_RETRIES + 1} attempts: {detail}"
                )

            if resp.status_code in _GEMINI_RETRYABLE_STATUS_CODES:
                detail = self._extract_error_message(resp)
                if attempt < _GEMINI_MAX_RETRIES:
                    delay = self._parse_retry_delay_seconds(resp, attempt)
                    logger.warning(
                        "Gemini transient error (%d) for %s; waiting %.1fs before retry (%d/%d)",
                        resp.status_code,
                        model,
                        delay,
                        attempt + 1,
                        _GEMINI_MAX_RETRIES,
                    )
                    if signal.wait(delay):
                        raise AbortedException()
                    continue
                raise ValueError(f"Gemini API error ({resp.status_code}): {detail}")

            break

        assert resp is not None
        if resp.status_code == 404 and cfg["provider"] == "openclaw":
            raise ValueError(
                "OpenClaw Gateway returned 404 for /v1/chat/completions. "
                "Enable `gateway.http.endpoints.chatCompletions.enabled = true` in "
                "~/.openclaw/openclaw.json and ensure OpenClaw Gateway is running."
            )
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
        text = "".join(
            p.get("text", "")
            for p in parts
            if isinstance(p, dict) and not p.get("thought")
        )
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
        *,
        signal: Optional[Event] = None,
    ) -> str:
        signal = signal or Event()
        url = f"{cfg['base_url']}/chat/completions"
        headers: Dict[str, str] = {"Content-Type": "application/json"}
        if cfg["api_key"]:
            headers["Authorization"] = f"Bearer {cfg['api_key']}"
        if cfg["provider"] == "openrouter":
            headers["HTTP-Referer"] = "http://localhost:5173"
            headers["X-Title"] = "LNCrawl AI Light Novel Editor"

        payload_model = cfg["model"]
        openclaw_agent_id: Optional[str] = None
        if cfg["provider"] == "openclaw":
            payload_model, openclaw_agent_id, model_override = _resolve_openclaw_routing(
                cfg["model"]
            )
            if model_override:
                headers["x-openclaw-model"] = model_override

        payload: Dict[str, Any] = {
            "model": payload_model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        # ag-local-bridge ignores temperature; sampling is governed by model thinking effort.
        if cfg["provider"] != "ag-local-bridge":
            payload["temperature"] = cfg["temperature"]

        resp: Optional[httpx.Response] = None
        for attempt in range(_GEMINI_MAX_RETRIES + 1):
            if signal.is_set():
                raise AbortedException()

            req_headers = dict(headers)
            if openclaw_agent_id:
                req_headers["x-openclaw-session-key"] = (
                    f"agent:{openclaw_agent_id}:dashboard:incognito-{uuid.uuid4().hex}"
                )

            try:
                with httpx.Client(timeout=httpx.Timeout(300.0, connect=30.0)) as client:
                    resp = client.post(url, headers=req_headers, json=payload)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                if attempt < _GEMINI_MAX_RETRIES:
                    delay = min(_GEMINI_MAX_RETRY_DELAY_SEC, 2.0 * (2**attempt))
                    logger.warning(
                        "%s request failed (%s); retrying in %.1fs (%d/%d)",
                        cfg["provider"],
                        exc,
                        delay,
                        attempt + 1,
                        _GEMINI_MAX_RETRIES,
                    )
                    if signal.wait(delay):
                        raise AbortedException()
                    continue
                raise ValueError(f"{cfg['provider']} API network error: {exc}") from exc

            if resp.status_code == 429 or resp.status_code in _GEMINI_RETRYABLE_STATUS_CODES:
                detail = self._extract_error_message(resp)
                if attempt < _GEMINI_MAX_RETRIES:
                    delay = self._parse_retry_delay_seconds(resp, attempt)
                    logger.warning(
                        "%s transient/rate-limit error (%d) for %s; waiting %.1fs before retry (%d/%d)",
                        cfg["provider"],
                        resp.status_code,
                        cfg["model"],
                        delay,
                        attempt + 1,
                        _GEMINI_MAX_RETRIES,
                    )
                    if signal.wait(delay):
                        raise AbortedException()
                    continue
                raise ValueError(f"{cfg['provider']} API error ({resp.status_code}): {detail}")

            break

        assert resp is not None
        if resp.status_code == 404 and cfg["provider"] == "openclaw":
            raise ValueError(
                "OpenClaw Gateway returned 404 for /v1/chat/completions. "
                "Enable `gateway.http.endpoints.chatCompletions.enabled = true` in "
                "~/.openclaw/openclaw.json and ensure OpenClaw Gateway is running."
            )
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
