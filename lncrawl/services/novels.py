import base64
import hashlib
import html
import logging
import re
import shutil
from threading import Lock
import time
from typing import Any, Dict, List, Optional, Tuple, Union
from urllib.parse import quote

import httpx
import sqlmodel as sq

from ..context import ctx
from ..dao import (
    Artifact,
    ChapterTranslation,
    LanguageCode,
    Novel,
    NovelGlossary,
    NovelSort,
    NovelTag,
    NovelTranslation,
    VolumeTranslation,
)
from ..exceptions import ServerErrors
from ..server.models import Paginated

_RE_GLOSSARY_SPAN = re.compile(
    r'<span\s+data-glossary-term="([^"]*)">(.*?)</span>',
    re.DOTALL,
)
_RE_HTML_TOKEN = re.compile(
    r'(<span\s+data-glossary-term="[^"]*">.*?</span>|<[^>]+>)',
    re.DOTALL,
)
_RE_ASCII_WORD = re.compile(r"[A-Za-z0-9_]")
_RE_WTRLAB_RAW_ID = re.compile(r"/(?:novel/|serie-)(\d+)")
_RE_WTRLAB_HASH_STRIP = re.compile(r"[.·\-?？。_]")
_RE_WTRLAB_DEBRAND = re.compile(
    r'%\{(?:"([^"]*)":([^"}]+)|([^|{}%\x00-\x1f\x7f\u2028\u2029]+)\|([A-Za-z0-9+/=-]+))\}'
)
_WTRLAB_ALIAS_STOPWORDS = frozenset(
    {
        "the", "and", "for", "are", "but", "not", "you", "all", "can", "her",
        "was", "one", "our", "out", "day", "had", "has", "his", "how", "man",
        "new", "now", "old", "see", "two", "way", "who", "boy", "did", "its",
        "let", "put", "say", "she", "too", "use", "yes", "may", "this", "that",
        "with", "have", "from", "they", "will", "what", "when", "make", "like",
        "time", "just", "know", "take", "into", "year", "your", "good", "some",
        "them", "than", "then", "look", "only", "come", "over", "also", "back",
        "after", "work", "well", "even", "want", "give", "most", "very", "here",
    }
)
_WTRLAB_INDEX_TTL = 1800.0  # 30 minutes
_GLOSSARY_REGEX_CACHE_MAX = 64
logger = logging.getLogger(__name__)
_glossary_locks: Dict[str, Lock] = {}
_glossary_locks_guard = Lock()
_wtrlab_terms_index_cache: Dict[str, Tuple[float, Dict[str, Any]]] = {}
_wtrlab_terms_index_guard = Lock()
_glossary_regex_cache: Dict[str, re.Pattern[str]] = {}
_glossary_regex_cache_guard = Lock()


def _compute_wtrlab_term_hash(term: str) -> str:
    return _RE_WTRLAB_HASH_STRIP.sub("", term or "")


def _extract_wtrlab_raw_id(url_or_id: str) -> Optional[str]:
    val = (url_or_id or "").strip()
    if not val:
        return None
    if re.fullmatch(r"\d+", val):
        return val
    m = _RE_WTRLAB_RAW_ID.search(val)
    return m.group(1) if m else None


def _decode_wtrlab_b64(encoded: str) -> Optional[str]:
    if not encoded:
        return None
    normalized = encoded.replace("-", "+").replace("_", "/").rstrip("=")
    if not re.fullmatch(r"[A-Za-z0-9+/]*", normalized) or len(normalized) % 4 == 1:
        return None
    padded = normalized + "=" * ((4 - len(normalized) % 4) % 4)
    try:
        return base64.b64decode(padded).decode("utf-8")
    except Exception:
        return None


def _resolve_wtrlab_debrand(text: str) -> str:
    if not text or "%{" not in text:
        return text

    def _replace(match: re.Match[str]) -> str:
        if match.group(1) is not None:
            safe, b64 = match.group(1), match.group(2)
        else:
            safe, b64 = match.group(3), match.group(4)
        decoded = _decode_wtrlab_b64(b64)
        return decoded if decoded is not None else safe

    return _RE_WTRLAB_DEBRAND.sub(_replace, text)


def _is_usable_wtrlab_alias(alias: str) -> bool:
    s = alias.strip()
    if not s:
        return False
    # Skip very short pure-ASCII strings (e.g. "Li", "He", "AI") to avoid noisy highlights
    if s.isascii() and len(s) < 3:
        return False
    if s.lower() in _WTRLAB_ALIAS_STOPWORDS:
        return False
    return True


def _get_wtrlab_terms_index(raw_id: str, *, force_refresh: bool = False) -> Dict[str, Any]:
    """Fetch and cache WTR-Lab's glossary index for a novel.

    Maps each normalized term hash to its owning WTR-Lab source_id(s) (e.g.
    `id.generic.36` for shared fandom glossaries vs `id.raw.<raw_id>` for
    novel-specific terms), plus built-in alternative translations, defaults,
    and an English-variant -> raw-term alias map for cross-source matching.
    """
    now = time.monotonic()
    if not force_refresh:
        with _wtrlab_terms_index_guard:
            cached = _wtrlab_terms_index_cache.get(raw_id)
            if cached and now - cached[0] < _WTRLAB_INDEX_TTL:
                return cached[1]

    term_sources: Dict[str, List[str]] = {}
    all_sources: List[str] = []
    variants: Dict[str, List[str]] = {}
    glossaries_meta: List[Dict[str, Any]] = []
    defaults: Dict[str, str] = {}
    aliases: Dict[str, str] = {}

    url = f"https://wtr-lab.com/api/v2/reader/terms/{quote(raw_id)}.json"
    try:
        resp = httpx.get(url, timeout=12.0)
        if resp.status_code == 200:
            payload = resp.json()
            raw_glossaries = [
                g for g in (payload.get("glossaries") or []) if isinstance(g, dict)
            ]

            def _glossary_sort_key(g: Dict[str, Any]) -> int:
                g_data = g.get("data") if isinstance(g.get("data"), dict) else {}
                g_type = g_data.get("type") or (
                    "generic"
                    if g.get("id") is not None and g.get("raw_id") is None
                    else "raw"
                )
                return 0 if g_type == "generic" else 1

            # Process generic/fandom glossaries before novel-specific raw glossaries
            # so shared fandom terminology takes priority on overlapping aliases.
            for g in sorted(raw_glossaries, key=_glossary_sort_key):
                g_data = g.get("data") if isinstance(g.get("data"), dict) else {}
                g_type = g_data.get("type") or (
                    "generic"
                    if g.get("id") is not None and g.get("raw_id") is None
                    else "raw"
                )
                g_id = (
                    g_data.get("id")
                    if g_data.get("id") is not None
                    else (g.get("id") if g.get("id") is not None else g.get("raw_id"))
                )
                if g_id is None:
                    continue
                source_id = f"id.{g_type}.{g_id}"
                if source_id not in all_sources:
                    all_sources.append(source_id)

                g_title = _resolve_wtrlab_debrand(
                    str(
                        g_data.get("title")
                        or g_data.get("name")
                        or g.get("title")
                        or g.get("name")
                        or (f"Fandom #{g_id}" if g_type == "generic" else f"Novel #{g_id}")
                    ).strip()
                )
                entries = g_data.get("terms") or []
                valid_count = 0

                for entry in entries:
                    if not isinstance(entry, list) or len(entry) < 2:
                        continue
                    en_list = entry[0] if isinstance(entry[0], list) else [entry[0]]
                    zh = str(entry[1] or "").strip()
                    if not zh:
                        continue
                    thash = _compute_wtrlab_term_hash(zh)
                    if not thash:
                        continue
                    valid_count += 1
                    src_list = term_sources.setdefault(thash, [])
                    if source_id not in src_list:
                        if g_type == "generic":
                            src_list.insert(0, source_id)
                        else:
                            src_list.append(source_id)
                    var_list = variants.setdefault(thash, [])
                    for candidate in en_list:
                        val = str(candidate or "").strip()
                        if not val:
                            continue
                        if val not in var_list:
                            var_list.append(val)
                        defaults.setdefault(zh, val)
                        if _is_usable_wtrlab_alias(val):
                            aliases.setdefault(val, zh)

                glossaries_meta.append(
                    {
                        "source_id": source_id,
                        "type": g_type,
                        "id": str(g_id),
                        "title": g_title,
                        "term_count": valid_count,
                    }
                )
    except Exception as err:
        logger.warning("Failed to fetch WTR-Lab terms index for raw_id=%s: %s", raw_id, err)

    index_data = {
        "term_sources": term_sources,
        "all_sources": all_sources,
        "variants": variants,
        "glossaries": glossaries_meta,
        "defaults": defaults,
        "aliases": aliases,
    }
    with _wtrlab_terms_index_guard:
        _wtrlab_terms_index_cache[raw_id] = (now, index_data)
    return index_data


def _get_compiled_glossary_regex(ordered_keys: List[str]) -> re.Pattern[str]:
    sig_input = "\x00".join(ordered_keys).encode("utf-8", errors="ignore")
    cache_key = hashlib.blake2b(sig_input, digest_size=16).hexdigest()
    with _glossary_regex_cache_guard:
        cached = _glossary_regex_cache.get(cache_key)
        if cached is not None:
            return cached

    pattern_parts: List[str] = []
    for key in ordered_keys:
        escaped = re.escape(key)
        prefix = r"\b" if _RE_ASCII_WORD.match(key[0]) else ""
        suffix = r"\b" if _RE_ASCII_WORD.match(key[-1]) else ""
        pattern_parts.append(f"{prefix}{escaped}{suffix}")

    compiled = re.compile("|".join(pattern_parts))
    with _glossary_regex_cache_guard:
        if len(_glossary_regex_cache) >= _GLOSSARY_REGEX_CACHE_MAX:
            _glossary_regex_cache.clear()
        _glossary_regex_cache[cache_key] = compiled
    return compiled


def _glossary_lock(novel_id: str, language: str) -> Lock:
    key = f"{novel_id}:{language}"
    with _glossary_locks_guard:
        lock = _glossary_locks.get(key)
        if lock is None:
            lock = Lock()
            _glossary_locks[key] = lock
        return lock


class NovelService:
    def list(
        self,
        search: str = "",
        offset: int = 0,
        limit: int = 20,
        domain: str = "",
        language: Optional[str] = None,
        tags: Optional[List[str]] = None,
        manga: Optional[bool] = None,
        mtl: Optional[bool] = None,
        min_chapters: int = 0,
        sort: NovelSort = NovelSort.updated,
    ) -> Paginated[Novel]:
        with ctx.db.session() as sess:
            stmt = sq.select(Novel)
            cnt = sq.select(sq.func.count()).select_from(Novel)

            # Apply filters
            conditions: List[Any] = []

            if domain:
                conditions.append(sq.col(Novel.url).ilike(f"%{domain}%"))

            if search:
                conditions.append(
                    sq.or_(
                        sq.col(Novel.title).ilike(f"%{search}%"),
                        sq.col(Novel.authors).ilike(f"%{search}%"),
                        sq.col(Novel.synopsis).ilike(f"%{search}%"),
                    )
                )

            if language:
                conditions.append(sq.col(Novel.language) == language)

            if manga is not None:
                conditions.append(sq.col(Novel.manga).is_(manga))
            if mtl is not None:
                conditions.append(sq.col(Novel.mtl).is_(mtl))

            if min_chapters > 0:
                conditions.append(sq.col(Novel.chapter_count) >= min_chapters)

            if tags:
                # Match all selected tags via the indexed association table.
                wanted = sorted(set(tags))
                tag_match = (
                    sq.select(NovelTag.novel_id)
                    .where(sq.col(NovelTag.tag_name).in_(wanted))
                    .group_by(NovelTag.novel_id)
                    .having(sq.func.count(sq.col(NovelTag.tag_name)) == len(wanted))
                )
                conditions.append(sq.col(Novel.id).in_(tag_match))

            if conditions:
                cnd = sq.and_(*conditions)
                stmt = stmt.where(cnd)
                cnt = cnt.where(cnd)

            # Apply sorting
            if sort == NovelSort.popular:
                stmt = stmt.order_by(
                    sq.desc(Novel.popularity),
                    sq.desc(Novel.updated_at),
                )
            elif sort == NovelSort.created:
                stmt = stmt.order_by(sq.desc(Novel.created_at))
            elif sort == NovelSort.chapters:
                stmt = stmt.order_by(sq.desc(Novel.chapter_count))
            elif sort == NovelSort.title_asc:
                stmt = stmt.order_by(sq.asc(Novel.title))
            elif sort == NovelSort.title_desc:
                stmt = stmt.order_by(sq.desc(Novel.title))
            else:
                stmt = stmt.order_by(sq.desc(Novel.updated_at))

            # Apply pagination
            stmt = stmt.offset(offset).limit(limit)

            total = sess.exec(cnt).one()
            items = sess.exec(stmt).all()

            return Paginated(
                total=total,
                offset=offset,
                limit=limit,
                items=list(items),
            )

    def list_tags(self) -> Dict[str, int]:
        with ctx.db.session() as sess:
            rows = sess.exec(
                sq.select(NovelTag.tag_name, sq.func.count())
                .group_by(NovelTag.tag_name)
                .order_by(
                    sq.desc(sq.func.count()),
                    sq.asc(NovelTag.tag_name),
                )
            ).all()
        return {name: count for name, count in rows}

    def list_domains(self) -> Dict[str, int]:
        with ctx.db.session() as sess:
            domains = sess.exec(
                sq.select(
                    Novel.domain,
                    sq.func.count(sq.col(Novel.id)).label("total_novels"),
                ).group_by(Novel.domain)
            ).all()
        return {domain: total_novels for domain, total_novels in domains}

    def get(self, novel_id: str, language: Optional[LanguageCode] = None) -> Novel:
        with ctx.db.session() as sess:
            novel = sess.get(Novel, novel_id)
            if not novel:
                raise ServerErrors.no_such_novel
        if language:
            translation = self.get_novel_translation(novel, language)
            if translation:
                novel.title = translation.title or novel.title
                novel.authors = translation.authors or novel.authors
                novel.synopsis = translation.synopsis or novel.synopsis
        return novel

    def list_translation_languages(self, novel_id: str) -> List[LanguageCode]:
        from ..dao import ChapterTranslation, MergedChapterTranslation

        with ctx.db.session() as sess:
            novel_langs = sess.exec(
                sq.select(NovelTranslation.language).where(
                    NovelTranslation.novel_id == novel_id,
                )
            ).all()
            chapter_langs = sess.exec(
                sq.select(sq.distinct(ChapterTranslation.language)).where(
                    ChapterTranslation.novel_id == novel_id,
                )
            ).all()
            merged_langs = sess.exec(
                sq.select(sq.distinct(MergedChapterTranslation.language)).where(
                    MergedChapterTranslation.novel_id == novel_id,
                )
            ).all()
            seen = sorted({str(lang) for lang in (*novel_langs, *chapter_langs, *merged_langs) if lang})
            out: List[LanguageCode] = []
            for lang in seen:
                try:
                    out.append(LanguageCode(lang))
                except ValueError:
                    continue
            return out

    def get_novel_translation(self, novel: Novel, language: LanguageCode):
        lang = language.value if isinstance(language, LanguageCode) else str(language)
        with ctx.db.session() as sess:
            return sess.exec(
                sq.select(NovelTranslation)
                .where(
                    NovelTranslation.novel_id == novel.id,
                    NovelTranslation.language == lang,
                )
                .limit(1)
            ).first()

    def list_glossaries(
        self,
        novel_id: str,
        language: Optional[LanguageCode] = None,
    ) -> Dict[str, Dict[str, str]]:
        """Map of glossary terms for a novel, keyed by language."""
        with ctx.db.session() as sess:
            stmt = sq.select(NovelGlossary).where(sq.col(NovelGlossary.novel_id) == novel_id)
            if language:
                stmt = stmt.where(sq.col(NovelGlossary.language) == language.value)
            rows = sess.exec(stmt).all()
            return {row.language: dict(row.terms) for row in rows}

    def update_glossary(
        self,
        novel_id: str,
        language: LanguageCode,
        terms: Dict[str, str],
    ) -> Dict[str, str]:
        """Replace the glossary terms of a novel for one target language."""
        cleaned = {
            key.strip(): value.strip()
            for key, value in terms.items()
            if key.strip() and value.strip()
        }
        with ctx.db.session() as sess:
            if not sess.get(Novel, novel_id):
                raise ServerErrors.no_such_novel
            row = sess.exec(
                sq.select(NovelGlossary)
                .where(
                    sq.col(NovelGlossary.novel_id) == novel_id,
                    sq.col(NovelGlossary.language) == language.value,
                )
                .limit(1)
            ).first()
            if row:
                row.terms = cleaned
                sess.add(row)
            elif cleaned:
                sess.add(
                    NovelGlossary(
                        novel_id=novel_id,
                        language=language.value,
                        terms=cleaned,
                    )
                )
            sess.commit()
        return cleaned

    def seed_glossary(
        self,
        novel_id: str,
        language: Union[LanguageCode, str],
        terms: Dict[str, str],
    ) -> None:
        """Add missing glossary terms for a novel without overwriting existing entries."""
        lang = language.value if isinstance(language, LanguageCode) else (language or "en")
        cleaned = {
            key.strip(): value.strip()
            for key, value in terms.items()
            if isinstance(key, str) and isinstance(value, str) and key.strip() and value.strip()
        }
        if not cleaned:
            return
        with _glossary_lock(novel_id, lang), ctx.db.session() as sess:
            row = sess.exec(
                sq.select(NovelGlossary)
                .where(
                    sq.col(NovelGlossary.novel_id) == novel_id,
                    sq.col(NovelGlossary.language) == lang,
                )
                .limit(1)
            ).first()
            if row:
                merged = dict(row.terms)
                extra = dict(row.extra or {})
                defaults = dict(extra.get("defaults") or {})
                changed = False
                for key, value in cleaned.items():
                    if key not in merged:
                        merged[key] = value
                        changed = True
                    if key not in defaults:
                        defaults[key] = value
                        changed = True
                if not changed:
                    return
                row.terms = merged
                extra["defaults"] = defaults
                row.extra = extra
                sess.add(row)
            else:
                sess.add(
                    NovelGlossary(
                        novel_id=novel_id,
                        language=lang,
                        terms=cleaned,
                        extra={"defaults": dict(cleaned)},
                    )
                )
            sess.commit()

    def search_wtrlab(self, query: str) -> List[Dict[str, Any]]:
        """Search WTR-Lab novels by title so non-WTR-Lab novels can link a glossary."""
        text = (query or "").strip()
        if not text:
            return []
        try:
            resp = httpx.post(
                "https://wtr-lab.com/api/search",
                json={"text": text},
                timeout=12.0,
            )
            if resp.status_code != 200:
                return []
            payload = resp.json()
        except Exception as err:
            logger.warning("Failed to search WTR-Lab for %r: %s", text, err)
            return []

        results: List[Dict[str, Any]] = []
        for item in payload.get("data") or []:
            if not isinstance(item, dict):
                continue
            raw_id = item.get("raw_id")
            if raw_id is None:
                continue
            slug = str(item.get("slug") or "").strip()
            data = item.get("data") if isinstance(item.get("data"), dict) else {}
            title = _resolve_wtrlab_debrand(str(data.get("title") or "").strip())
            author = _resolve_wtrlab_debrand(str(data.get("author") or "").strip())
            url = f"https://wtr-lab.com/en/serie-{raw_id}" + (f"/{slug}" if slug else "")
            results.append(
                {
                    "raw_id": str(raw_id),
                    "slug": slug,
                    "url": url,
                    "title": title or f"Series #{raw_id}",
                    "author": author,
                    "chapter_count": int(item.get("chapter_count") or 0),
                    "status": "Ongoing" if item.get("status") else "Completed",
                }
            )
        return results

    @staticmethod
    def _format_wtrlab_link_response(
        novel: Novel,
        wtrlab_source: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        native = novel.domain == "wtr-lab.com"
        if not isinstance(wtrlab_source, dict) or not wtrlab_source.get("raw_id"):
            native_raw_id = _extract_wtrlab_raw_id(novel.url or "") if native else None
            return {
                "linked": False,
                "native_wtrlab": native,
                "raw_id": native_raw_id,
                "url": novel.url if native else None,
                "title": novel.title if native else None,
                "mode": "highlight",
                "glossaries": [],
                "alias_count": 0,
                "term_count": 0,
                "synced_at": None,
            }
        aliases = wtrlab_source.get("aliases")
        return {
            "linked": True,
            "native_wtrlab": native,
            "raw_id": str(wtrlab_source.get("raw_id")),
            "url": wtrlab_source.get("url"),
            "title": wtrlab_source.get("title"),
            "mode": wtrlab_source.get("mode") or "highlight",
            "glossaries": list(wtrlab_source.get("glossaries") or []),
            "alias_count": len(aliases) if isinstance(aliases, dict) else 0,
            "term_count": int(wtrlab_source.get("term_count") or 0),
            "synced_at": wtrlab_source.get("synced_at"),
        }

    def get_wtrlab_glossary_link(
        self,
        novel_id: str,
        language: Union[LanguageCode, str, None] = None,
    ) -> Dict[str, Any]:
        novel = self.get(novel_id)
        lang = language.value if isinstance(language, LanguageCode) else (language or novel.language or "en")
        with ctx.db.session() as sess:
            row = sess.exec(
                sq.select(NovelGlossary)
                .where(
                    sq.col(NovelGlossary.novel_id) == novel_id,
                    sq.col(NovelGlossary.language) == lang,
                )
                .limit(1)
            ).first()
            wtrlab_source = (row.extra or {}).get("wtrlab_source") if row else None
        return self._format_wtrlab_link_response(novel, wtrlab_source)

    def link_wtrlab_glossary(
        self,
        novel_id: str,
        url_or_raw_id: str,
        *,
        language: Union[LanguageCode, str, None] = None,
        mode: str = "highlight",
        title: Optional[str] = None,
        force_refresh: bool = False,
    ) -> Dict[str, Any]:
        """Link a WTR-Lab series (and its attached FF/fandom + novel glossaries) to any novel."""
        novel = self.get(novel_id)
        lang = language.value if isinstance(language, LanguageCode) else (language or novel.language or "en")

        raw_id = _extract_wtrlab_raw_id(url_or_raw_id)
        if not raw_id:
            raise ValueError("Invalid WTR-Lab URL or series ID")

        clean_mode = mode if mode in ("highlight", "replace") else "highlight"
        terms_index = _get_wtrlab_terms_index(raw_id, force_refresh=force_refresh)
        aliases: Dict[str, str] = dict(terms_index.get("aliases") or {})
        wtrlab_defaults: Dict[str, str] = dict(terms_index.get("defaults") or {})
        glossaries_meta: List[Dict[str, Any]] = list(terms_index.get("glossaries") or [])

        raw_input = (url_or_raw_id or "").strip()
        canonical_url = (
            raw_input
            if raw_input.startswith(("http://", "https://"))
            else f"https://wtr-lab.com/en/serie-{raw_id}"
        )

        wtrlab_source: Dict[str, Any] = {
            "raw_id": raw_id,
            "url": canonical_url,
            "title": (title or "").strip() or None,
            "mode": clean_mode,
            "glossaries": glossaries_meta,
            "aliases": aliases,
            "defaults": wtrlab_defaults,
            "term_count": len(wtrlab_defaults),
            "synced_at": int(time.time()),
        }

        with _glossary_lock(novel_id, lang), ctx.db.session() as sess:
            row = sess.exec(
                sq.select(NovelGlossary)
                .where(
                    sq.col(NovelGlossary.novel_id) == novel_id,
                    sq.col(NovelGlossary.language) == lang,
                )
                .limit(1)
            ).first()
            if row:
                extra = dict(row.extra or {})
                prev_source = extra.get("wtrlab_source")
                if not wtrlab_source["title"] and isinstance(prev_source, dict):
                    if str(prev_source.get("raw_id") or "") == raw_id:
                        wtrlab_source["title"] = prev_source.get("title")
                merged_defaults = dict(extra.get("defaults") or {})
                for zh, en in wtrlab_defaults.items():
                    merged_defaults.setdefault(zh, en)
                extra["defaults"] = merged_defaults
                extra["wtrlab_source"] = wtrlab_source
                row.extra = extra
                sess.add(row)
            else:
                sess.add(
                    NovelGlossary(
                        novel_id=novel_id,
                        language=lang,
                        terms={},
                        extra={
                            "defaults": wtrlab_defaults,
                            "wtrlab_source": wtrlab_source,
                        },
                    )
                )
            sess.commit()

        return self._format_wtrlab_link_response(novel, wtrlab_source)

    def unlink_wtrlab_glossary(
        self,
        novel_id: str,
        language: Union[LanguageCode, str, None] = None,
    ) -> Dict[str, Any]:
        """Remove the WTR-Lab glossary link while preserving manual glossary overrides."""
        novel = self.get(novel_id)
        lang = language.value if isinstance(language, LanguageCode) else (language or novel.language or "en")
        with _glossary_lock(novel_id, lang), ctx.db.session() as sess:
            row = sess.exec(
                sq.select(NovelGlossary)
                .where(
                    sq.col(NovelGlossary.novel_id) == novel_id,
                    sq.col(NovelGlossary.language) == lang,
                )
                .limit(1)
            ).first()
            if row and isinstance(row.extra, dict) and "wtrlab_source" in row.extra:
                extra = dict(row.extra)
                extra.pop("wtrlab_source", None)
                row.extra = extra
                sess.add(row)
                sess.commit()
        return self._format_wtrlab_link_response(novel, None)

    def get_glossary_term_options(
        self,
        novel_id: str,
        raw_term: str,
        language: Union[LanguageCode, str, None] = None,
    ) -> Dict[str, Any]:
        """Fetch community-voted term options (e.g. from WTR-Lab) for a glossary term."""
        raw_term = raw_term.strip()
        if not raw_term:
            return {
                "raw_term": "",
                "default_term": None,
                "current_term": None,
                "options": [],
            }

        novel = self.get(novel_id)
        lang = language.value if isinstance(language, LanguageCode) else (language or novel.language or "en")

        default_term: Optional[str] = None
        current_term: Optional[str] = None
        cached_options: List[Dict[str, Any]] = []
        linked_raw_id: Optional[str] = None

        with ctx.db.session() as sess:
            row = sess.exec(
                sq.select(NovelGlossary)
                .where(
                    sq.col(NovelGlossary.novel_id) == novel_id,
                    sq.col(NovelGlossary.language) == lang,
                )
                .limit(1)
            ).first()
            if row:
                current_term = (row.terms or {}).get(raw_term)
                extra = row.extra or {}
                wtrlab_source = extra.get("wtrlab_source")
                if isinstance(wtrlab_source, dict) and wtrlab_source.get("raw_id"):
                    linked_raw_id = str(wtrlab_source["raw_id"])
                default_term = (
                    (extra.get("defaults") or {}).get(raw_term)
                    or (
                        (wtrlab_source.get("defaults") or {}).get(raw_term)
                        if isinstance(wtrlab_source, dict)
                        else None
                    )
                    or current_term
                )
                cached_options = list((extra.get("options_cache") or {}).get(raw_term) or [])

        options: List[Dict[str, Any]] = cached_options

        raw_id: Optional[str] = None
        if novel.domain == "wtr-lab.com":
            raw_id = _extract_wtrlab_raw_id(novel.url or "")
        if not raw_id and linked_raw_id:
            raw_id = linked_raw_id

        if raw_id:
            term_hash = _compute_wtrlab_term_hash(raw_term) or raw_term
            terms_index = _get_wtrlab_terms_index(raw_id)

            candidate_sources: List[str] = []
            for sid in terms_index["term_sources"].get(term_hash, []):
                if sid not in candidate_sources:
                    candidate_sources.append(sid)
            for sid in terms_index["all_sources"]:
                if sid not in candidate_sources:
                    candidate_sources.append(sid)
            default_raw_source = f"id.raw.{raw_id}"
            if default_raw_source not in candidate_sources:
                candidate_sources.append(default_raw_source)

            parsed: List[Dict[str, Any]] = []
            seen_lower: set[str] = set()
            fetched_ok = False

            for source_id in candidate_sources:
                url = (
                    f"https://wtr-lab.com/api/v2/term-preferences"
                    f"?source_id={quote(source_id)}&hash={quote(term_hash)}&lang={quote(lang)}"
                )
                try:
                    resp = httpx.get(url, timeout=8.0)
                    if resp.status_code == 200:
                        fetched_ok = True
                        payload = resp.json()
                        raw_items = payload.get("data") or []
                        for item in raw_items:
                            to_val = (item.get("to") or "").strip()
                            if not to_val or to_val.lower() in seen_lower:
                                continue
                            seen_lower.add(to_val.lower())
                            parsed.append(
                                {
                                    "to": to_val,
                                    "userCount": int(item.get("userCount") or 0),
                                }
                            )
                        if parsed:
                            break
                except Exception as err:
                    logger.warning(
                        "Failed to fetch WTR-Lab term preferences for %r (%s): %s",
                        raw_term,
                        source_id,
                        err,
                    )

            # Append any built-in variant translations from WTR-Lab's glossary JSON
            for variant in terms_index["variants"].get(term_hash, []):
                if variant.lower() not in seen_lower:
                    seen_lower.add(variant.lower())
                    parsed.append({"to": variant, "userCount": 0})

            if fetched_ok or parsed:
                parsed.sort(key=lambda x: x["userCount"], reverse=True)
                options = parsed

                # Cache in NovelGlossary.extra["options_cache"]
                with _glossary_lock(novel_id, lang), ctx.db.session() as sess:
                    row = sess.exec(
                        sq.select(NovelGlossary)
                        .where(
                            sq.col(NovelGlossary.novel_id) == novel_id,
                            sq.col(NovelGlossary.language) == lang,
                        )
                        .limit(1)
                    ).first()
                    if row:
                        extra = dict(row.extra or {})
                        cache = dict(extra.get("options_cache") or {})
                        cache[raw_term] = parsed
                        extra["options_cache"] = cache
                        row.extra = extra
                        sess.add(row)
                        sess.commit()

        return {
            "raw_term": raw_term,
            "default_term": default_term,
            "current_term": current_term,
            "options": options,
        }

    def apply_glossary(
        self,
        novel_id: str,
        language: Union[LanguageCode, str, None],
        content: str,
        *,
        keep_tags: bool = False,
    ) -> str:
        """Resolve `data-glossary-term` spans, custom plain-text rules, and linked WTR-Lab aliases."""
        if not content:
            return content

        lang = language.value if isinstance(language, LanguageCode) else (language or "")
        terms: Dict[str, str] = {}
        wtrlab_aliases: Dict[str, str] = {}
        wtrlab_defaults: Dict[str, str] = {}
        wtrlab_mode = "highlight"

        with ctx.db.session() as sess:
            if not lang:
                novel = sess.get(Novel, novel_id)
                lang = novel.language if novel and novel.language else ""
            stmt = sq.select(NovelGlossary).where(sq.col(NovelGlossary.novel_id) == novel_id)
            if lang:
                stmt = stmt.where(sq.col(NovelGlossary.language) == lang)
            row = sess.exec(stmt.limit(1)).first()
            if not row and lang:
                # Fall back to any glossary row for this novel if language wasn't matched.
                row = sess.exec(
                    sq.select(NovelGlossary)
                    .where(sq.col(NovelGlossary.novel_id) == novel_id)
                    .limit(1)
                ).first()
            if row:
                terms = row.terms or {}
                extra = row.extra or {}
                wtrlab_source = extra.get("wtrlab_source")
                if isinstance(wtrlab_source, dict):
                    raw_aliases = wtrlab_source.get("aliases")
                    if isinstance(raw_aliases, dict):
                        wtrlab_aliases = raw_aliases
                    raw_defaults = wtrlab_source.get("defaults")
                    if isinstance(raw_defaults, dict):
                        wtrlab_defaults = raw_defaults
                    wtrlab_mode = str(wtrlab_source.get("mode") or "highlight")

        has_spans = "data-glossary-term" in content
        if not has_spans and not terms and not wtrlab_aliases:
            return content

        # Pass 1: resolve existing <span data-glossary-term="..."> tags
        if has_spans:
            def _replace_span(match: re.Match[str]) -> str:
                raw_term = html.unescape(match.group(1))
                fallback = html.unescape(match.group(2))
                chosen = terms.get(raw_term, fallback)
                if keep_tags:
                    return (
                        f'<span data-glossary-term="{html.escape(raw_term, quote=True)}">'
                        f"{html.escape(chosen)}</span>"
                    )
                return html.escape(chosen)

            content = _RE_GLOSSARY_SPAN.sub(_replace_span, content)

        # Pass 2: apply custom plain-text glossary rules + linked WTR-Lab English aliases
        plain_rules = {
            src: dst
            for src, dst in terms.items()
            if isinstance(src, str) and isinstance(dst, str) and src and dst and src != dst
        }
        active_aliases: Dict[str, str] = {}
        if wtrlab_aliases:
            for alias_en, zh_raw in wtrlab_aliases.items():
                if (
                    isinstance(alias_en, str)
                    and isinstance(zh_raw, str)
                    and alias_en
                    and zh_raw
                    and alias_en not in plain_rules
                ):
                    # When keep_tags=False (exports), only match aliases that actually change text
                    if not keep_tags:
                        if zh_raw in terms:
                            target_val = terms[zh_raw]
                        elif wtrlab_mode == "replace" and zh_raw in wtrlab_defaults:
                            target_val = wtrlab_defaults[zh_raw]
                        else:
                            continue
                        if target_val == alias_en:
                            continue
                    active_aliases[alias_en] = zh_raw

        if not plain_rules and not active_aliases:
            return content

        # Longest terms first so multi-word phrases match before single words
        all_keys = list(plain_rules.keys()) + list(active_aliases.keys())
        ordered_keys = sorted(all_keys, key=len, reverse=True)
        combined_re = _get_compiled_glossary_regex(ordered_keys)

        def _replace_plain(match: re.Match[str]) -> str:
            src = match.group(0)
            if src in plain_rules:
                dst = plain_rules[src]
                raw_term = src
            else:
                raw_term = active_aliases.get(src, "")
                if not raw_term:
                    return src
                if raw_term in terms:
                    dst = terms[raw_term]
                elif wtrlab_mode == "replace" and raw_term in wtrlab_defaults:
                    dst = wtrlab_defaults[raw_term]
                else:
                    dst = src

            if keep_tags:
                return (
                    f'<span data-glossary-term="{html.escape(raw_term, quote=True)}">'
                    f"{html.escape(dst)}</span>"
                )
            return html.escape(dst)

        # Split so we never modify inside HTML tags or existing glossary spans
        segments = _RE_HTML_TOKEN.split(content)
        out: List[str] = []
        for idx, seg in enumerate(segments):
            if not seg:
                continue
            if idx % 2 == 1:
                # Matched an HTML tag or an existing <span data-glossary-term="...">...</span>
                out.append(seg)
            else:
                unescaped = html.unescape(seg)
                if combined_re.search(unescaped):
                    # Replace on plain text while preserving HTML escaping for untouched text
                    rebuilt: List[str] = []
                    last = 0
                    for m in combined_re.finditer(unescaped):
                        if m.start() > last:
                            rebuilt.append(html.escape(unescaped[last : m.start()]))
                        rebuilt.append(_replace_plain(m))
                        last = m.end()
                    if last < len(unescaped):
                        rebuilt.append(html.escape(unescaped[last:]))
                    out.append("".join(rebuilt))
                else:
                    out.append(seg)

        return "".join(out)

    def delete(self, novel_id: str, language: Optional[LanguageCode] = None) -> bool:
        if language:
            return self.delete_translation(novel_id, language)
        novel_dir = ctx.files.resolve(f"novels/{novel_id}")
        shutil.rmtree(novel_dir, True)
        with ctx.db.session() as sess:
            novel = sess.get(Novel, novel_id)
            if not novel:
                return True
            sess.exec(
                sq.delete(NovelTag).where(
                    sq.col(NovelTag.novel_id) == novel_id,
                )
            )
            sess.delete(novel)
            sess.commit()
        ctx.recommendations.invalidate(novel_id)
        ctx.recommendations.index_remove(novel_id)
        return True

    def delete_translation(self, novel_id: str, language: LanguageCode) -> bool:
        """Remove one target language of a novel: translation rows, glossary,
        translated chapter files, and artifacts in that language."""
        lang = language.value
        with ctx.db.session() as sess:
            chapters = sess.exec(
                sq.select(ChapterTranslation).where(
                    sq.col(ChapterTranslation.novel_id) == novel_id,
                    sq.col(ChapterTranslation.language) == lang,
                )
            ).all()
            for chapter in chapters:
                ctx.files.resolve(chapter.content_file).unlink(True)

            artifacts = sess.exec(
                sq.select(Artifact).where(
                    sq.col(Artifact.novel_id) == novel_id,
                    sq.col(Artifact.language) == lang,
                )
            ).all()
            for artifact in artifacts:
                ctx.files.resolve(artifact.output_file).unlink(True)
                sess.delete(artifact)

            for model in (ChapterTranslation, VolumeTranslation, NovelTranslation):
                sess.exec(
                    sq.delete(model).where(
                        sq.col(model.novel_id) == novel_id,
                        sq.col(model.language) == lang,
                    )
                )
            sess.commit()
        return True

    def find_by_url(self, novel_url: str) -> Optional[Novel]:
        with ctx.db.session() as sess:
            return sess.exec(sq.select(Novel).where(Novel.url == novel_url)).first()
