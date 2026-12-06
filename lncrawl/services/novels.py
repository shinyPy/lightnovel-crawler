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
_WTRLAB_INDEX_TTL = 1800.0  # 30 minutes
logger = logging.getLogger(__name__)
_glossary_locks: Dict[str, Lock] = {}
_glossary_locks_guard = Lock()
_wtrlab_terms_index_cache: Dict[str, Tuple[float, Dict[str, Any]]] = {}
_wtrlab_terms_index_guard = Lock()


def _compute_wtrlab_term_hash(term: str) -> str:
    return _RE_WTRLAB_HASH_STRIP.sub("", term or "")


def _get_wtrlab_terms_index(raw_id: str) -> Dict[str, Any]:
    """Fetch and cache WTR-Lab's glossary index for a novel.

    Maps each normalized term hash to its owning WTR-Lab source_id(s) (e.g.
    `id.generic.36` for shared fandom glossaries vs `id.raw.<raw_id>` for
    novel-specific terms) plus any built-in alternative translations.
    """
    now = time.monotonic()
    with _wtrlab_terms_index_guard:
        cached = _wtrlab_terms_index_cache.get(raw_id)
        if cached and now - cached[0] < _WTRLAB_INDEX_TTL:
            return cached[1]

    term_sources: Dict[str, List[str]] = {}
    all_sources: List[str] = []
    variants: Dict[str, List[str]] = {}

    url = f"https://wtr-lab.com/api/v2/reader/terms/{quote(raw_id)}.json"
    try:
        resp = httpx.get(url, timeout=10.0)
        if resp.status_code == 200:
            payload = resp.json()
            for g in payload.get("glossaries") or []:
                if not isinstance(g, dict):
                    continue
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

                for entry in g_data.get("terms") or []:
                    if not isinstance(entry, list) or len(entry) < 2:
                        continue
                    en_list = entry[0] if isinstance(entry[0], list) else [entry[0]]
                    zh = str(entry[1] or "").strip()
                    if not zh:
                        continue
                    thash = _compute_wtrlab_term_hash(zh)
                    if not thash:
                        continue
                    src_list = term_sources.setdefault(thash, [])
                    if source_id not in src_list:
                        # Prefer generic/fandom glossaries first when a term appears in both
                        if g_type == "generic":
                            src_list.insert(0, source_id)
                        else:
                            src_list.append(source_id)
                    var_list = variants.setdefault(thash, [])
                    for candidate in en_list:
                        val = str(candidate or "").strip()
                        if val and val not in var_list:
                            var_list.append(val)
    except Exception as err:
        logger.warning("Failed to fetch WTR-Lab terms index for raw_id=%s: %s", raw_id, err)

    index_data = {
        "term_sources": term_sources,
        "all_sources": all_sources,
        "variants": variants,
    }
    with _wtrlab_terms_index_guard:
        _wtrlab_terms_index_cache[raw_id] = (now, index_data)
    return index_data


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
            if not translation:
                raise ServerErrors.no_such_novel.with_extra(language)
            novel.title = translation.title
            novel.authors = translation.authors
            novel.synopsis = translation.synopsis
        return novel

    def list_translation_languages(self, novel_id: str) -> List[LanguageCode]:
        with ctx.db.session() as sess:
            translations = sess.exec(
                sq.select(NovelTranslation.language).where(
                    NovelTranslation.novel_id == novel_id,
                )
            ).all()
            return [LanguageCode(lang) for lang in translations]

    def get_novel_translation(self, novel: Novel, language: LanguageCode):
        with ctx.db.session() as sess:
            return sess.exec(
                sq.select(NovelTranslation)
                .where(
                    NovelTranslation.novel_id == novel.id,
                    NovelTranslation.language == language,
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
                default_term = (extra.get("defaults") or {}).get(raw_term) or current_term
                cached_options = list((extra.get("options_cache") or {}).get(raw_term) or [])

        options: List[Dict[str, Any]] = cached_options

        if novel.domain == "wtr-lab.com":
            m = _RE_WTRLAB_RAW_ID.search(novel.url or "")
            if m:
                raw_id = m.group(1)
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
        """Resolve `data-glossary-term` spans and plain-text custom glossary rules."""
        if not content:
            return content

        lang = language.value if isinstance(language, LanguageCode) else (language or "")
        terms: Dict[str, str] = {}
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
                terms = row.terms

        has_spans = "data-glossary-term" in content
        if not has_spans and not terms:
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

        # Pass 2: apply custom plain-text glossary rules outside HTML tags and existing spans
        plain_rules = {
            src: dst
            for src, dst in terms.items()
            if isinstance(src, str) and isinstance(dst, str) and src and dst and src != dst
        }
        if not plain_rules:
            return content

        # Longest terms first so multi-word phrases match before single words
        ordered_keys = sorted(plain_rules.keys(), key=len, reverse=True)
        pattern_parts: List[str] = []
        for key in ordered_keys:
            escaped = re.escape(key)
            prefix = r"\b" if _RE_ASCII_WORD.match(key[0]) else ""
            suffix = r"\b" if _RE_ASCII_WORD.match(key[-1]) else ""
            pattern_parts.append(f"{prefix}{escaped}{suffix}")

        combined_re = re.compile("|".join(pattern_parts))

        def _replace_plain(match: re.Match[str]) -> str:
            src = match.group(0)
            dst = plain_rules.get(src)
            if not dst:
                return src
            if keep_tags:
                return (
                    f'<span data-glossary-term="{html.escape(src, quote=True)}">'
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
