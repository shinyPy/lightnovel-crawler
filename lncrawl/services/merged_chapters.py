from dataclasses import dataclass, field
import hashlib
import re
from typing import Any, Dict, List, Optional, Tuple

from bs4 import BeautifulSoup
import sqlmodel as sq

from ..context import ctx
from ..core import PageSoup
from ..dao import Chapter, Job, LanguageCode, MergedChapter, MergedChapterTranslation, User
from ..exceptions import ServerErrors
from ..server.models import (
    MergeChaptersPreviewResponse,
    MergedChapterPreviewItem,
    Paginated,
    ReadMergedChapterResponse,
)

# Max plain-text length for a paragraph to be considered a chapter heading candidate.
_MAX_HEADING_CHARS = 160

# Quotes that indicate dialogue rather than a chapter heading.
_DIALOGUE_START_CHARS = ('"', "“", "”", "'", "‘", "「", "『", "«", "—", "–")

# Terminal punctuation indicating a sentence/paragraph ended cleanly.
_TERMINAL_PUNCT_RE = re.compile(r'[.!?…"”’\'。！？…』」）】\])]\s*$')

# Continuation start indicating the next paragraph continues an unfinished sentence.
_CONTINUATION_START_RE = re.compile(r'^[a-z,;:)\]}”’"\']')

# CJK character check for smart spacing when stitching two halves of a sentence.
_CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")

# English / MTL chapter heading prefix (digits OR English number words parsed afterward).
_EN_HEADING_PREFIX_RE = re.compile(
    r"^(?:(?:vol(?:ume)?\.?\s*\d+\s*[-:,]?\s*)?"
    r"(?:chapter|chap\.?|ch\.?|episode|ep\.?)\s*#?\s*)(.+)$",
    re.IGNORECASE,
)

# Standalone special headings (unnumbered).
_EN_SPECIAL_HEADING_RE = re.compile(
    r"^(prologue|epilogue|interlude|afterword|preface|extra(?:\s+\d+)?|side\s+story(?:\s+\d+)?)"
    r"(?:\s*[:\-–—.]\s*(.*))?$",
    re.IGNORECASE,
)

# CJK chapter headings: 第12章 / 第十二章 / 第12回 / 第12节
_CJK_HEADING_RE = re.compile(
    r"^第\s*([0-9零〇一二两三四五六七八九十百千万]+)\s*[章节回話话集卷]"
    r"(?:\s*[:：\-–—.\s]\s*(.*))?$"
)

# Bare numbered heading: "12. Title" or "12: Title" (only accepted with sequence corroboration or at start)
_BARE_NUMBERED_RE = re.compile(r"^(\d{1,5})\s*[\.\:：\-–—]\s+(.+)$")

_CN_DIGITS = {
    "零": 0,
    "〇": 0,
    "一": 1,
    "二": 2,
    "两": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
}
_CN_UNITS = {"十": 10, "百": 100, "千": 1000, "万": 10000}

_EN_SMALL_NUMS: Dict[str, int] = {
    "zero": 0,
    "one": 1,
    "first": 1,
    "two": 2,
    "second": 2,
    "three": 3,
    "third": 3,
    "four": 4,
    "fourth": 4,
    "five": 5,
    "fifth": 5,
    "six": 6,
    "sixth": 6,
    "seven": 7,
    "seventh": 7,
    "eight": 8,
    "eighth": 8,
    "nine": 9,
    "ninth": 9,
    "ten": 10,
    "tenth": 10,
    "eleven": 11,
    "eleventh": 11,
    "twelve": 12,
    "twelfth": 12,
    "thirteen": 13,
    "thirteenth": 13,
    "fourteen": 14,
    "fourteenth": 14,
    "fifteen": 15,
    "fifteenth": 15,
    "sixteen": 16,
    "sixteenth": 16,
    "seventeen": 17,
    "seventeenth": 17,
    "eighteen": 18,
    "eighteenth": 18,
    "nineteen": 19,
    "nineteenth": 19,
}

_EN_TENS: Dict[str, int] = {
    "twenty": 20,
    "twentieth": 20,
    "thirty": 30,
    "thirtieth": 30,
    "forty": 40,
    "fourty": 40,
    "fortieth": 40,
    "fifty": 50,
    "fiftieth": 50,
    "sixty": 60,
    "sixtieth": 60,
    "seventy": 70,
    "seventieth": 70,
    "eighty": 80,
    "eightieth": 80,
    "ninety": 90,
    "ninty": 90,
    "ninetieth": 90,
}

_EN_SCALES: Dict[str, int] = {
    "hundred": 100,
    "hundredth": 100,
    "thousand": 1000,
    "thousandth": 1000,
}

_EN_DIGITS_PREFIX_RE = re.compile(
    r"^(\d+)(?:st|nd|rd|th)?(?:\s*[:：\-–—.,]\s*(.*)|\s+(.*)|$)",
    re.IGNORECASE,
)

# Tokenizes leading word/hyphen chunks while preserving exact offsets.
_EN_WORD_TOKEN_RE = re.compile(r"[A-Za-z]+")


def _parse_en_number_prefix(text: str) -> Optional[Tuple[int, str]]:
    """Parse a leading digit or English word number (e.g. '39', 'Thirty-Nine', 'One Hundred and Five').

    Returns (number, remaining_title_text) or None if no valid number prefix is found.
    """
    m = _EN_DIGITS_PREFIX_RE.match(text)
    if m:
        num = int(m.group(1))
        rest = (m.group(2) or m.group(3) or "").strip()
        return num, rest

    # Scan consecutive word tokens separated only by spaces or hyphens.
    tokens: List[Tuple[str, int, int]] = []
    pos = 0
    length = len(text)
    while pos < length:
        if pos > 0:
            sep_m = re.match(r"[\s\-–—]+", text[pos:])
            if not sep_m:
                break
            pos += sep_m.end()
        word_m = _EN_WORD_TOKEN_RE.match(text, pos)
        if not word_m:
            break
        word = word_m.group(0).lower()
        if (
            word in _EN_SMALL_NUMS
            or word in _EN_TENS
            or word in _EN_SCALES
            or (word == "and" and len(tokens) > 0)
        ):
            tokens.append((word, word_m.start(), word_m.end()))
            pos = word_m.end()
        else:
            break

    # Drop trailing "and" if it wasn't followed by another number word.
    while tokens and tokens[-1][0] == "and":
        tokens.pop()

    if not tokens:
        return None

    # Compute numeric value from tokens.
    total = 0
    current = 0
    for word, _, _ in tokens:
        if word == "and":
            continue
        if word in _EN_SMALL_NUMS:
            current += _EN_SMALL_NUMS[word]
        elif word in _EN_TENS:
            current += _EN_TENS[word]
        elif word in _EN_SCALES:
            scale = _EN_SCALES[word]
            if current == 0:
                current = 1
            if scale >= 1000:
                total += current * scale
                current = 0
            else:
                current *= scale
    value = total + current
    if value <= 0:
        return None

    end_pos = tokens[-1][2]
    remainder = text[end_pos:]
    # Strip separator right after the number (e.g. ": Title", " - Title", " Title").
    if remainder:
        sep_after = re.match(r"^(?:\s*[:：\-–—.,]\s*|\s+)(.*)$", remainder)
        if not sep_after:
            # e.g. "Onepiece" where a number word was just a prefix of a non-number word
            return None
        rest = sep_after.group(1).strip()
    else:
        rest = ""
    return value, rest


def _parse_cn_or_int(raw: str) -> Optional[int]:
    raw = raw.strip()
    if raw.isdigit():
        return int(raw)
    total = 0
    section = 0
    number = 0
    for ch in raw:
        if ch in _CN_DIGITS:
            number = _CN_DIGITS[ch]
        elif ch in _CN_UNITS:
            unit = _CN_UNITS[ch]
            if unit == 10000:
                section = (section + number) * unit
                total += section
                section = 0
            else:
                if number == 0 and unit == 10 and section == 0 and total == 0:
                    number = 1
                section += number * unit
            number = 0
        else:
            return None
    result = total + section + number
    return result if result > 0 else None


@dataclass
class _ParagraphBlock:
    source_serial: int
    raw_title: str
    para_idx: int
    inner_html: str
    text: str
    stitched_from_next: bool = False
    end_source_serial: Optional[int] = None
    end_para_idx: Optional[int] = None


@dataclass
class _DetectedHeading:
    number: Optional[int]
    title: str
    is_bare_numbered: bool = False


@dataclass
class _SegmentedChapter:
    serial: int
    title: str
    detected_number: Optional[int]
    source_start_serial: int
    source_end_serial: int
    source_spans: List[Dict[str, Any]]
    stitched_seams: int
    word_count: int
    content_html: str
    content_hash: str
    warnings: List[str] = field(default_factory=list)
    snippet: str = ""


def _extract_paragraphs(html_body: str, source_serial: int, raw_title: str) -> List[_ParagraphBlock]:
    soup = BeautifulSoup(html_body or "", "html.parser")
    blocks: List[_ParagraphBlock] = []

    p_tags = soup.find_all(["p", "h1", "h2", "h3", "h4"])
    if p_tags:
        for idx, tag in enumerate(p_tags):
            text = re.sub(r"\s+", " ", tag.get_text(" ", strip=True)).strip()
            if not text:
                continue
            inner_html = tag.decode_contents().strip()
            if not inner_html:
                continue
            blocks.append(
                _ParagraphBlock(
                    source_serial=source_serial,
                    raw_title=raw_title,
                    para_idx=idx,
                    inner_html=inner_html,
                    text=text,
                )
            )
    else:
        plain = soup.get_text("\n")
        for idx, line in enumerate(plain.splitlines()):
            text = re.sub(r"\s+", " ", line).strip()
            if not text:
                continue
            blocks.append(
                _ParagraphBlock(
                    source_serial=source_serial,
                    raw_title=raw_title,
                    para_idx=idx,
                    inner_html=text,
                    text=text,
                )
            )
    return blocks


def _detect_heading(text: str) -> Optional[_DetectedHeading]:
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned or len(cleaned) > _MAX_HEADING_CHARS:
        return None
    if cleaned.startswith(_DIALOGUE_START_CHARS):
        return None
    # Headings rarely end with sentence-ending punctuation like a full prose sentence.
    if cleaned.endswith((".", ",", ";")) and len(cleaned) > 80:
        return None

    m = _EN_HEADING_PREFIX_RE.match(cleaned)
    if m:
        parsed = _parse_en_number_prefix(m.group(1))
        if parsed is not None:
            num, rest = parsed
            title = f"Chapter {num}: {rest}" if rest else f"Chapter {num}"
            return _DetectedHeading(number=num, title=title)

    m = _CJK_HEADING_RE.match(cleaned)
    if m:
        num = _parse_cn_or_int(m.group(1))
        if num is not None:
            rest = (m.group(2) or "").strip()
            title = f"Chapter {num}: {rest}" if rest else cleaned
            return _DetectedHeading(number=num, title=title)

    m = _EN_SPECIAL_HEADING_RE.match(cleaned)
    if m:
        label = m.group(1).strip().title()
        rest = (m.group(2) or "").strip()
        title = f"{label}: {rest}" if rest else label
        return _DetectedHeading(number=None, title=title)

    m = _BARE_NUMBERED_RE.match(cleaned)
    if m:
        num = int(m.group(1))
        rest = m.group(2).strip()
        if len(rest) <= 100 and not rest.endswith((".", "!", "?")):
            return _DetectedHeading(
                number=num,
                title=f"Chapter {num}: {rest}",
                is_bare_numbered=True,
            )

    return None


def _should_stitch_seam(prev_block: _ParagraphBlock, next_block: _ParagraphBlock) -> bool:
    if next_block.source_serial != prev_block.source_serial + 1:
        return False
    if _detect_heading(prev_block.text) or _detect_heading(next_block.text):
        return False

    prev_text = prev_block.text.rstrip()
    next_text = next_block.text.lstrip()
    if not prev_text or not next_text:
        return False

    # If the previous paragraph already ended with terminal punctuation, don't stitch.
    if _TERMINAL_PUNCT_RE.search(prev_text):
        return False

    # Next paragraph clearly continues a sentence (lowercase / punctuation)
    if _CONTINUATION_START_RE.match(next_text):
        return True

    # Both sides are CJK without terminal punctuation at the end of prev_text
    if _CJK_CHAR_RE.search(prev_text[-1]) and _CJK_CHAR_RE.search(next_text[0]):
        return True

    # Previous paragraph ends mid-word or with a comma/hyphen/open quote
    if prev_text.endswith((",", "-", "—", "–", "(", "[", "“", '"')):
        return True

    return False


def _stitch_blocks(blocks: List[_ParagraphBlock]) -> List[_ParagraphBlock]:
    if not blocks:
        return []
    stitched: List[_ParagraphBlock] = [blocks[0]]
    for nxt in blocks[1:]:
        prev = stitched[-1]
        if prev.source_serial != nxt.source_serial and _should_stitch_seam(prev, nxt):
            joiner = (
                ""
                if (
                    _CJK_CHAR_RE.search(prev.text[-1])
                    and _CJK_CHAR_RE.search(nxt.text[0])
                )
                or prev.text.endswith("-")
                else " "
            )
            prev.inner_html = f"{prev.inner_html}{joiner}{nxt.inner_html}"
            prev.text = f"{prev.text}{joiner}{nxt.text}"
            prev.stitched_from_next = True
            prev.end_source_serial = nxt.source_serial
            prev.end_para_idx = nxt.para_idx
        else:
            stitched.append(nxt)
    return stitched


def _count_words(text: str) -> int:
    cjk_count = len(_CJK_CHAR_RE.findall(text))
    latin_words = len(re.findall(r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?", text))
    return latin_words + cjk_count


def _build_source_spans(blocks: List[_ParagraphBlock]) -> Tuple[int, int, List[Dict[str, Any]]]:
    spans: List[Dict[str, Any]] = []
    for blk in blocks:
        serials = [blk.source_serial]
        if blk.end_source_serial and blk.end_source_serial != blk.source_serial:
            serials.append(blk.end_source_serial)
        for s in serials:
            p_idx = blk.para_idx if s == blk.source_serial else (blk.end_para_idx or 0)
            if spans and spans[-1]["serial"] == s:
                spans[-1]["end_para"] = max(spans[-1]["end_para"], p_idx)
            else:
                spans.append(
                    {
                        "serial": s,
                        "start_para": p_idx,
                        "end_para": p_idx,
                    }
                )
    start_serial = spans[0]["serial"] if spans else 0
    end_serial = spans[-1]["serial"] if spans else 0
    return start_serial, end_serial, spans


def segment_raw_sections(
    sections: List[Tuple[int, str, str]],
) -> List[_SegmentedChapter]:
    """Segment a list of (raw_serial, raw_title, html_body) into logical chapters."""
    all_blocks: List[_ParagraphBlock] = []
    for serial, raw_title, html_body in sections:
        all_blocks.extend(_extract_paragraphs(html_body, serial, raw_title))

    if not all_blocks:
        return []

    blocks = _stitch_blocks(all_blocks)

    # Identify valid heading positions with sequence validation.
    split_points: List[Tuple[int, _DetectedHeading]] = []
    last_numbered: Optional[int] = None
    last_split_idx: int = -10
    words_since_last_split = 0

    for idx, blk in enumerate(blocks):
        cand = _detect_heading(blk.text)
        if cand is not None:
            accept = False
            has_body_between = idx > last_split_idx + 1
            if cand.is_bare_numbered:
                # Only trust bare "12. Title" if it's at the very start or continues the sequence.
                if idx == 0:
                    accept = True
                elif (
                    last_numbered is not None
                    and cand.number is not None
                    and last_numbered < cand.number <= last_numbered + 5
                    and words_since_last_split >= 80
                ):
                    accept = True
            elif cand.number is not None:
                if last_numbered is None:
                    accept = True
                elif last_numbered < cand.number <= last_numbered + 25 and has_body_between:
                    accept = True
            else:
                # Special heading (Prologue, Epilogue, Interlude...)
                if idx == 0 or (has_body_between and words_since_last_split >= 40):
                    accept = True

            if accept:
                split_points.append((idx, cand))
                if cand.number is not None:
                    last_numbered = cand.number
                last_split_idx = idx
                words_since_last_split = 0
                continue

        words_since_last_split += _count_words(blk.text)

    # Build chapter slices from split points.
    raw_groups: List[Tuple[str, Optional[int], List[_ParagraphBlock], List[str]]] = []

    if not split_points:
        # No headings detected anywhere — return one combined block with a warning.
        first_title = sections[0][1] if sections else "Chapter 1"
        raw_groups.append((first_title, None, blocks, ["No chapter heading detected"]))
    else:
        # If there is substantial content before the first detected heading, preserve it.
        first_idx = split_points[0][0]
        if first_idx > 0:
            preamble = blocks[:first_idx]
            pre_words = sum(_count_words(b.text) for b in preamble)
            if pre_words >= 40:
                raw_groups.append(
                    (
                        sections[0][1] or "Preamble",
                        None,
                        preamble,
                        ["Content before first detected heading"],
                    )
                )

        for i, (start_idx, heading) in enumerate(split_points):
            end_idx = split_points[i + 1][0] if i + 1 < len(split_points) else len(blocks)
            # Exclude the heading paragraph itself from the body so it doesn't duplicate the <h1>
            body_blocks = blocks[start_idx + 1 : end_idx]
            if not body_blocks:
                # Keep the heading block if the chapter has no following body yet
                body_blocks = [blocks[start_idx]]
            raw_groups.append((heading.title, heading.number, body_blocks, []))

    # Finalize chapters with stats, hashes, and anomaly warnings.
    results: List[_SegmentedChapter] = []
    prev_num: Optional[int] = None

    for serial_idx, (title, det_num, grp_blocks, base_warnings) in enumerate(raw_groups, start=1):
        warnings = list(base_warnings)
        if det_num is not None and prev_num is not None and det_num > prev_num + 1:
            warnings.append(f"Skipped chapter number ({prev_num} → {det_num})")
        if det_num is not None:
            prev_num = det_num

        stitched_seams = sum(1 for b in grp_blocks if b.stitched_from_next)
        content_html = "".join(f"<p>{b.inner_html}</p>" for b in grp_blocks)
        plain_text = " ".join(b.text for b in grp_blocks)
        word_count = _count_words(plain_text)

        if word_count < 150:
            warnings.append(f"Very short ({word_count} words)")
        elif word_count > 8000:
            warnings.append(f"Very long ({word_count} words)")

        start_s, end_s, spans = _build_source_spans(grp_blocks)
        content_hash = hashlib.sha256(content_html.encode("utf-8")).hexdigest()
        snippet = plain_text[:180].strip()
        if len(plain_text) > 180:
            snippet += "…"

        results.append(
            _SegmentedChapter(
                serial=serial_idx,
                title=title,
                detected_number=det_num,
                source_start_serial=start_s,
                source_end_serial=end_s,
                source_spans=spans,
                stitched_seams=stitched_seams,
                word_count=word_count,
                content_html=content_html,
                content_hash=content_hash,
                warnings=warnings,
                snippet=snippet,
            )
        )

    return results


class MergedChapterService:
    def get(self, merged_id: str) -> MergedChapter:
        with ctx.db.session() as sess:
            chapter = sess.get(MergedChapter, merged_id)
            if not chapter:
                raise ServerErrors.no_such_chapter
            return chapter

    def _load_raw_sections(
        self,
        novel_id: str,
        start_serial: Optional[int] = None,
        end_serial: Optional[int] = None,
        *,
        paraphrased_only: bool = False,
    ) -> Tuple[List[Tuple[int, str, str]], int]:
        """Load downloaded raw (or paraphrased) chapters in serial order."""
        with ctx.db.session() as sess:
            stmt = sq.select(Chapter).where(Chapter.novel_id == novel_id)
            if start_serial is not None:
                stmt = stmt.where(Chapter.serial >= start_serial)
            if end_serial is not None:
                stmt = stmt.where(Chapter.serial <= end_serial)
            stmt = stmt.order_by(sq.col(Chapter.serial).asc())
            rows = list(sess.exec(stmt).all())

        sections: List[Tuple[int, str, str]] = []
        skipped = 0
        for ch in rows:
            path = (
                Chapter.paraphrased_path(ch.novel_id, ch.serial)
                if paraphrased_only
                else ch.content_file
            )
            if not ctx.files.exists(path):
                skipped += 1
                continue
            try:
                body = ctx.files.load_text(path)
            except Exception:
                skipped += 1
                continue
            if not body or not body.strip():
                skipped += 1
                continue
            sections.append((ch.serial, ch.title, body))
        return sections, skipped

    @staticmethod
    def _match_paraphrased_track(
        original_items: List[_SegmentedChapter],
        paraphrased_items: List[_SegmentedChapter],
        paraphrased_serials: set[int],
    ) -> Dict[int, _SegmentedChapter]:
        """Match segmented paraphrased chapters to original merged chapters.

        Only carries over a paraphrased chapter when every raw section contributing
        to the original chapter was already paraphrased, so we never silently mix
        half-paraphrased content into a merged chapter.
        """
        if not original_items or not paraphrased_items:
            return {}

        by_detected_num: Dict[int, _SegmentedChapter] = {}
        by_range: Dict[Tuple[int, int], _SegmentedChapter] = {}
        for p in paraphrased_items:
            if p.detected_number is not None and p.detected_number not in by_detected_num:
                by_detected_num[p.detected_number] = p
            rng = (p.source_start_serial, p.source_end_serial)
            if rng not in by_range:
                by_range[rng] = p

        matched: Dict[int, _SegmentedChapter] = {}
        for idx, orig in enumerate(original_items):
            needed_serials = {s["serial"] for s in orig.source_spans}
            if not needed_serials or not needed_serials.issubset(paraphrased_serials):
                continue

            cand: Optional[_SegmentedChapter] = None
            if orig.detected_number is not None and orig.detected_number in by_detected_num:
                cand = by_detected_num[orig.detected_number]
            elif (orig.source_start_serial, orig.source_end_serial) in by_range:
                cand = by_range[(orig.source_start_serial, orig.source_end_serial)]
            elif len(original_items) == len(paraphrased_items):
                cand = paraphrased_items[idx]

            if cand is not None:
                matched[orig.serial] = cand
        return matched

    def _segment_dual_track(
        self,
        novel_id: str,
        start_serial: Optional[int] = None,
        end_serial: Optional[int] = None,
    ) -> Tuple[List[_SegmentedChapter], Dict[int, _SegmentedChapter], int, int]:
        sections, skipped = self._load_raw_sections(novel_id, start_serial, end_serial)
        segmented = segment_raw_sections(sections)

        para_sections, _ = self._load_raw_sections(
            novel_id, start_serial, end_serial, paraphrased_only=True
        )
        para_map: Dict[int, _SegmentedChapter] = {}
        if para_sections:
            para_segmented = segment_raw_sections(para_sections)
            para_serials = {s[0] for s in para_sections}
            para_map = self._match_paraphrased_track(segmented, para_segmented, para_serials)

        return segmented, para_map, len(sections), skipped

    def preview(
        self,
        novel_id: str,
        start_serial: Optional[int] = None,
        end_serial: Optional[int] = None,
    ) -> MergeChaptersPreviewResponse:
        ctx.novels.get(novel_id)  # Ensure novel exists
        segmented, para_map, scanned, skipped = self._segment_dual_track(
            novel_id, start_serial, end_serial
        )

        items = [
            MergedChapterPreviewItem(
                serial=item.serial,
                title=item.title,
                detected_number=item.detected_number,
                source_start_serial=item.source_start_serial,
                source_end_serial=item.source_end_serial,
                source_spans=item.source_spans,
                stitched_seams=item.stitched_seams,
                word_count=item.word_count,
                warnings=item.warnings,
                snippet=item.snippet,
                has_paraphrased=item.serial in para_map,
            )
            for item in segmented
        ]
        return MergeChaptersPreviewResponse(
            scanned_sections=scanned,
            skipped_sections=skipped,
            detected_chapters=len(items),
            total_stitched_seams=sum(i.stitched_seams for i in items),
            total_warnings=sum(len(i.warnings) for i in items),
            items=items,
        )

    def apply(
        self,
        novel_id: str,
        start_serial: Optional[int] = None,
        end_serial: Optional[int] = None,
    ) -> List[MergedChapter]:
        ctx.novels.get(novel_id)  # Ensure novel exists
        segmented, para_map, _, _ = self._segment_dual_track(
            novel_id, start_serial, end_serial
        )

        # Clear any previously saved merged chapters for this novel first (non-destructive to raw).
        self.clear(novel_id)

        created: List[MergedChapter] = []
        with ctx.db.session() as sess:
            for item in segmented:
                content_file = MergedChapter.content_path(novel_id, item.serial)
                ctx.files.save_text(content_file, item.content_html)
                if item.serial in para_map:
                    para_file = MergedChapter.paraphrased_path(novel_id, item.serial)
                    ctx.files.save_text(para_file, para_map[item.serial].content_html)
                row = MergedChapter(
                    novel_id=novel_id,
                    serial=item.serial,
                    title=item.title,
                    source_start_serial=item.source_start_serial,
                    source_end_serial=item.source_end_serial,
                    source_spans=item.source_spans,
                    stitched_seams=item.stitched_seams,
                    word_count=item.word_count,
                    content_hash=item.content_hash,
                    warnings=item.warnings,
                )
                sess.add(row)
                created.append(row)
            sess.commit()
            for row in created:
                sess.refresh(row)

        return created

    def get_translation(
        self, chapter: MergedChapter, language: LanguageCode
    ) -> Optional[MergedChapterTranslation]:
        lang = language.value if isinstance(language, LanguageCode) else str(language)
        with ctx.db.session() as sess:
            return sess.exec(
                sq.select(MergedChapterTranslation)
                .where(
                    MergedChapterTranslation.novel_id == chapter.novel_id,
                    MergedChapterTranslation.merged_serial == chapter.serial,
                    MergedChapterTranslation.language == lang,
                )
                .limit(1)
            ).first()

    def clear(self, novel_id: str) -> int:
        with ctx.db.session() as sess:
            rows = list(
                sess.exec(
                    sq.select(MergedChapter).where(MergedChapter.novel_id == novel_id)
                ).all()
            )
            trans_rows = list(
                sess.exec(
                    sq.select(MergedChapterTranslation).where(
                        MergedChapterTranslation.novel_id == novel_id
                    )
                ).all()
            )
            count = len(rows)
            for t in trans_rows:
                try:
                    ctx.files.resolve(t.content_file).unlink(True)
                    ctx.files.resolve(
                        MergedChapter.paraphrased_path(t.novel_id, t.merged_serial, t.language)
                    ).unlink(True)
                except Exception:
                    pass
                sess.delete(t)
            for row in rows:
                try:
                    ctx.files.resolve(row.content_file).unlink(True)
                    ctx.files.resolve(
                        MergedChapter.paraphrased_path(row.novel_id, row.serial)
                    ).unlink(True)
                except Exception:
                    pass
                sess.delete(row)
            sess.commit()
        return count

    def list_page(
        self,
        novel_id: str,
        offset: int = 0,
        limit: int = 50,
        *,
        language: Optional[LanguageCode] = None,
    ) -> Paginated[MergedChapter]:
        with ctx.db.session() as sess:
            total = sess.exec(
                sq.select(sq.func.count())
                .select_from(MergedChapter)
                .where(MergedChapter.novel_id == novel_id)
            ).one()
            items = list(
                sess.exec(
                    sq.select(MergedChapter)
                    .where(MergedChapter.novel_id == novel_id)
                    .order_by(sq.col(MergedChapter.serial).asc())
                    .offset(offset)
                    .limit(limit)
                ).all()
            )
            if items:
                lang = (
                    (language.value if isinstance(language, LanguageCode) else str(language))
                    if language
                    else None
                )
                serials = [item.serial for item in items]
                t_stmt = sq.select(MergedChapterTranslation).where(
                    MergedChapterTranslation.novel_id == novel_id,
                    sq.col(MergedChapterTranslation.merged_serial).in_(serials),
                )
                if lang:
                    t_stmt = t_stmt.where(MergedChapterTranslation.language == lang)
                translations = sess.exec(t_stmt).all()
                from .paraphraser import strip_plain_html

                langs_by_serial: Dict[int, List[str]] = {}
                title_map: Dict[int, str] = {}
                for t in translations:
                    if not t.is_available:
                        continue
                    langs_by_serial.setdefault(t.merged_serial, []).append(t.language)
                    if lang and t.language == lang and t.chapter_title:
                        title_map[t.merged_serial] = strip_plain_html(t.chapter_title)

                for item in items:
                    item_langs = sorted(set(langs_by_serial.get(item.serial, [])))
                    item.__dict__["_translated_languages"] = item_langs
                    item.__dict__["_has_translated_paraphrased"] = any(
                        ctx.files.exists(
                            MergedChapter.paraphrased_path(novel_id, item.serial, l)
                        )
                        for l in item_langs
                    )
                    if lang and item.serial in title_map:
                        item.title = title_map[item.serial] or item.title
        return Paginated(total=total, offset=offset, limit=limit, items=items)

    def read(
        self,
        user: User,
        merged_id: str,
        *,
        language: Optional[LanguageCode] = None,
        version: Optional[str] = None,
        auto_fetch: bool = True,
        apply_glossary: bool = True,
    ) -> ReadMergedChapterResponse:
        with ctx.db.session() as sess:
            chapter = sess.get(MergedChapter, merged_id)
            if not chapter:
                raise ServerErrors.no_such_chapter
            prev_id = sess.exec(
                sq.select(MergedChapter.id)
                .where(
                    MergedChapter.novel_id == chapter.novel_id,
                    MergedChapter.serial == chapter.serial - 1,
                )
                .limit(1)
            ).first()
            next_id = sess.exec(
                sq.select(MergedChapter.id)
                .where(
                    MergedChapter.novel_id == chapter.novel_id,
                    MergedChapter.serial == chapter.serial + 1,
                )
                .limit(1)
            ).first()

        novel = ctx.novels.get(chapter.novel_id, language)
        job: Optional[Job] = None
        content: Optional[str] = None
        translation_engine: Optional[str] = None
        is_localized = False

        if language:
            translation = self.get_translation(chapter, language)
            if translation and translation.is_available:
                from .paraphraser import strip_plain_html

                chapter.title = strip_plain_html(translation.chapter_title or "") or chapter.title
                content = ctx.files.load_text(translation.content_file)
                translation_engine = (translation.extra or {}).get("engine")
                is_localized = bool((translation.extra or {}).get("localized", False))
            elif auto_fetch and chapter.is_available:
                fresh_user = ctx.users.get(user.id)
                translate_job = ctx.jobs.get_chapter_translation_job(
                    user.id, merged_id, language
                )
                if not translate_job:
                    translate_job = ctx.jobs.translate_merged_chapter(
                        fresh_user, merged_id, language
                    )
                job = translate_job
        elif chapter.is_available:
            content = ctx.files.load_text(chapter.content_file)

        paraphrased_path = MergedChapter.paraphrased_path(
            chapter.novel_id, chapter.serial, language
        )
        has_paraphrased = ctx.files.exists(paraphrased_path)
        is_paraphrased = False
        if version == "paraphrased" and has_paraphrased:
            content = ctx.files.load_text(paraphrased_path)
            is_paraphrased = True

        word_count = chapter.word_count
        if content:
            if apply_glossary:
                content = ctx.novels.apply_glossary(
                    chapter.novel_id,
                    language,
                    content,
                    keep_tags=True,
                )
            word_count = PageSoup.create(content).word_count()

        paraphrase_job = ctx.jobs.get_chapter_paraphrase_job(user.id, merged_id, language)

        return ReadMergedChapterResponse(
            novel=novel,
            chapter=chapter,
            job=job,
            content=content,
            next_id=next_id,
            previous_id=prev_id,
            language=language,
            translation_engine=translation_engine,
            is_localized=is_localized,
            word_count=word_count,
            has_paraphrased=has_paraphrased,
            is_paraphrased=is_paraphrased,
            paraphrase_job=paraphrase_job,
        )
