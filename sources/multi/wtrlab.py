# -*- coding: utf-8 -*-
import base64
import html
import json
import logging
import math
import re
from typing import Iterable, List, Optional, Union

from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from scraper import Action, Blocked, Diagnosis

from lncrawl.core import Chapter, Crawler, Novel, PageSoup, SearchResult

logger = logging.getLogger(__name__)


class WtrLab(Crawler):
    base_url = ["https://wtr-lab.com"]
    has_mtl = True
    can_search = True
    can_login = True
    request_rate_limit = 1

    _DEBRAND_TOKEN_RE = re.compile(
        r'%\{(?:"([^"]*)":([^"}]+)|([^|{}%\x00-\x1f\x7f\u2028\u2029]+)\|([A-Za-z0-9+/=-]+))\}'
    )

    @staticmethod
    def _decode_b64(encoded: str) -> Optional[str]:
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

    @classmethod
    def _resolve_debrand_tokens(cls, text: str) -> str:
        if not text or "%{" not in text:
            return text

        def _replace(match: re.Match[str]) -> str:
            if match.group(1) is not None:
                safe, b64 = match.group(1), match.group(2)
            else:
                safe, b64 = match.group(3), match.group(4)
            decoded = cls._decode_b64(b64)
            return decoded if decoded is not None else safe

        return cls._DEBRAND_TOKEN_RE.sub(_replace, text)

    def initialize(self) -> None:
        self.cleaner.whitelist_attributes.add("data-glossary-term")

    def login(self, username_or_email: str, password_or_token: str) -> None:
        raw_cookie = (password_or_token or username_or_email or "").strip()
        if not raw_cookie:
            return
        if raw_cookie.lower().startswith("cookie:"):
            raw_cookie = raw_cookie.split(":", 1)[1].strip()

        applied = 0
        for part in raw_cookie.split(";"):
            item = part.strip()
            if not item or "=" not in item:
                continue
            name, value = item.split("=", 1)
            name = name.strip()
            value = value.strip()
            if name:
                self.scraper.set_cookie(name, value, domain="wtr-lab.com")
                applied += 1

        if applied:
            logger.info("Loaded %d session cookie(s) for wtr-lab.com", applied)

    def check_response(self, response, body: str):
        if '"requireTurnstile"' not in body:
            return None
        try:
            data = json.loads(body)
        except ValueError:
            return None
        if data.get("success") or not data.get("requireTurnstile"):
            return None
        detail = "this address is past the chapters it is allowed"
        if data.get("count") and data.get("threshold"):
            detail = f"{detail} ({data['count']} of {data['threshold']})"
        return Diagnosis(Action.ROTATE, None, detail)

    def _parse_next_data(self, soup: PageSoup):
        metadata_json = soup.select_one("script#__NEXT_DATA__")
        if not metadata_json:
            raise Exception("No __NEXT_DATA__ script found")
        return json.loads(metadata_json.get_text(strip=True))

    def search(self, query: str) -> Iterable[SearchResult]:
        novels = self.scraper.post_json(
            f"{self.scraper.origin}api/search",
            json={"text": query},
        )
        logger.info("Search results: %s", novels)

        for novel in novels.get("data", []):
            data = novel["data"]
            meta = {
                "Chapters": novel["chapter_count"],
                "Author": self._resolve_debrand_tokens(data["author"]),
                "Status": "Ongoing" if novel["status"] else "Completed",
            }
            url = f"{self.scraper.origin}en/serie-{novel['raw_id']}/{novel['slug']}"
            yield SearchResult(
                url=url,
                title=self._resolve_debrand_tokens(data["title"]),
                info=" | ".join(f"{k}: {v}" for k, v in meta.items()),
            )

    def read_novel(self, novel: Novel) -> None:
        soup = self.scraper.get_soup(novel.url)
        metadata = self._parse_next_data(soup)

        query = metadata["query"]
        page_props = metadata["props"]["pageProps"]
        series_data = page_props["serie"]["serie_data"]
        clean_url = novel.url.split("?")[0].strip("/")

        data = series_data["data"]
        raw = data.get("raw") or {}
        raw_title = raw.get("title") or self._decode_b64(data.get("raw_title_b64") or "") or ""
        novel.cover_url = data.get("image") or ""
        novel.title = self._resolve_debrand_tokens(data.get("title") or raw_title)
        novel.author = self._resolve_debrand_tokens(data.get("author") or raw.get("author") or "")
        novel.synopsis = self._resolve_debrand_tokens(
            data.get("description") or raw.get("description") or ""
        )
        if "tags" in page_props:
            novel.tags = [
                self._resolve_debrand_tokens(tag["title"])
                for tag in page_props["tags"]
                if tag.get("title")
            ]

        # self.language = query["locale"] # reports wrong language for raws

        raw_id = query["raw_id"]
        locale = query.get("locale") or "en"
        translate = "ai" if series_data.get("ai_enabled") else "web"
        chapter_count = series_data["chapter_count"]
        batch_size = 250
        batch_count = math.ceil(chapter_count / batch_size)
        batches = [
            (
                1 + batch * batch_size,
                min(chapter_count, (batch + 1) * batch_size),
            )
            for batch in range(batch_count)
        ]

        toc_url = f"{self.scraper.origin}api/chapters/{raw_id}"
        headers = {"Content-Type": "application/json"}
        futures = [
            self.taskman.submit_task(
                self.scraper.get_json,
                f"{toc_url}?start={start}&end={end}",
                headers=headers,
            )
            for start, end in batches
        ]
        for page in self.taskman.resolve_futures(
            futures,
            desc="Chapters",
            unit="batch",
            fail_fast=True,
        ):
            for item in page["chapters"]:
                en_title = self._resolve_debrand_tokens(item.get("title") or "") or None
                novel.add_chapter(
                    id=item["order"],
                    title=en_title or self._resolve_debrand_tokens(item["name"]),
                    en_title=en_title,
                    order=item["order"],
                    language=locale,
                    translate=translate,
                    chapter_id=item["id"],
                    serie_id=item["serie_id"],
                    url=f"{clean_url}/chapter-{item['order']}",
                )

    def _fetch_reader_data(self, chapter: Chapter, translate: str) -> dict:
        url = f"{self.scraper.origin}api/reader/get"
        payload = json.dumps(
            {
                "translate": translate,
                "language": chapter.language,
                "raw_id": chapter.serie_id,
                "chapter_no": chapter.order,
                "retry": False,
                "force_retry": False,
                "chapter_id": chapter.chapter_id,
            }
        )
        headers = {"Content-Type": "application/json"}
        return self.scraper.get_json(url, data=payload, headers=headers)

    @staticmethod
    def _apply_glossary(
        text: str,
        terms: List[List[str]],
        collected: Optional[dict[str, str]] = None,
    ) -> str:
        if not terms or "※" not in text:
            return text

        def _replace(match: re.Match[str]) -> str:
            idx = int(match.group(1))
            if 0 <= idx < len(terms) and terms[idx]:
                default_term = terms[idx][0]
                raw_term = terms[idx][1] if len(terms[idx]) > 1 else ""
                if raw_term:
                    if collected is not None:
                        collected.setdefault(raw_term, default_term)
                    return (
                        f'<span data-glossary-term="{html.escape(raw_term, quote=True)}">'
                        f"{html.escape(default_term)}</span>"
                    )
                return html.escape(default_term)
            return match.group(0)

        return re.sub(r"※(\d+)[⛬〓]", _replace, text)

    def download_chapter(self, chapter: Chapter) -> None:
        url = f"{self.scraper.origin}api/reader/get"
        translate = getattr(chapter, "translate", "ai")
        json_data = self._fetch_reader_data(chapter, translate)
        if (
            not json_data.get("success")
            and translate == "ai"
            and not json_data.get("requireTurnstile")
        ):
            json_data = self._fetch_reader_data(chapter, "web")
        if not json_data.get("success"):
            # Reached only once the scraper has run out of addresses to try, since
            # `check_response` turns the refusal into a rotation first. Raised as a
            # block so it reads as the site refusing us rather than as a crash.
            raise Blocked(None, json_data.get("message") or "Failed to fetch chapter", url)

        terms: List[List[str]] = []
        content_url: Optional[str] = json_data.get("content_url")
        if content_url:
            content_data = self.scraper.get_json(
                self.absolute_url(content_url, page_url=url),
                headers={"Content-Type": "application/json"},
            )
            inner = content_data["data"]["data"]
            body = inner["body"]
            terms = (
                (inner.get("glossary_data") or {}).get("terms")
                or ((content_data.get("data") or {}).get("glossary_data") or {}).get("terms")
                or []
            )
        else:
            inner = json_data["data"]["data"]
            body = inner["body"]
            terms = (
                (inner.get("glossary_data") or {}).get("terms")
                or ((json_data.get("data") or {}).get("glossary_data") or {}).get("terms")
                or (json_data.get("glossary_data") or {}).get("terms")
                or []
            )

        collected_glossary: dict[str, str] = {}
        decrypted = self.decrypt_body(body)
        if isinstance(decrypted, str):
            chapter.body = f"<p>{self._apply_glossary(decrypted, terms, collected_glossary)}</p>"
        else:
            chapter.body = "".join(
                f"<p>{self._apply_glossary(line, terms, collected_glossary)}</p>"
                for line in decrypted
            )
        if collected_glossary:
            chapter.glossary = collected_glossary

    def decrypt_body(self, encrypted: Union[str, List[str]]):
        # search for "Invalid encrypted data format" or "AES-GCM"
        KEY = b"IJAFUUxjM25hyzL2AZrn0wl7cESED6Ru"
        is_array = False

        if isinstance(encrypted, list):
            return encrypted
        elif not isinstance(encrypted, str):
            raise ValueError("Unknown chapter content type")

        if encrypted.startswith("arr:"):
            is_array = True
            encrypted = encrypted[4:]
        elif encrypted.startswith("str:"):
            encrypted = encrypted[4:]
        else:
            raise ValueError("Unknown chapter content format")

        parts = encrypted.split(":")
        if len(parts) != 3:
            raise ValueError("Invalid encrypted data format")

        s, n, a = parts
        iv = base64.b64decode(s)
        n_bytes = base64.b64decode(n)
        a_bytes = base64.b64decode(a)

        # JS builds: d = [...a_bytes, ...n_bytes]  (ciphertext then auth tag)
        ciphertext_and_tag = a_bytes + n_bytes

        plaintext = AESGCM(KEY).decrypt(iv, ciphertext_and_tag, None)
        decoded = plaintext.decode("utf-8")

        return json.loads(decoded) if is_array else decoded
