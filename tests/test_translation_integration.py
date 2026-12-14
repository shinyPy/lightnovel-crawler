import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from lncrawl.dao import Job, JobStatus, JobType, LanguageCode
from lncrawl.server.api.chapters import prepare_chapter, prepare_merged_chapter
from lncrawl.services.paraphraser import (
    ParaphraserService,
    extract_glossary_block,
    wrap_translated_glossary_spans,
)


def _mock_user(extra=None):
    return SimpleNamespace(id="u1", extra=extra or {})


def _mock_chapter(chapter_id="c1", novel_id="n1", serial=5, is_available=True):
    return SimpleNamespace(
        id=chapter_id,
        novel_id=novel_id,
        serial=serial,
        is_available=is_available,
    )


def _make_job(job_id: str, job_type: JobType, is_done: bool = False) -> Job:
    return Job(
        id=job_id,
        user_id="u1",
        type=job_type,
        status=JobStatus.SUCCESS if is_done else JobStatus.PENDING,
        is_done=is_done,
    )


class TestGlossaryExtractionAndWrapping(unittest.TestCase):
    def test_extract_glossary_block_strips_and_parses(self):
        raw = (
            "<p>Lin Feng stepped into the Azure Cloud Sect.</p>\n"
            '<glossary>{"林风": "Lin Feng", "青云宗": "Azure Cloud Sect"}</glossary>'
        )
        cleaned, terms = extract_glossary_block(raw)
        self.assertEqual(cleaned, "<p>Lin Feng stepped into the Azure Cloud Sect.</p>")
        self.assertEqual(terms, {"林风": "Lin Feng", "青云宗": "Azure Cloud Sect"})

    def test_extract_glossary_block_ignores_malformed_json(self):
        raw = "<p>Hello world.</p>\n<glossary>{not valid json</glossary>"
        cleaned, terms = extract_glossary_block(raw)
        self.assertEqual(cleaned, "<p>Hello world.</p>")
        self.assertEqual(terms, {})

    def test_wrap_translated_glossary_spans_respects_boundaries_and_existing_spans(self):
        html = (
            '<p>Lin Feng felt a Quick surge of Qi in the '
            '<span data-glossary-term="青云宗">Azure Cloud Sect</span>.</p>'
        )
        wrapped = wrap_translated_glossary_spans(
            html,
            {"林风": "Lin Feng", "气": "Qi", "青云宗": "Azure Cloud Sect"},
        )
        # Existing span must not be double-wrapped
        self.assertEqual(wrapped.count('data-glossary-term="青云宗"'), 1)
        # Lin Feng and standalone Qi must be wrapped, but "Quick" must stay intact
        self.assertIn('<span data-glossary-term="林风">Lin Feng</span>', wrapped)
        self.assertIn('<span data-glossary-term="气">Qi</span>', wrapped)
        self.assertIn("Quick", wrapped)
        self.assertNotIn('<span data-glossary-term="气">Qi</span>ck', wrapped)


class TestHybridTranslationConfig(unittest.TestCase):
    def test_auto_prefers_llm_sharing_paraphrase_api_key(self):
        svc = ParaphraserService()
        user = _mock_user(
            extra={
                "paraphrase_settings": {
                    "provider": "gemini",
                    "model": "gemini-3.8-flash",
                    "api_keys": {"gemini": "test-key-123456"},
                }
            }
        )
        with patch("lncrawl.services.paraphraser.ctx") as mock_ctx:
            mock_ctx.config.translator.enabled = True
            resolved = svc.resolve_translation_config(user)
            self.assertEqual(resolved["engine"], "llm")
            self.assertEqual(resolved["mode"], "localize")
            self.assertTrue(resolved["auto_extract_glossary"])
            self.assertEqual(resolved["llm_cfg"]["provider"], "gemini")
            self.assertEqual(resolved["llm_cfg"]["api_key"], "test-key-123456")

    def test_auto_falls_back_to_embedded_when_no_llm_key(self):
        svc = ParaphraserService()
        user = _mock_user(extra={"paraphrase_settings": {"provider": "gemini", "api_keys": {}}})
        with patch("lncrawl.services.paraphraser.ctx") as mock_ctx, patch.dict(
            "os.environ", {}, clear=True
        ):
            mock_ctx.config.translator.enabled = True
            resolved = svc.resolve_translation_config(user)
            self.assertEqual(resolved["engine"], "embedded")
            self.assertEqual(resolved["mode"], "literal")
            self.assertIsNone(resolved["llm_cfg"])

    def test_translate_html_llm_extracts_glossary_and_wraps_spans(self):
        svc = ParaphraserService()
        user = _mock_user(
            extra={
                "paraphrase_settings": {
                    "provider": "ag-local-bridge",
                    "model": "antigravity-gemini-4-hydrogen-medium",
                },
                "translation_settings": {
                    "engine": "llm",
                    "mode": "localize",
                    "auto_extract_glossary": True,
                },
            }
        )
        llm_reply = (
            "<p>Lin Feng greeted Elder Bai inside the Azure Cloud Hall.</p>\n"
            '<glossary>{"白长老": "Elder Bai"}</glossary>'
        )
        with patch.object(svc, "_call_llm", return_value=llm_reply) as mock_call:
            html_out, engine_label, new_terms = svc.translate_html_llm(
                user=user,
                html_content="<p>林风在青云殿拜见了白长老。</p>",
                target_language=LanguageCode.english,
                glossary={"林风": "Lin Feng"},
            )
            mock_call.assert_called_once()
            self.assertEqual(engine_label, "llm:ag-local-bridge/antigravity-gemini-4-hydrogen-medium")
            self.assertEqual(new_terms, {"白长老": "Elder Bai"})
            self.assertIn('<span data-glossary-term="林风">Lin Feng</span>', html_out)
            self.assertIn('<span data-glossary-term="白长老">Elder Bai</span>', html_out)
            self.assertNotIn("<glossary>", html_out)


class TestPrepareChapterTranslationChaining(unittest.TestCase):
    def test_prepare_chapter_1pass_localize_skips_redundant_paraphrase(self):
        user = _mock_user()
        chapter = _mock_chapter(chapter_id="c10", is_available=False)
        fetch_job = _make_job("fetch-10", JobType.CHAPTER)
        trans_job = _make_job("trans-10", JobType.CHAPTER_TRANSLATION)

        with patch("lncrawl.server.api.chapters.ctx") as mock_ctx:
            mock_ctx.users.get.return_value = user
            mock_ctx.chapters.get.return_value = chapter
            mock_ctx.chapters.get_chapter_translation.return_value = None
            mock_ctx.files.exists.return_value = False
            mock_ctx.jobs.get_chapter_job.return_value = None
            mock_ctx.jobs.fetch_chapter.return_value = fetch_job
            mock_ctx.jobs.get_chapter_translation_job.return_value = None
            mock_ctx.jobs.translate_chapter.return_value = trans_job
            mock_ctx.paraphraser.resolve_translation_config.return_value = {
                "engine": "llm",
                "mode": "localize",
                "auto_extract_glossary": True,
                "llm_cfg": {"provider": "gemini"},
            }

            res = prepare_chapter(
                user=user,
                chapter_id="c10",
                language=LanguageCode.english,
                paraphrase=True,
            )

            self.assertEqual(res.fetch_job.id, "fetch-10")
            self.assertEqual(res.translate_job.id, "trans-10")
            self.assertTrue(res.is_localized)
            self.assertIsNone(res.paraphrase_job)
            self.assertIn("1-pass", res.paraphrase_skipped_reason or "")
            mock_ctx.jobs.translate_chapter.assert_called_once_with(
                user,
                "c10",
                LanguageCode.english,
                force=False,
                depends_on="fetch-10",
            )
            mock_ctx.jobs.paraphrase_chapter.assert_not_called()

    def test_prepare_chapter_2stage_literal_chains_fetch_translate_paraphrase(self):
        user = _mock_user()
        chapter = _mock_chapter(chapter_id="c11", is_available=False)
        fetch_job = _make_job("fetch-11", JobType.CHAPTER)
        trans_job = _make_job("trans-11", JobType.CHAPTER_TRANSLATION)
        para_job = _make_job("para-11", JobType.CHAPTER_PARAPHRASE)

        with patch("lncrawl.server.api.chapters.ctx") as mock_ctx:
            mock_ctx.users.get.return_value = user
            mock_ctx.chapters.get.return_value = chapter
            mock_ctx.chapters.get_chapter_translation.return_value = None
            mock_ctx.files.exists.return_value = False
            mock_ctx.jobs.get_chapter_job.return_value = None
            mock_ctx.jobs.fetch_chapter.return_value = fetch_job
            mock_ctx.jobs.get_chapter_translation_job.return_value = None
            mock_ctx.jobs.translate_chapter.return_value = trans_job
            mock_ctx.jobs.get_chapter_paraphrase_job.return_value = None
            mock_ctx.jobs.paraphrase_chapter.return_value = para_job
            mock_ctx.paraphraser.resolve_translation_config.return_value = {
                "engine": "llm",
                "mode": "literal",
                "auto_extract_glossary": True,
                "llm_cfg": {"provider": "gemini"},
            }
            mock_ctx.paraphraser.resolve_provider_config.return_value = {"provider": "gemini"}

            res = prepare_chapter(
                user=user,
                chapter_id="c11",
                language=LanguageCode.indonesian,
                paraphrase=True,
            )

            self.assertEqual(res.fetch_job.id, "fetch-11")
            self.assertEqual(res.translate_job.id, "trans-11")
            self.assertEqual(res.paraphrase_job.id, "para-11")
            self.assertFalse(res.is_localized)
            mock_ctx.jobs.paraphrase_chapter.assert_called_once_with(
                user,
                "c11",
                language=LanguageCode.indonesian,
                force=False,
                depends_on="trans-11",
            )

    def test_prepare_merged_chapter_1pass_localize_skips_paraphrase(self):
        user = _mock_user()
        merged = _mock_chapter(chapter_id="m5", is_available=True)
        trans_job = _make_job("trans-m5", JobType.CHAPTER_TRANSLATION)

        with patch("lncrawl.server.api.chapters.ctx") as mock_ctx:
            mock_ctx.users.get.return_value = user
            mock_ctx.merged_chapters.get.return_value = merged
            mock_ctx.merged_chapters.get_translation.return_value = None
            mock_ctx.files.exists.return_value = False
            mock_ctx.jobs.get_chapter_translation_job.return_value = None
            mock_ctx.jobs.translate_merged_chapter.return_value = trans_job
            mock_ctx.paraphraser.resolve_translation_config.return_value = {
                "engine": "llm",
                "mode": "localize",
                "auto_extract_glossary": True,
                "llm_cfg": {"provider": "gemini"},
            }

            res = prepare_merged_chapter(
                user=user,
                merged_id="m5",
                language=LanguageCode.english,
                paraphrase=True,
            )

            self.assertEqual(res.translate_job.id, "trans-m5")
            self.assertTrue(res.is_localized)
            self.assertIsNone(res.paraphrase_job)
            mock_ctx.jobs.paraphrase_merged_chapter.assert_not_called()


if __name__ == "__main__":
    unittest.main()
