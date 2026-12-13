from types import SimpleNamespace
from typing import Optional
import unittest
from unittest.mock import patch

from lncrawl.dao import Job, JobStatus, JobType
from lncrawl.server.api.chapters import prepare_chapter, prepare_merged_chapter


def _make_job(
    job_id: str,
    job_type: JobType,
    *,
    is_done: bool = False,
    depends_on: Optional[str] = None,
) -> Job:
    return Job(
        id=job_id,
        user_id="u1",
        type=job_type,
        status=JobStatus.SUCCESS if is_done else JobStatus.PENDING,
        is_done=is_done,
        depends_on=depends_on,
    )


def _mock_user():
    return SimpleNamespace(id="u1")


def _mock_chapter(
    *,
    chapter_id: str = "ch2",
    novel_id: str = "n1",
    serial: int = 2,
    is_available: bool = False,
):
    return SimpleNamespace(
        id=chapter_id,
        novel_id=novel_id,
        serial=serial,
        is_available=is_available,
    )


class TestPrepareChapterEndpoints(unittest.TestCase):
    def test_prepare_chapter_chains_fetch_and_paraphrase(self):
        user = _mock_user()
        chapter = _mock_chapter(is_available=False)
        fetch_job = _make_job("fetch-1", JobType.CHAPTER)
        para_job = _make_job("para-1", JobType.CHAPTER_PARAPHRASE, depends_on="fetch-1")

        with patch("lncrawl.server.api.chapters.ctx") as mock_ctx:
            mock_ctx.users.get.return_value = user
            mock_ctx.chapters.get.return_value = chapter
            mock_ctx.files.exists.return_value = False
            mock_ctx.jobs.get_chapter_job.return_value = None
            mock_ctx.jobs.fetch_chapter.return_value = fetch_job
            mock_ctx.jobs.get_chapter_paraphrase_job.return_value = None
            mock_ctx.jobs.paraphrase_chapter.return_value = para_job
            mock_ctx.paraphraser.resolve_provider_config.return_value = {"provider": "gemini"}

            res = prepare_chapter(user=user, chapter_id="ch2", language=None, paraphrase=True)

            self.assertEqual(res.chapter_id, "ch2")
            self.assertFalse(res.is_available)
            self.assertFalse(res.has_paraphrased)
            self.assertIsNotNone(res.fetch_job)
            self.assertEqual(res.fetch_job.id, "fetch-1")
            self.assertIsNotNone(res.paraphrase_job)
            self.assertEqual(res.paraphrase_job.id, "para-1")
            self.assertIsNone(res.paraphrase_skipped_reason)
            mock_ctx.jobs.fetch_chapter.assert_called_once_with(user, "ch2")
            mock_ctx.jobs.paraphrase_chapter.assert_called_once_with(
                user,
                "ch2",
                language=None,
                force=False,
                depends_on="fetch-1",
            )

    def test_prepare_chapter_already_available_only_paraphrases(self):
        user = _mock_user()
        chapter = _mock_chapter(is_available=True)
        para_job = _make_job("para-2", JobType.CHAPTER_PARAPHRASE)

        with patch("lncrawl.server.api.chapters.ctx") as mock_ctx:
            mock_ctx.users.get.return_value = user
            mock_ctx.chapters.get.return_value = chapter
            mock_ctx.files.exists.return_value = False
            mock_ctx.jobs.get_chapter_paraphrase_job.return_value = None
            mock_ctx.jobs.paraphrase_chapter.return_value = para_job
            mock_ctx.paraphraser.resolve_provider_config.return_value = {"provider": "gemini"}

            res = prepare_chapter(user=user, chapter_id="ch2", language=None, paraphrase=True)

            self.assertTrue(res.is_available)
            self.assertIsNone(res.fetch_job)
            self.assertIsNotNone(res.paraphrase_job)
            self.assertEqual(res.paraphrase_job.id, "para-2")
            mock_ctx.jobs.fetch_chapter.assert_not_called()
            mock_ctx.jobs.paraphrase_chapter.assert_called_once_with(
                user,
                "ch2",
                language=None,
                force=False,
                depends_on=None,
            )

    def test_prepare_chapter_already_paraphrased_is_noop(self):
        user = _mock_user()
        chapter = _mock_chapter(is_available=True)

        with patch("lncrawl.server.api.chapters.ctx") as mock_ctx:
            mock_ctx.users.get.return_value = user
            mock_ctx.chapters.get.return_value = chapter
            mock_ctx.files.exists.return_value = True

            res = prepare_chapter(user=user, chapter_id="ch2", language=None, paraphrase=True)

            self.assertTrue(res.is_available)
            self.assertTrue(res.has_paraphrased)
            self.assertIsNone(res.fetch_job)
            self.assertIsNone(res.paraphrase_job)
            mock_ctx.jobs.fetch_chapter.assert_not_called()
            mock_ctx.jobs.paraphrase_chapter.assert_not_called()

    def test_prepare_chapter_reuses_active_jobs_and_ignores_stale_fetch(self):
        user = _mock_user()
        chapter = _mock_chapter(is_available=False)
        active_fetch = _make_job("fetch-active", JobType.CHAPTER, is_done=False)
        active_para = _make_job("para-active", JobType.CHAPTER_PARAPHRASE, is_done=False)

        with patch("lncrawl.server.api.chapters.ctx") as mock_ctx:
            mock_ctx.users.get.return_value = user
            mock_ctx.chapters.get.return_value = chapter
            mock_ctx.files.exists.return_value = False
            mock_ctx.jobs.get_chapter_job.return_value = active_fetch
            mock_ctx.jobs.get_chapter_paraphrase_job.return_value = active_para
            mock_ctx.paraphraser.resolve_provider_config.return_value = {"provider": "gemini"}

            res = prepare_chapter(user=user, chapter_id="ch2", language=None, paraphrase=True)

            self.assertEqual(res.fetch_job.id, "fetch-active")
            self.assertEqual(res.paraphrase_job.id, "para-active")
            mock_ctx.jobs.fetch_chapter.assert_not_called()
            mock_ctx.jobs.paraphrase_chapter.assert_not_called()

        # If a previous fetch job is already done (e.g. failed) while still unavailable, create a new one
        stale_fetch = _make_job("fetch-old", JobType.CHAPTER, is_done=True)
        new_fetch = _make_job("fetch-new", JobType.CHAPTER, is_done=False)
        with patch("lncrawl.server.api.chapters.ctx") as mock_ctx:
            mock_ctx.users.get.return_value = user
            mock_ctx.chapters.get.return_value = chapter
            mock_ctx.files.exists.return_value = False
            mock_ctx.jobs.get_chapter_job.return_value = stale_fetch
            mock_ctx.jobs.fetch_chapter.return_value = new_fetch
            mock_ctx.jobs.get_chapter_paraphrase_job.return_value = active_para
            mock_ctx.paraphraser.resolve_provider_config.return_value = {"provider": "gemini"}

            res = prepare_chapter(user=user, chapter_id="ch2", language=None, paraphrase=True)
            self.assertEqual(res.fetch_job.id, "fetch-new")
            mock_ctx.jobs.fetch_chapter.assert_called_once_with(user, "ch2")

    def test_prepare_chapter_skips_paraphrase_gracefully_without_api_key(self):
        user = _mock_user()
        chapter = _mock_chapter(is_available=False)
        fetch_job = _make_job("fetch-1", JobType.CHAPTER)

        with patch("lncrawl.server.api.chapters.ctx") as mock_ctx:
            mock_ctx.users.get.return_value = user
            mock_ctx.chapters.get.return_value = chapter
            mock_ctx.files.exists.return_value = False
            mock_ctx.jobs.get_chapter_job.return_value = None
            mock_ctx.jobs.fetch_chapter.return_value = fetch_job
            mock_ctx.paraphraser.resolve_provider_config.side_effect = ValueError(
                "No API key configured for Google Gemini."
            )

            res = prepare_chapter(user=user, chapter_id="ch2", language=None, paraphrase=True)

            self.assertEqual(res.fetch_job.id, "fetch-1")
            self.assertIsNone(res.paraphrase_job)
            self.assertEqual(
                res.paraphrase_skipped_reason,
                "No API key configured for Google Gemini.",
            )
            mock_ctx.jobs.paraphrase_chapter.assert_not_called()

    def test_prepare_merged_chapter_queues_paraphrase(self):
        user = _mock_user()
        merged = _mock_chapter(chapter_id="m2", is_available=True)
        para_job = _make_job("para-m2", JobType.CHAPTER_PARAPHRASE)

        with patch("lncrawl.server.api.chapters.ctx") as mock_ctx:
            mock_ctx.users.get.return_value = user
            mock_ctx.merged_chapters.get.return_value = merged
            mock_ctx.files.exists.return_value = False
            mock_ctx.jobs.get_chapter_paraphrase_job.return_value = None
            mock_ctx.jobs.paraphrase_merged_chapter.return_value = para_job
            mock_ctx.paraphraser.resolve_provider_config.return_value = {"provider": "gemini"}

            res = prepare_merged_chapter(user=user, merged_id="m2", paraphrase=True)

            self.assertEqual(res.chapter_id, "m2")
            self.assertTrue(res.is_available)
            self.assertFalse(res.has_paraphrased)
            self.assertIsNone(res.fetch_job)
            self.assertEqual(res.paraphrase_job.id, "para-m2")
            mock_ctx.jobs.paraphrase_merged_chapter.assert_called_once_with(
                user,
                "m2",
                force=False,
            )


if __name__ == "__main__":
    unittest.main()
