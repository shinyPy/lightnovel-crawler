from ....context import ctx
from ....enums import JobType, LanguageCode
from ._base import AbortedException, BatchHandler


class ChapterParaphraseBatchHandler(BatchHandler):
    @staticmethod
    def can_activate(job) -> bool:
        return job.type == JobType.CHAPTER_PARAPHRASE_BATCH

    def run(self) -> None:
        chapter_ids = self.job.extra.get("chapter_ids")
        if not chapter_ids:
            return

        raw_lang = self.job.extra.get("language")
        language = LanguageCode(raw_lang) if raw_lang else None
        force = bool(self.job.extra.get("force", False))

        added_chapters = set()
        if self.job.is_running:
            added_chapters = {job.extra.get("chapter_id") for job in self.children}
        else:
            self._set_running()

        for chapter_id in chapter_ids:
            if chapter_id in added_chapters:
                continue

            if self.signal.is_set():
                raise AbortedException()

            ctx.jobs.paraphrase_chapter(
                self.user,
                chapter_id,
                language=language,
                force=force,
                parent_id=self.job.id,
                novel_title=self.job.extra.get("novel_title"),
            )
