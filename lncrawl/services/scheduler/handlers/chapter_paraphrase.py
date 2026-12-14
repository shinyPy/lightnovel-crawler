from ....context import ctx
from ....enums import JobType, LanguageCode
from ._base import BaseHandler, HandlerException


class ChapterParaphraseHandler(BaseHandler):
    @staticmethod
    def can_activate(job) -> bool:
        return job.type == JobType.CHAPTER_PARAPHRASE

    def run(self) -> None:
        chapter_id = self.job.extra.get("chapter_id")
        if not chapter_id:
            raise HandlerException("No chapter id")

        raw_lang = self.job.extra.get("language")
        language = LanguageCode(raw_lang) if raw_lang else None
        force = bool(self.job.extra.get("force", False))
        is_merged = bool(self.job.extra.get("is_merged", False))

        if is_merged:
            merged = ctx.merged_chapters.get(chapter_id)
            if not language and not merged.is_available:
                raise HandlerException("Merged chapter content is not available")
            if not self.job.is_running:
                self._set_running()
            try:
                ctx.paraphraser.paraphrase_merged_chapter(
                    user=self.user,
                    chapter=merged,
                    language=language,
                    force=force,
                    signal=self.signal,
                )
            except ValueError as err:
                raise HandlerException(str(err)) from err
            return

        chapter = ctx.chapters.get(chapter_id)
        if not language and not chapter.is_available:
            raise HandlerException("Chapter content is not downloaded yet")

        if not self.job.is_running:
            self._set_running()

        try:
            ctx.paraphraser.paraphrase_chapter(
                user=self.user,
                chapter=chapter,
                language=language,
                force=force,
                signal=self.signal,
            )
        except ValueError as err:
            raise HandlerException(str(err)) from err
