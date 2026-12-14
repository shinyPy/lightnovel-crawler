from ....context import ctx
from ....enums import JobType, LanguageCode
from ._base import BaseHandler, HandlerException


class ChapterTranslationHandler(BaseHandler):
    @staticmethod
    def can_activate(job) -> bool:
        return job.type == JobType.CHAPTER_TRANSLATION

    def run(self) -> None:
        chapter_id = self.job.extra.get("chapter_id")
        if not chapter_id:
            raise HandlerException("No chapter id")

        raw_lang = self.job.extra.get("language")
        if not raw_lang:
            raise HandlerException("No target language")
        language = LanguageCode(raw_lang)
        force = bool(self.job.extra.get("force", False))
        is_merged = bool(self.job.extra.get("is_merged", False))

        if is_merged:
            merged = ctx.merged_chapters.get(chapter_id)
            if not merged.is_available:
                raise HandlerException("No merged chapter content")
            if not self.job.is_running:
                self._set_running()
            try:
                ctx.translator.translate_merged_chapter(
                    chapter=merged,
                    target=language,
                    user=self.user,
                    force=force,
                    signal=self.signal,
                )
            except ValueError as err:
                raise HandlerException(str(err)) from err
            return

        chapter = ctx.chapters.get(chapter_id)
        if not chapter.is_available:
            raise HandlerException("No chapter content")

        if not self.job.is_running:
            self._set_running()

        try:
            ctx.translator.translate_chapter(
                chapter=chapter,
                target=language,
                user=self.user,
                force=force,
                signal=self.signal,
            )
        except ValueError as err:
            raise HandlerException(str(err)) from err
