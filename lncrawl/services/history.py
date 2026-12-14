from typing import Dict, List, Optional

from sqlalchemy.exc import IntegrityError
import sqlmodel as sq

from ..context import ctx
from ..core.taskman import TaskManager
from ..dao import Chapter, MergedChapter, Novel, ReadHistory, ReadingProgress
from ..server.models import (
    ContinueReadingEntry,
    ContinueReadingResponse,
    Paginated,
    ReadHistoryNovel,
    ReadingProgressItem,
    ReadingProgressUpdate,
)
from ..utils.time_utils import current_timestamp


class ReadHistoryService:
    def __init__(self) -> None:
        self.taskman = TaskManager(5)

    def list(
        self,
        user_id: str,
        *,
        novel_id: Optional[str] = None,
        volume_id: Optional[str] = None,
        chapter_id: Optional[str] = None,
    ) -> Dict[str, bool]:
        with ctx.db.session() as sess:
            stmt = sq.select(ReadHistory)
            stmt = stmt.where(ReadHistory.user_id == user_id)

            if novel_id:
                ids = [x.strip() for x in novel_id.split(",")]
                stmt = stmt.where(
                    sq.col(ReadHistory.novel_id).in_(ids),
                )
            if volume_id:
                ids = [x.strip() for x in volume_id.split(",")]
                stmt = stmt.where(
                    sq.col(ReadHistory.volume_id).in_(ids),
                )
            if chapter_id:
                ids = [x.strip() for x in chapter_id.split(",")]
                stmt = stmt.where(
                    sq.col(ReadHistory.chapter_id).in_(ids),
                )

            items = sess.exec(stmt).all()
            return {item.chapter_id: True for item in items}

    def list_recent_novels(
        self, user_id: str, offset: int, limit: int
    ) -> Paginated[ReadHistoryNovel]:
        """List the novels a user has read, most-recently-read first.

        Each entry carries the last-read chapter (a resume target for the
        reader) and how many chapters of the novel have been read.
        """
        with ctx.db.session() as sess:
            total = (
                sess.exec(
                    sq.select(
                        sq.func.count(
                            sq.distinct(sq.col(ReadHistory.novel_id)),
                        ),
                    ).where(
                        ReadHistory.user_id == user_id,
                    )
                ).one()
                or 0
            )

            rows = sess.exec(
                sq.select(
                    ReadHistory.novel_id,
                    sq.func.max(ReadHistory.created_at),
                    sq.func.count(),
                )
                .where(ReadHistory.user_id == user_id)
                .group_by(sq.col(ReadHistory.novel_id))
                .order_by(sq.func.max(ReadHistory.created_at).desc())
                .offset(offset)
                .limit(limit)
            ).all()

            novel_ids = [r[0] for r in rows]
            if not novel_ids:
                return Paginated(total=total, offset=offset, limit=limit, items=[])

            novels = {
                n.id: n
                for n in sess.exec(
                    sq.select(Novel).where(
                        sq.col(Novel.id).in_(novel_ids),
                    )
                ).all()
            }

            # Resolve the most-recently-read chapter per novel (resume target).
            # Bounded to the page's novels; read_history is tier-capped per user.
            last_chapter: Dict[str, str] = {}
            chapter_rows = sess.exec(
                sq.select(ReadHistory.novel_id, ReadHistory.chapter_id)
                .where(ReadHistory.user_id == user_id)
                .where(sq.col(ReadHistory.novel_id).in_(novel_ids))
                .order_by(sq.desc(ReadHistory.created_at))
            ).all()
            for novel_id, chapter_id in chapter_rows:
                last_chapter.setdefault(novel_id, chapter_id)

            items = [
                ReadHistoryNovel(
                    novel=novels[novel_id],
                    last_read_at=int(last_read),
                    last_chapter_id=last_chapter.get(novel_id),
                    read_count=int(read_count),
                )
                for novel_id, last_read, read_count in rows
                if novel_id in novels
            ]

        return Paginated(total=total, offset=offset, limit=limit, items=items)

    def continue_reading(self, user_id: str, novel_id: str) -> ContinueReadingResponse:
        """Resolve where the user should (re)start reading a novel.

        Returns the first unread chapter (by serial). If nothing has been read,
        or every chapter has been read, this falls back to the first chapter.
        """
        with ctx.db.session() as sess:
            read_subq = (
                sq.select(ReadHistory.chapter_id)
                .where(ReadHistory.user_id == user_id)
                .where(ReadHistory.novel_id == novel_id)
                .scalar_subquery()
            )
            has_history = bool(
                sess.exec(
                    sq.select(ReadHistory.id)
                    .where(ReadHistory.user_id == user_id)
                    .where(ReadHistory.novel_id == novel_id)
                    .limit(1)
                ).first()
            )

            chapter_id = sess.exec(
                sq.select(Chapter.id)
                .where(Chapter.novel_id == novel_id)
                .where(sq.col(Chapter.id).not_in(read_subq))
                .order_by(sq.col(Chapter.serial).asc())
                .limit(1)
            ).first()

            if not chapter_id:
                # no unread chapter left; fall back to the first chapter
                chapter_id = sess.exec(
                    sq.select(Chapter.id)
                    .where(Chapter.novel_id == novel_id)
                    .order_by(sq.col(Chapter.serial).asc())
                    .limit(1)
                ).first()

            return ContinueReadingResponse(
                chapter_id=chapter_id,
                has_history=has_history,
            )

    def check(self, user_id: str, chapter_id: str) -> bool:
        with ctx.db.session() as sess:
            item = sess.exec(
                sq.select(ReadHistory.id)
                .where(ReadHistory.user_id == user_id)
                .where(ReadHistory.chapter_id == chapter_id)
            ).first()
            return bool(item)

    def add(self, user_id: str, chapter_id: str) -> None:
        with ctx.db.session() as sess:
            chapter = ctx.chapters.get(chapter_id)
            try:
                history = ReadHistory(
                    user_id=user_id,
                    chapter_id=chapter_id,
                    novel_id=chapter.novel_id,
                    volume_id=chapter.volume_id,
                )
                sess.add(history)
                sess.commit()
                self.taskman.submit_task(self.prune, user_id)
            except IntegrityError:
                sess.rollback()
                return

    def prune(self, user_id: str) -> None:
        user = ctx.users.get(user_id)
        limit = ctx.tier.max_read_history(user)
        if limit is None:
            return
        with ctx.db.session() as sess:
            tbd = (
                sq.select(ReadHistory.id)
                .where(ReadHistory.user_id == user_id)
                .order_by(sq.desc(ReadHistory.created_at))
                .offset(limit)
                .scalar_subquery()
            )
            stmt = sq.delete(ReadHistory).where(
                sq.col(ReadHistory.id).in_(tbd),
            )
            sess.exec(stmt)
            sess.commit()

    @staticmethod
    def _to_progress_item(row: ReadingProgress) -> ReadingProgressItem:
        return ReadingProgressItem(
            novel_id=row.novel_id,
            chapter_id=row.chapter_id,
            is_merged=row.is_merged,
            chapter_serial=row.chapter_serial,
            chapter_title=row.chapter_title,
            version=row.version,
            language=row.language,
            block_index=row.block_index,
            block_offset_ratio=row.block_offset_ratio,
            scroll_percent=row.scroll_percent,
            updated_at=row.updated_at,
        )

    def list_reading_progress(
        self, user_id: str, limit: int = 50
    ) -> List[ContinueReadingEntry]:
        with ctx.db.session() as sess:
            rows = sess.exec(
                sq.select(ReadingProgress)
                .where(ReadingProgress.user_id == user_id)
                .order_by(sq.desc(ReadingProgress.updated_at))
                .limit(limit)
            ).all()

            if not rows:
                return []

            novel_ids = [r.novel_id for r in rows]
            novels = {
                n.id: n
                for n in sess.exec(
                    sq.select(Novel).where(sq.col(Novel.id).in_(novel_ids))
                ).all()
            }

            items: List[ContinueReadingEntry] = []
            for row in rows:
                novel = novels.get(row.novel_id)
                if not novel:
                    continue
                items.append(
                    ContinueReadingEntry(
                        novel=novel,
                        novel_id=row.novel_id,
                        chapter_id=row.chapter_id,
                        is_merged=row.is_merged,
                        chapter_serial=row.chapter_serial,
                        chapter_title=row.chapter_title,
                        version=row.version,
                        language=row.language,
                        block_index=row.block_index,
                        block_offset_ratio=row.block_offset_ratio,
                        scroll_percent=row.scroll_percent,
                        updated_at=row.updated_at,
                    )
                )
            return items

    def get_reading_progress(
        self, user_id: str, novel_id: str
    ) -> Optional[ReadingProgressItem]:
        with ctx.db.session() as sess:
            row = sess.exec(
                sq.select(ReadingProgress)
                .where(ReadingProgress.user_id == user_id)
                .where(ReadingProgress.novel_id == novel_id)
            ).first()
            return self._to_progress_item(row) if row else None

    def upsert_reading_progress(
        self, user_id: str, novel_id: str, payload: ReadingProgressUpdate
    ) -> ReadingProgressItem:
        now = current_timestamp()
        incoming_ts = payload.updated_at if payload.updated_at and payload.updated_at > 0 else now
        version = payload.version if payload.version in ("paraphrased", "original") else "paraphrased"
        language = (payload.language or "").strip() or None
        block_index = max(0, int(payload.block_index))
        block_offset_ratio = min(1.0, max(0.0, float(payload.block_offset_ratio)))
        scroll_percent = min(1.0, max(0.0, float(payload.scroll_percent)))

        with ctx.db.session() as sess:
            chapter_serial = payload.chapter_serial
            chapter_title = payload.chapter_title
            if chapter_serial is None or not chapter_title:
                if payload.is_merged:
                    merged = sess.get(MergedChapter, payload.chapter_id)
                    if merged:
                        chapter_serial = chapter_serial if chapter_serial is not None else merged.serial
                        chapter_title = chapter_title or merged.title
                else:
                    chapter = sess.get(Chapter, payload.chapter_id)
                    if chapter:
                        chapter_serial = chapter_serial if chapter_serial is not None else chapter.serial
                        chapter_title = chapter_title or chapter.title

            existing = sess.exec(
                sq.select(ReadingProgress)
                .where(ReadingProgress.user_id == user_id)
                .where(ReadingProgress.novel_id == novel_id)
            ).first()

            if existing:
                if existing.updated_at > incoming_ts:
                    return self._to_progress_item(existing)
                existing.chapter_id = payload.chapter_id
                existing.is_merged = payload.is_merged
                existing.chapter_serial = chapter_serial
                existing.chapter_title = chapter_title
                existing.version = version
                existing.language = language
                existing.block_index = block_index
                existing.block_offset_ratio = block_offset_ratio
                existing.scroll_percent = scroll_percent
                existing.updated_at = incoming_ts
                sess.add(existing)
                sess.commit()
                sess.refresh(existing)
                return self._to_progress_item(existing)

            row = ReadingProgress(
                user_id=user_id,
                novel_id=novel_id,
                chapter_id=payload.chapter_id,
                is_merged=payload.is_merged,
                chapter_serial=chapter_serial,
                chapter_title=chapter_title,
                version=version,
                language=language,
                block_index=block_index,
                block_offset_ratio=block_offset_ratio,
                scroll_percent=scroll_percent,
                updated_at=incoming_ts,
            )
            try:
                sess.add(row)
                sess.commit()
                sess.refresh(row)
                return self._to_progress_item(row)
            except IntegrityError:
                sess.rollback()
                existing = sess.exec(
                    sq.select(ReadingProgress)
                    .where(ReadingProgress.user_id == user_id)
                    .where(ReadingProgress.novel_id == novel_id)
                ).first()
                if not existing:
                    raise
                if existing.updated_at <= incoming_ts:
                    existing.chapter_id = payload.chapter_id
                    existing.is_merged = payload.is_merged
                    existing.chapter_serial = chapter_serial
                    existing.chapter_title = chapter_title
                    existing.version = version
                    existing.block_index = block_index
                    existing.block_offset_ratio = block_offset_ratio
                    existing.scroll_percent = scroll_percent
                    existing.updated_at = incoming_ts
                    sess.add(existing)
                    sess.commit()
                    sess.refresh(existing)
                return self._to_progress_item(existing)
