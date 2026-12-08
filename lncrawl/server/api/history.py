from typing import Dict, List, Optional

from fastapi import APIRouter, Body, Path, Query, Security

from ...context import ctx
from ...dao import User
from ..models import (
    ContinueReadingEntry,
    ContinueReadingResponse,
    Paginated,
    ReadHistoryNovel,
    ReadingProgressItem,
    ReadingProgressUpdate,
)
from ..security import ensure_user

# The root router
router = APIRouter()


@router.get("", summary="List recently read novels for the current user")
def list_read_history(
    user: User = Security(ensure_user),
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=20, le=100),
) -> Paginated[ReadHistoryNovel]:
    return ctx.history.list_recent_novels(user.id, offset, limit)


@router.get("/continue", summary="Resolve the chapter to continue reading from")
def continue_reading(
    user: User = Security(ensure_user),
    novel_id: str = Query(description="Novel id"),
) -> ContinueReadingResponse:
    return ctx.history.continue_reading(user.id, novel_id)


@router.post("/add/{chapter_id}", summary="Mark a chapter as read")
def mark_as_read(
    user: User = Security(ensure_user),
    chapter_id: str = Path(),
) -> bool:
    ctx.history.add(user.id, chapter_id)
    return True


@router.get("/by-novel", summary="Return history by novel id")
def get_read_history_by_novels(
    user: User = Security(ensure_user),
    novel_id: str = Query(description="Novel id (can be comma separated)"),
) -> Dict[str, bool]:
    return ctx.history.list(user.id, novel_id=novel_id)


@router.get("/by-volume", summary="Return history by volume id")
def get_read_history_by_volumes(
    user: User = Security(ensure_user),
    volume_id: str = Query(description="Volume id (can be comma separated)"),
) -> Dict[str, bool]:
    return ctx.history.list(user.id, volume_id=volume_id)


@router.get("/by-chapter", summary="Return history by chapter id")
def get_read_history_by_chapters(
    user: User = Security(ensure_user),
    chapter_id: str = Query(description="Chapter id (can be comma separated)"),
) -> Dict[str, bool]:
    return ctx.history.list(user.id, chapter_id=chapter_id)


@router.get("/progress", summary="List synced reading progress for the current user")
def list_reading_progress(
    user: User = Security(ensure_user),
    limit: int = Query(default=50, ge=1, le=200),
) -> List[ContinueReadingEntry]:
    return ctx.history.list_reading_progress(user.id, limit=limit)


@router.get("/progress/{novel_id}", summary="Get synced reading progress for a novel")
def get_reading_progress(
    user: User = Security(ensure_user),
    novel_id: str = Path(description="Novel id"),
) -> Optional[ReadingProgressItem]:
    return ctx.history.get_reading_progress(user.id, novel_id)


@router.put("/progress/{novel_id}", summary="Save synced reading progress for a novel")
def save_reading_progress(
    user: User = Security(ensure_user),
    novel_id: str = Path(description="Novel id"),
    body: ReadingProgressUpdate = Body(),
) -> ReadingProgressItem:
    return ctx.history.upsert_reading_progress(user.id, novel_id, body)
