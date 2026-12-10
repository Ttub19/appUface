"""
GET  /consent — the current user's photo-storage consent (null = never answered)
POST /consent — record a new decision (append-only log kept as PDPA evidence)
"""
from fastapi import APIRouter, Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.deps import get_current_user
from app.models import ConsentRecord, User
from app.schemas import ConsentIn, ConsentOut
from app.services.consent import CONSENT_VERSION, PHOTO_STORAGE, latest_consent

router = APIRouter(prefix="/consent", tags=["consent"])


def _out(record: ConsentRecord | None) -> ConsentOut:
    if record is None:
        return ConsentOut(photos=None, version=None, at=None, current_version=CONSENT_VERSION)
    return ConsentOut(photos=record.granted, version=record.version, at=record.created_at, current_version=CONSENT_VERSION)


@router.get("", response_model=ConsentOut)
async def get_consent(current_user: User = Depends(get_current_user), db: AsyncSession = Depends(get_db)) -> ConsentOut:
    return _out(await latest_consent(db, current_user.id))


@router.post("", response_model=ConsentOut)
async def record_consent(
    payload: ConsentIn,
    request: Request,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> ConsentOut:
    record = ConsentRecord(user_id=current_user.id, purpose=PHOTO_STORAGE, granted=payload.photos,
                           version=payload.version, source=(request.headers.get("user-agent") or "")[:255] or None)
    db.add(record)
    await db.commit()
    await db.refresh(record)
    return _out(record)
