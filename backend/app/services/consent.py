"""PDPA consent helpers shared by the consent, scans and favorites routers."""
import uuid

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import ConsentRecord

PHOTO_STORAGE = "face_photo_storage"
CONSENT_VERSION = 1          # bump together with CONSENT_VERSION in frontend/js/ui/consent.js when the wording changes


async def latest_consent(db: AsyncSession, user_id: uuid.UUID, purpose: str = PHOTO_STORAGE) -> ConsentRecord | None:
    result = await db.execute(
        select(ConsentRecord)
        .where(ConsentRecord.user_id == user_id, ConsentRecord.purpose == purpose)
        .order_by(ConsentRecord.created_at.desc(), ConsentRecord.id.desc())
        .limit(1)
    )
    return result.scalar_one_or_none()


def photo_allowed(record: ConsentRecord | None) -> bool:
    """Keep a face photo only if the newest decision is an explicit yes on the current wording."""
    return bool(record and record.granted and record.version >= CONSENT_VERSION)


async def image_if_consented(db: AsyncSession, user_id: uuid.UUID, image: str | None) -> str | None:
    """The server, not just the browser, drops the photo when there is no consent."""
    if not image:
        return None
    return image if photo_allowed(await latest_consent(db, user_id)) else None
