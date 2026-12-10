import asyncio
import unittest
import uuid
from types import SimpleNamespace

from app.services.consent import CONSENT_VERSION, image_if_consented, photo_allowed

IMG = "data:image/jpeg;base64,AAAA"


class FakeDB:
    """Stands in for AsyncSession: execute() returns the newest consent row given."""
    def __init__(self, record):
        self.record = record

    async def execute(self, _stmt):
        return SimpleNamespace(scalar_one_or_none=lambda: self.record)


def run(record, image=IMG):
    return asyncio.run(image_if_consented(FakeDB(record), uuid.uuid4(), image))


class PhotoConsent(unittest.TestCase):
    def test_never_answered_drops_photo(self):
        self.assertFalse(photo_allowed(None))
        self.assertIsNone(run(None))

    def test_declined_drops_photo(self):
        self.assertIsNone(run(SimpleNamespace(granted=False, version=CONSENT_VERSION)))

    def test_granted_keeps_photo(self):
        self.assertEqual(run(SimpleNamespace(granted=True, version=CONSENT_VERSION)), IMG)

    def test_granted_on_older_wording_drops_photo(self):
        self.assertIsNone(run(SimpleNamespace(granted=True, version=CONSENT_VERSION - 1)))

    def test_no_image_stays_none(self):
        self.assertIsNone(run(SimpleNamespace(granted=True, version=CONSENT_VERSION), image=None))


if __name__ == "__main__":
    unittest.main()
