import pytest
from pydantic import ValidationError

from app.schemas import ScanCreate

BASE = {"face_shape": "oval", "face_shape_name": "หน้ารูปไข่ (Oval)", "confidence": 71.5}
GOOD = {"source": "camera", "frames": 20, "length_to_width": 1.18, "forehead_to_cheek": 0.88,
        "jaw_to_cheek": 0.82, "yaw": -2.4, "pitch": 3.1, "roll": 0.6}


def test_scan_without_measurements_still_valid():
    assert ScanCreate(**BASE).measurements is None


def test_measurements_round_trip():
    scan = ScanCreate(**BASE, measurements=GOOD)
    assert scan.model_dump()["measurements"] == GOOD


@pytest.mark.parametrize("bad", [
    {**GOOD, "frames": 0},
    {**GOOD, "length_to_width": 9},
    {**GOOD, "source": "video"},
    {**GOOD, "yaw": 400},
    {**GOOD, "note": "anything"},      # unknown keys are rejected, nothing arbitrary lands in the JSON column
])
def test_bad_measurements_rejected(bad):
    with pytest.raises(ValidationError):
        ScanCreate(**BASE, measurements=bad)
