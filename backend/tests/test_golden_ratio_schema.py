import pytest
from pydantic import ValidationError

from app.schemas import GoldenRatioCreate

# Produced by frontend/js/goldenRatioCalc.js (GoldenRatioStabilizer) on the portraits in
# frontend/tests/fixtures/portrait-landmarks.json. The old three-part check rejected both.
FRONTEND_RESULTS = [
    {
        "forehead_pct": 25.8077,
        "midface_pct": 35.7255,
        "lower_pct": 38.4668,
        "length_width_ratio": 1.3036,
        "ratio_score": 81.1362,
        "symmetry_score": 97.3883,
        "fifths_score": 86.7629,
        "mouth_nose_score": 96.8378,
        "overall_score": 83.4292
    },
    {
        "forehead_pct": 36.4418,
        "midface_pct": 33.1452,
        "lower_pct": 30.413,
        "length_width_ratio": 1.4952,
        "ratio_score": 92.6317,
        "symmetry_score": 97.9034,
        "fifths_score": 91.1975,
        "mouth_nose_score": 75.405,
        "overall_score": 90.2286
    }
]


@pytest.mark.parametrize("payload", FRONTEND_RESULTS)
def test_frontend_overall_score_accepted(payload):
    assert GoldenRatioCreate(**payload).overall_score == payload["overall_score"]


def test_mouth_nose_may_be_missing():
    p = dict(FRONTEND_RESULTS[0], mouth_nose_score=None)
    third = 100 - sum(abs(p[k] - 100 / 3) for k in ("forehead_pct", "midface_pct", "lower_pct")) / 3 * 6
    p["overall_score"] = (third * .3 + p["ratio_score"] * .25 + p["fifths_score"] * .15 + p["symmetry_score"] * .2) / .9
    GoldenRatioCreate(**p)


def test_tampered_overall_rejected():
    with pytest.raises(ValidationError, match="overall_score"):
        GoldenRatioCreate(**dict(FRONTEND_RESULTS[0], overall_score=FRONTEND_RESULTS[0]["overall_score"] + 5))


def test_old_clients_without_fifths_still_checked_with_three_parts():
    p = {"forehead_pct": 33.3, "midface_pct": 33.4, "lower_pct": 33.3, "length_width_ratio": 1.4,
         "ratio_score": 100 - abs(1.4 - 1.6180339887) * 60, "symmetry_score": 90}
    third = 100 - sum(abs(v - 100 / 3) for v in (33.3, 33.4, 33.3)) / 3 * 6
    p["overall_score"] = third * .4 + p["ratio_score"] * .35 + 90 * .25
    GoldenRatioCreate(**p)
