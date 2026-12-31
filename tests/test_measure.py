import cv2
import numpy as np
import pytest

from visiongauge.baseline import segment
from visiongauge.measure import measure, measure_bolt
from visiongauge.rectify import rectify, tray_homography
from visiongauge.synth import load_sizes, tray_photo
from visiongauge.tray import load_tray

TRAY = load_tray()
S = TRAY["px_per_mm"]
K = np.array([[1600.0, 0, 1000], [0, 1600, 750], [0, 0, 1]])


def rectified(centre=None, seed=21):
    rng = np.random.default_rng(seed)
    img, truth = tray_photo(rng, TRAY, load_sizes(), cam=(K, np.zeros(5)), centre=centre, shadows=False)
    H, _, _ = tray_homography(img, TRAY)
    return rectify(img, H, TRAY), truth["parts"]


@pytest.fixture(scope="module")
def errors():
    top, parts = rectified()
    gray = cv2.cvtColor(top, cv2.COLOR_BGR2GRAY)
    out = {"d": [], "L": [], "d1": [], "d2": []}
    for p in parts:
        m = np.zeros(gray.shape, np.uint8)
        cv2.fillPoly(m, [np.round(np.array(p["polygon_mm"][0]) * S).astype(np.int32)], 255)
        r = measure(gray, m, p["kind"], S)
        for q in (("d", "L") if p["kind"] == "bolt" else ("d1", "d2")):
            out[q].append(abs(r[q] - p[q]))
    return out


def test_bolt_length_within_a_tenth(errors):
    assert max(errors["L"]) < 0.1


def test_bolt_diameter_within_three_tenths(errors):
    assert max(errors["d"]) < 0.3


def test_washer_diameters_within_a_tenth(errors):
    assert max(errors["d1"] + errors["d2"]) < 0.1


def test_otsu_finds_every_part_on_dark_card():
    top, parts = rectified(centre=50)
    assert len(segment(top, TRAY)) == len(parts)


def test_bolt_mask_with_no_shank_is_not_measured():
    # A head and a tip with nothing between them, as a broken model mask can be.
    gray = np.full((200, 600), 230, np.uint8)
    mask = np.zeros_like(gray)
    mask[70:130, 50:100] = 255
    mask[90:110, 450:500] = 255
    gray[mask > 0] = 120
    assert measure_bolt(gray, mask, 10) is None
