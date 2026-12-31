import cv2
import numpy as np
import pytest

from visiongauge.sort import classify, length_only, load_sizes, needs_reshoot
from visiongauge.thread import pitch_size

SIZES = load_sizes()
S = 10


def shank(pitch, d, near=1.0, contrast=40):
    """A dark shank lying at 20 degrees with a lit line at every thread crest, and its measurement."""
    img = np.full((500, 500), 160, np.uint8)
    a, u = np.array([120.0, 150.0]), np.array([np.cos(np.radians(20)), np.sin(np.radians(20))])
    b, n = a + 20 * S * u, np.array([-u[1], u[0]])
    y, x = np.mgrid[:500, :500].astype(float)
    t, v = (x - a[0]) * u[0] + (y - a[1]) * u[1], (x - a[0]) * n[0] + (y - a[1]) * n[1]
    on = (t > 0) & (t < 20 * S) & (np.abs(v) < d / 2 * S)
    img[on] = (40 + contrast * (np.cos(2 * np.pi * t / (pitch * near * S)) > 0.6))[on]
    noise = np.random.default_rng(1).normal(0, 3, img.shape)
    img = cv2.GaussianBlur(np.clip(img + noise, 0, 255).astype(np.uint8), (0, 0), 1.0)
    return img, {"d": d, "L": 20.0, "lines": [[0] * 4, [0] * 4, [*a, *b]]}


@pytest.mark.parametrize("size", ["M4", "M5", "M6", "M8"])
def test_pitch_names_the_size(size):
    b = SIZES["bolts"][size]
    assert pitch_size(*shank(b["pitch"], b["d"]), SIZES, S)[0] == size


def test_pitch_allows_for_the_crests_being_nearer_the_camera():
    img, m = shank(1.25, 7.9, near=200 / (200 - 0.9 * 7.9))
    assert pitch_size(img, m, SIZES, S, Z=200)[0] == "M8"


def test_smooth_shank_has_no_pitch():
    assert pitch_size(*shank(1.25, 7.9, contrast=0), SIZES, S)[0] is None


def bolt(d, pitch, **outline):
    return {"d": d, "L": 20.0, "outline": {"edges": 1, "thread": 1, "head": 1, "tip": 1, **outline}, "pitch_size": pitch}


def test_unclear_head_is_sized_when_pitch_and_diameter_agree():
    size, length, flag = classify("bolt", bolt(7.7, "M8", head=0.2), SIZES)
    assert (size, length) == ("M8", None) and length_only(flag) and not needs_reshoot(flag)


@pytest.mark.parametrize("d, pitch", [(7.7, "M6"), (7.7, None), (6.9, "M8")])
def test_unclear_head_stays_uncertain_otherwise(d, pitch):
    size, _, flag = classify("bolt", bolt(d, pitch, head=0.2), SIZES)
    assert size is None and needs_reshoot(flag)
