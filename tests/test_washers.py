"""Washers: which circle is the hole, which series they belong to, and their thickness."""

import cv2
import numpy as np
import pytest

from visiongauge.height import correct_washer
from visiongauge.measure import measure_washer
from visiongauge.sort import classify, load_sizes, nearest_washer

SIZES, S = load_sizes(), 10


def washer(d1, d2, seed=0):
    """A pitted washer whose outer bevel shows as a clearer circle than its hole, with a shadow in the hole."""
    k, n, rng = 4, 360, np.random.default_rng(seed)
    img, c = np.full((n * k, n * k), 205, np.uint8), (n * k // 2,) * 2

    def ring(d, value):
        cv2.circle(img, c, round(d / 2 * S * k), value, -1)
    ring(d2, 90)
    ring(d2 - 1.6, 165)  # inside the bevel
    for x, y in rng.integers(0, n * k, (300, 2)):
        if d1 / 2 + 0.8 < np.hypot(x - c[0], y - c[1]) / S / k < d2 / 2 - 1.5:
            cv2.circle(img, (int(x), int(y)), int(rng.integers(4, 10)), 80, -1)
    hole = np.zeros_like(img)
    cv2.circle(hole, c, round(d1 / 2 * S * k), 255, -1)
    img[hole > 0] = 205
    lit = np.zeros_like(img)
    cv2.circle(lit, (c[0] + 14 * k, c[1]), round(d1 / 2 * S * k), 255, -1)
    img[(hole > 0) & (lit == 0)] = 70
    small = cv2.GaussianBlur(cv2.resize(img, (n, n), interpolation=cv2.INTER_AREA), (0, 0), 1)
    mask = np.zeros((n, n), np.uint8)
    cv2.circle(mask, (n // 2, n // 2), round(d2 / 2 * S), 255, -1)
    return small, mask


@pytest.mark.parametrize("d1, d2, size", [(6.8, 21.5, "M6"), (8.5, 23.8, "M8"), (6.5, 11.8, "M6"), (5.4, 14.8, "M5")])
def test_the_hole_is_not_taken_for_the_bevel(d1, d2, size):
    m = measure_washer(*washer(d1, d2), S)
    assert (m["d1"], m["d2"]) == (pytest.approx(d1, abs=0.25), pytest.approx(d2, abs=0.15))
    assert classify("washer", m, SIZES) == (size, None, "")


@pytest.mark.parametrize("d1, d2, size", [
    (4.4, 8.8, "M4"), (5.4, 9.9, "M5"), (8.5, 15.8, "M8"), (6.7, 21.0, "M6"), (9.1, 27.0, "M8"), (6.4, 17.8, "M6"),
    (5.8, 17.4, "M5"), (7.4, 14.0, None), (6.5, 25.0, None), (12.0, 24.0, None)])
def test_series(d1, d2, size):
    got, _, flag = classify("washer", {"d1": d1, "d2": d2, "outline": {"outer": 1, "hole": 1}}, SIZES)
    assert got == size and bool(flag) == (size is None)


def test_thickness_makes_a_washer_look_bigger():
    m = correct_washer({"d1": 6.8, "d2": 21.6}, np.array([0, 0, 200.0]), SIZES)
    assert (m["d1"], m["d2"]) == (pytest.approx(6.8 * 0.99), pytest.approx(21.6 * 0.99))
    assert correct_washer({"d1": None, "d2": 21.6}, np.array([0, 0, 200.0]), SIZES)["d1"] is None


@pytest.mark.parametrize("hole, outside, size", [
    (7.42, 22.52, "M8"), (7.53, 22.62, "M8"), (7.87, 23.93, "M8"), (7.84, 24.19, "M8"),   # one washer, live and on photos
    (6.02, 21.55, "M6"), (6.11, 21.96, "M6"), (7.15, 21.98, "M6"), (7.56, 21.90, "M6")])  # the other one
def test_our_two_wide_washers_are_told_apart(hole, outside, size):
    assert nearest_washer({"d1": hole, "d2": outside}, load_sizes()) == size
