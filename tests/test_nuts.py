import cv2
import numpy as np
import pytest

from visiongauge.annotate import _place, millimetres, name
from visiongauge.height import fit_nut
from visiongauge.measure import measure_nut
from visiongauge.sort import classify, load_sizes

SIZES, S = load_sizes(), 10


def nut_mask(s, h, at, turn, C):
    """The outline of a nut s mm across flats and h mm high at a place on the tray, seen from the camera at C."""
    a = np.radians(turn + 60 * np.arange(6))
    low = np.array(at) + s / 2 / np.cos(np.pi / 6) * np.column_stack([np.cos(a), np.sin(a)])
    top = C[:2] + (low - C[:2]) * C[2] / (C[2] - h)
    m = np.zeros((2100, 2970), np.uint8)
    cv2.fillConvexPoly(m, np.round(cv2.convexHull(np.float32(np.vstack([low, top]) * S))).astype(int), 255)
    return m


@pytest.mark.parametrize("size", ["M4", "M5", "M6", "M8"])
@pytest.mark.parametrize("at, turn", [((150, 100), 0), ((60, 50), 17), ((240, 160), 43)])
def test_nuts_are_sized_from_above_and_from_the_side(size, at, turn):
    C, n = np.array([150.0, 105.0, 300.0]), SIZES["nuts"][size]
    m = fit_nut(measure_nut(nut_mask(n["s"][1], n["h"], at, turn, C), S), C, S)
    assert abs(m["s"] - n["s"][1]) < 0.45 and m["fit"] < 0.3
    assert classify("nut", m, SIZES) == (size, None, "")


def test_a_nut_standing_on_its_side_gets_no_size():
    m = np.zeros((400, 400), np.uint8)
    m[100:230, 100:168] = 255
    size, _, flag = classify("nut", fit_nut(measure_nut(m, S), None, S), SIZES)
    assert size is None and "lay the nut flat" in flag


def test_labels_say_what_a_part_is():
    part = {"kind": "nut", "size": "M8", "flag": "", "measure": {"s": 12.9}}
    assert name(part) == "M8 nut"
    assert name({**part, "size": None, "flag": "11.3 mm across flats fits no size", "measure": {"s": 11.3}}) == "nut: no such size"
    assert millimetres({**part, "size": None, "flag": "11.3 mm across flats fits no size", "measure": {"s": 11.3}}) == ["across flats 11.3 mm"]
    assert name({**part, "size": None, "flag": "separate and re-shoot: not measured", "measure": None}) == "nut? not sure"


def test_labels_of_close_parts_keep_clear_of_each_other():
    boxes = [(100, 200, 60, 60), (180, 200, 60, 60), (260, 200, 60, 60)]
    taken = list(boxes)
    for b in boxes:
        x, y = _place((150, 60), b, taken, (500, 700))
        assert all(x + 150 <= a or a + w <= x or y + 60 <= c or c + h <= y for a, c, w, h in taken)
        taken.append((x, y, 150, 60))
