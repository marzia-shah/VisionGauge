"""Other things on the sheet: found, named, and not mixed up with parts, print or shadows."""

import cv2
import numpy as np
import pytest

from visiongauge import counts, objects
from visiongauge.annotate import annotate, name
from visiongauge.live import Others
from visiongauge.sort import UNKNOWN, load_sizes
from visiongauge.tray import load_tray

TRAY = load_tray()
S = TRAY["px_per_mm"]


def sheet():
    """White paper, unevenly lit, with thin print and the soft shadow of a phone in a corner."""
    w, h = (round(v * S) for v in TRAY["page"])
    x, y = np.meshgrid(np.linspace(0, 1, w), np.linspace(0, 1, h))
    light = 215 - 40 * x - 20 * y
    light *= 1 - 0.5 / (1 + np.exp(-(x + y - 1.75) * 18))
    img = np.repeat(light[..., None], 3, axis=2).astype(np.uint8)
    for c in ((900, 900), (1500, 900), (900, 1400)):
        cv2.drawMarker(img, c, (120, 120, 120), cv2.MARKER_CROSS, 50, 3)
        cv2.putText(img, "11", (c[0] + 30, c[1] + 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (120, 120, 120), 3)
    return cv2.GaussianBlur(img, (0, 0), 3)


def lay(img, colour, x, y, w, h):
    cv2.rectangle(img, (x, y), (x + w, y + h), colour, -1)
    return cv2.GaussianBlur(img, (0, 0), 3)


def test_an_empty_sheet_has_no_objects():
    assert objects.find(sheet(), [], TRAY) == []


@pytest.mark.parametrize("colour", [(30, 30, 30), (60, 60, 200), (90, 160, 90), (110, 110, 110)])
def test_an_object_is_found_and_named(colour):
    found = objects.find(lay(sheet(), colour, 1200, 700, 300, 200), [], TRAY)
    assert len(found) == 1 and np.allclose(found[0]["centre_mm"], [135, 80], atol=1.5) and not found[0]["edge"]
    assert name(found[0]) == UNKNOWN == "object not identified"
    counted = counts.count(found, load_sizes())
    assert counts.total(counted) == 0 and ("", UNKNOWN, 1) in counted
    top = sheet()
    assert annotate(top, found, counted, brief=True, shrink=2).shape[1] == top.shape[1] // 2


def test_a_part_is_no_object():
    img = lay(sheet(), (30, 30, 30), 1200, 700, 300, 200)
    mask = np.zeros(img.shape[:2], np.uint8)
    mask[700:900, 1200:1500] = 255
    assert objects.find(img, [mask], TRAY) == []


def test_objects_need_two_looks_and_go_when_taken_away():
    img, others = lay(sheet(), (30, 30, 30), 1200, 700, 300, 200), Others()
    seen = [len(others.update(img, [], [], TRAY)) for _ in range(7)]
    assert seen[0] == 0 and seen[-1] == 1
    for _ in range(9):
        left = others.update(sheet(), [], [], TRAY)
    assert left == []
