import cv2
import numpy as np
import pytest

from visiongauge.annotate import annotate
from visiongauge.shadow import bounds

segment = pytest.importorskip("visiongauge.segment")


@pytest.mark.parametrize("box", [(0, 0, 9, 7), (101, 203, 50, 31), (390, 280, 10, 20), (57, 58, 2, 1)])
def test_bounds_agrees_with_opencv(box):
    x, y, w, h = box
    m = np.zeros((300, 400), np.uint8)
    m[y:y + h, x:x + w] = 255
    assert bounds(m) == box == cv2.boundingRect(m)


def test_bounds_of_nothing():
    assert bounds(np.zeros((30, 40), np.uint8))[2:] == (0, 0)


def test_masks_grow_to_the_trays_size_without_moving():
    big = np.zeros((2100, 2970), np.uint8)
    cv2.circle(big, (1501, 803), 150, 255, -1)
    small = cv2.resize(big, (960, 679), interpolation=cv2.INTER_AREA)
    coarse = cv2.resize(small[:676].astype(np.float32) - 127, (240, 169), interpolation=cv2.INTER_AREA)
    box = np.array([1351, 653, 1652, 954]) * 960 / 2970
    back = segment.grow(coarse, box, small.shape, big.shape)
    both, either = ((back > 0) & (big > 0)).sum(), ((back > 0) | (big > 0)).sum()
    assert back.shape == big.shape and both / either > 0.98


def test_a_smaller_drawing_keeps_its_places():
    m = np.zeros((400, 600), np.uint8)
    m[100:200, 200:400] = 255
    part = {"kind": "nut", "size": None, "length": None, "flag": "", "mask": m, "measure": None}
    out = annotate(np.full((400, 600, 3), 255, np.uint8), [part], shrink=2)
    ys, xs = np.nonzero((out[60:] < 200).any(axis=2))
    assert out.shape == (200, 300, 3) and 90 <= xs.min() <= 100 and 199 <= xs.max() <= 210 and ys.max() + 60 <= 110
