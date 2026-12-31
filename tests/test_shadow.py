import cv2
import numpy as np

from visiongauge.measure import measure
from visiongauge.shadow import level, limit, separate

S = 10


def scene(part=30, shadow=100, thread=True, side=0.0):
    """A dark threaded bolt, 8 x 20 mm, on white paper with its shadow lying down and to the right."""
    x = np.arange(0, 200)
    zig = 6 * np.abs((x / 12.5) % 1 - 0.5) if thread else np.zeros(200)
    bolt = np.zeros((500, 600), np.uint8)
    cv2.rectangle(bolt, (150, 135), (230, 265), 255, -1)
    for i in x:
        bolt[int(160 + zig[i]):int(240 - zig[i]) + 1, 230 + i] = 255
    cast = cv2.warpAffine(bolt, np.float32([[1, 0, 40], [0, 1, 70]]), bolt.shape[::-1])
    cast = cv2.dilate(cast, np.ones((9, 9), np.uint8)) | bolt
    img = np.full(bolt.shape, 230, np.uint8)
    img[cast > 0] = shadow
    if side:  # a contact shadow as dark as the bolt, hiding one side of the thread
        img[236:236 + int(side * S), 230:430] = part + 5
    img[bolt > 0] = part
    return cv2.GaussianBlur(img, (0, 0), 1), bolt, cast


def test_shadow_is_cut_off_and_dropped():
    gray, bolt, cast = scene()
    only = cast & ~cv2.dilate(bolt, np.ones((15, 15), np.uint8))
    parts = separate([("bolt", cast, 0.9), ("washer", only, 0.4)], level(gray, S), S)
    assert [(k, c, suspect) for k, _, c, _, suspect in parts] == [("bolt", 0.9, False), ("washer", 0.4, True)]
    assert (parts[0][1] != bolt).sum() < 0.12 * (bolt > 0).sum()


def test_shadow_does_not_change_the_size():
    gray, bolt, cast = scene()
    lev = level(gray, S)
    (_, mask, _, t, _), = separate([("bolt", cast, 0.9)], lev, S)
    m = measure(gray, mask, "bolt", S, (lev, t))
    assert abs(m["d"] - 8) < 0.2 and abs(m["L"] - 20) < 0.2
    assert m["outline"]["thread"] > 0.7 and m["outline"]["head"] > 0.6


def test_smooth_side_is_noticed():
    gray, bolt, _ = scene(side=1.0)
    lev = level(gray, S)
    (_, mask, _, t, _), = separate([("bolt", bolt, 0.9)], lev, S)
    assert measure(gray, mask, "bolt", S, (lev, t))["outline"]["thread"] < 0.4


def test_bolt_without_thread_is_not_blamed_on_shadow():
    gray, bolt, _ = scene(thread=False)
    lev = level(gray, S)
    assert measure(gray, bolt, "bolt", S, (lev, limit(lev, bolt, S)))["outline"]["thread"] == 1.0


def test_light_parts_are_left_alone():
    gray, bolt, cast = scene(part=140, shadow=170)
    found = [("bolt", bolt, 0.9), ("washer", cast, 0.8)]
    parts = separate(found, level(gray, S), S)
    assert [(k, t, s) for k, _, _, t, s in parts] == [("bolt", None, False), ("washer", None, False)]
    assert all((a[1] == b[1]).all() for a, b in zip(parts, found))


def test_bright_washer_on_dark_card_is_not_a_dark_part():
    img, mask = np.full((500, 600), 50, np.uint8), np.zeros((500, 600), np.uint8)
    cv2.circle(mask, (300, 250), 80, 255, -1)
    cv2.circle(img, (300, 250), 80, 190, -1)
    cv2.circle(img, (300, 250), 42, 50, -1)
    assert limit(level(img, S), mask, S) is None
