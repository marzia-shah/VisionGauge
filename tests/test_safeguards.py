"""Photos and parts that must be refused or flagged, never sized or left out unnoticed."""

import csv

import cv2
import numpy as np
import pytest
from PIL import Image

from visiongauge import calibrate, cli
from visiongauge.capture import as_1x, focal_px, lens_problem
from visiongauge.pipeline import Pipeline
from visiongauge.segment import clean
from visiongauge.sort import EDGE_FLAG, load_sizes, needs_reshoot
from visiongauge.synth import random_camera, tray_photo
from visiongauge.tray import load_tray, marker_box

SHAPE = (3000, 4000, 3)
TRAY = load_tray()
S = TRAY["px_per_mm"]


def cal(f35, shape=SHAPE):
    f = focal_px(f35, shape)
    return {"K": np.array([[f, 0, shape[1] / 2], [0, f, shape[0] / 2], [0, 0, 1]]), "dist": np.zeros(5),
            "size": np.array(shape[1::-1]), "rms": 0.2}


@pytest.mark.parametrize("f35, made_with, refused", [
    (23, None, False), (24, None, False), (69, None, False), (0, None, False), (13, None, True),
    (23, 23, False), (23, 24.5, False), (13, 13, False), (13, 23, True), (69, 23, True), (0, 23, False)])
def test_lens(f35, made_with, refused):
    assert bool(lens_problem(f35, SHAPE, made_with and cal(made_with))) == refused


def box(x, y, w, h):
    m = np.zeros((round(TRAY["page"][1] * S), round(TRAY["page"][0] * S)), np.uint8)
    m[round(y * S):round((y + h) * S), round(x * S):round((x + w) * S)] = 255
    return m


@pytest.mark.parametrize("where, kept", [
    ((71, 10.5, 13, 31), True),     # the bolt that went missing from a real photo
    ((100, 1, 25, 9), True),        # wholly in the margin
    ((100, 80, 25, 9), True),       # an ordinary part
    ((14, 14, 28, 28), False),      # a marker
    ((33, 172, 6, 10), False),      # a marker's white square
    ((51, 201, 115, 2.5), False),   # the printed footer
    ((181, 0, 104, 3), False)])     # the page's edge
def test_only_what_cannot_be_a_part_is_dropped(where, kept):
    found, dropped = clean([("bolt", box(*where), 0.9)], TRAY)
    assert len(found) == kept and sum(dropped.values()) == (not kept)


@pytest.fixture(scope="module")
def photo():
    rng = np.random.default_rng(3)
    cam = random_camera(rng, (2000, 1500))
    return tray_photo(rng, TRAY, load_sizes(), cam, (2000, 1500), max_tilt=8, shadows=False)[0]


def test_part_over_the_edge_is_flagged(photo):
    top_edge = marker_box(TRAY)[1]

    def seg(top):
        masks = [box(x, y, 13, 31) for x, y in ((100, top_edge - 8), (130, top_edge - 2), (160, top_edge))]
        for m in masks:
            top[m > 0] = 40
        return [("bolt", m, 0.9) for m in masks]
    _, parts, _ = Pipeline(TRAY, load_sizes(), None, seg, shadows=False)(photo)
    assert [p["flag"] == EDGE_FLAG for p in parts] == [True, True, False]
    assert needs_reshoot(EDGE_FLAG) and parts[0]["size"] is None and parts[0]["length"] is None


def test_pen_mark_at_the_edge_is_not_a_part(photo):
    """An arc drawn round a marker was counted as a washer in a real photo."""
    def seg(top):
        blank, part = box(100, 2, 14, 14), box(150, 2, 14, 14)
        cv2.drawContours(top, cv2.findContours(blank, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], -1, (60, 60, 60), 3)
        top[part > 0] = 40
        return [("washer", blank, 0.33), ("washer", part, 0.33)]
    _, parts, _ = Pipeline(TRAY, load_sizes(), None, seg, shadows=False)(photo)
    assert [(round(p["centre_mm"][0]), p["flag"]) for p in parts] == [(157, EDGE_FLAG)]


def test_as_1x_changes_only_ultrawide():
    assert [as_1x(f) for f in (13, 23, 24, 69, 0)] == [23, 23, 24, 69, 0]


@pytest.mark.parametrize("f35, calibrated, extra, measured", [
    (23, False, [], True), (13, False, [], False), (13, True, [], False), (13, False, ["--as-1x"], True),
    (13, True, ["--as-1x"], False)])
def test_command_line_refuses_the_lens(photo, tmp_path, f35, calibrated, extra, measured):
    exif = Image.Exif()
    exif.get_ifd(0x8769)[41989] = f35
    Image.fromarray(photo[..., ::-1]).save(tmp_path / "a.jpg", quality=95, exif=exif)
    calib = tmp_path / "camera.npz"
    if calibrated:
        calibrate.save(calib, cal(23, photo.shape))
    cli.main([str(tmp_path / "a.jpg"), "--seg", "otsu", "--calib", str(calib), "--out", str(tmp_path / "out"), *extra])
    rows = list(csv.DictReader(open(tmp_path / "out" / "measurements.csv")))
    assert (tmp_path / "out" / "a_annotated.jpg").exists() == measured
    if measured:
        assert rows and not any("not measured:" in r["flag"] for r in rows)
    else:
        assert len(rows) == 1 and rows[0]["flag"].startswith("not measured:") and not rows[0]["size"]
