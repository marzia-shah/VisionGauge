import csv

import numpy as np
import pytest

from visiongauge import cli
from visiongauge.annotate import annotate, rows
from visiongauge.counts import count, table
from visiongauge.pipeline import Pipeline
from visiongauge.segment import clean
from visiongauge.sort import EDGE_FLAG, load_sizes
from visiongauge.synth import random_camera, tray_photo
from visiongauge.tray import load_tray

SIZES, TRAY = load_sizes(), load_tray()


def part(kind, size, flag="", conf=0.9):
    mask = np.zeros((300, 400), np.uint8)
    mask[100:150, 100:200] = 255
    return {"kind": kind, "size": size, "length": None, "flag": flag, "confidence": conf, "mask": mask,
            "measure": None, "cell": 1, "centre_mm": np.array([15.0, 12.5])}


PARTS = [part("bolt", "M4"), part("bolt", "M4"), part("bolt", "M8", "length 19.0 mm is not a standard length"),
         part("bolt", None, "diameter 6.90 mm fits no size"), part("washer", "M6"), part("washer", None, EDGE_FLAG),
         part("nut", "M8")]


def test_every_part_is_counted_once():
    n = {(k, s): c for k, s, c in count(PARTS, SIZES)}
    assert n == {("bolt", "M4"): 2, ("bolt", "M5"): 0, ("bolt", "M6"): 0, ("bolt", "M8"): 1, ("washer", "M6"): 1,
                 ("nut", "M8"): 1, ("", "suspicious"): 1, ("", "uncertain"): 1}
    assert sum(n.values()) == len(PARTS)
    assert table(count(PARTS, SIZES)).splitlines()[-1].split() == ["total", "7"]


def test_empty_tray():
    assert sum(c for *_, c in count([], SIZES)) == 0 and table(count([], SIZES)).split()[-2:] == ["total", "0"]


def test_confidence_stays_with_its_part():
    s = TRAY["px_per_mm"]

    def box(x, y, w, h):
        m = np.zeros((round(TRAY["page"][1] * s), round(TRAY["page"][0] * s)), np.uint8)
        m[y * s:(y + h) * s, x * s:(x + w) * s] = 255
        return m

    # The second is too small and the third lies inside the first.
    found = [("bolt", box(100, 80, 25, 9), 0.9), ("bolt", box(60, 60, 3, 3), 0.8),
             ("bolt", box(101, 81, 10, 7), 0.7), ("washer", box(150, 80, 12, 12), 0.6)]
    kept, _ = clean(found, TRAY)
    assert [(k, c) for k, _, c in kept] == [("bolt", 0.9), ("washer", 0.6)]
    rng = np.random.default_rng(3)
    img = tray_photo(rng, TRAY, SIZES, random_camera(rng, (2000, 1500)), (2000, 1500), max_tilt=8)[0]
    parts = Pipeline(TRAY, SIZES, None, lambda top: kept)(img)[1]
    assert {(p["kind"], p["confidence"]) for p in parts} <= {("bolt", 0.9), ("washer", 0.6)} and parts


def test_confidence_in_the_csv_is_empty_without_a_network():
    assert [r["detection_confidence"] for r in rows("a", [part("bolt", "M4", conf=0.8765), part("bolt", "M4", conf=None)])] == [0.876, ""]


def test_count_strip_leaves_the_tray_as_it_is():
    top = np.full((300, 400, 3), 200, np.uint8)
    plain, with_counts = annotate(top, PARTS), annotate(top, PARTS, count(PARTS, SIZES))
    assert plain.shape == top.shape and with_counts.shape[0] > 300 and (with_counts[:300] == plain).all()


@pytest.mark.parametrize("name", ["M4", "M8"])
def test_counts_file_matches_measurements(tmp_path, name):
    import cv2
    b = SIZES["bolts"][name]
    rng = np.random.default_rng(1)
    parts = [{"kind": "bolt", "size": name, "d": 0.95 * b["d"] + 0.1, "L": 20.0, "pitch": b["pitch"], "s": b["s"], "k": b["k"],
              "odd": False} for _ in range(3)]
    img = tray_photo(rng, TRAY, SIZES, (np.array([[2600.0, 0, 2000], [0, 2600, 1500], [0, 0, 1]]), np.zeros(5)), (4000, 3000),
                     max_tilt=5, centre=60, shadows=False, parts=parts)[0]
    cv2.imwrite(str(tmp_path / "a.png"), img)
    cli.main([str(tmp_path / "a.png"), "--seg", "otsu", "--no-height", "--no-corrections", "--calib", "none", "--out", str(tmp_path / "o")])
    n = list(csv.DictReader(open(tmp_path / "o" / "counts.csv")))
    m = list(csv.DictReader(open(tmp_path / "o" / "measurements.csv")))
    assert sum(int(r["count"]) for r in n) == len(m) == 3
    assert next(int(r["count"]) for r in n if (r["kind"], r["size"]) == ("bolt", name)) == 3
