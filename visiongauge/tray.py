"""The printed A4 tray: marker layout, evaluation cells and a raster renderer.

The same renderer draws the printable PDF and the synthetic photos, so the
two can't drift apart.
"""

import cv2
import numpy as np
import yaml

from . import CONFIG

QUIET = 6  # white margin around each marker in mm, one module plus a bit
ON_TRAY = 0.9   # a detection with less of it than this inside the marker frame may not be a part
AT_EDGE = 0.97  # a part with less of it than this inside the marker frame is flagged


def load_tray(path=CONFIG / "tray.yaml", design=False):
    """Load the tray layout as printed, or as designed if design is True.

    marker_size comes back as (width, height), since a printer can shrink the
    page by different amounts across and along the paper.
    """
    with open(path) as f:
        tray = yaml.safe_load(f)
    size = tray["marker_size"]
    tray["marker_size"] = [size, size]
    spans = tray.pop("printed", None)
    if design or spans is None:
        return tray
    return as_printed(tray, spans)


def as_printed(tray, spans):
    """Scale the layout about the page centre so the outer marker edges span
    spans = (x, y) mm, which is what a printer that shrinks the page does."""
    x0, y0, x1, y1 = marker_box(tray)
    k = np.array(spans, float) / (x1 - x0, y1 - y0)
    c = np.array(tray["page"], float) / 2

    def move(p):
        return (c + k * (np.array(p, float) - c)).tolist()

    cells = tray["cells"]
    return {**tray,
            "markers": {i: move(p) for i, p in tray["markers"].items()},
            "marker_size": (k * tray["marker_size"]).tolist(),
            "cells": {**cells, "origin": move(cells["origin"]), "size": (k * cells["size"]).tolist()}}


def dictionary(tray):
    return cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, tray["dictionary"]))


def marker_corners_mm(tray, marker_id):
    x, y = tray["markers"][marker_id]
    w, h = tray["marker_size"]
    # Same order as cv2.aruco: clockwise from the marker's own top-left.
    return np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], float)


def marker_bits(tray, marker_id):
    """Marker modules including the black border, True for white."""
    d = dictionary(tray)
    n = d.markerSize + 2
    return cv2.aruco.generateImageMarker(d, marker_id, n) > 127


def marker_box(tray):
    """Bounding box (x0, y0, x1, y1) in mm of all four markers."""
    w, h = tray["marker_size"]
    xy = np.array(list(tray["markers"].values()), float)
    return xy[:, 0].min(), xy[:, 1].min(), xy[:, 0].max() + w, xy[:, 1].max() + h


def cells(tray):
    """Evaluation cells as {number: (x0, y0, x1, y1)} in mm, numbered row by row."""
    (ox, oy), (w, h), (nc, nr) = tray["cells"]["origin"], tray["cells"]["size"], tray["cells"]["grid"]
    return {r * nc + c + 1: (ox + c * w, oy + r * h, ox + (c + 1) * w, oy + (r + 1) * h)
            for r in range(nr) for c in range(nc)}


def cell_of(tray, xy):
    for n, (x0, y0, x1, y1) in cells(tray).items():
        if x0 <= xy[0] < x1 and y0 <= xy[1] < y1:
            return n
    return None


def tray_area(tray):
    """Where parts can lie, in rectified pixels: inside the marker frame, off the markers."""
    s = tray["px_per_mm"]
    W, H = tray["page"]
    area = np.zeros((round(H * s), round(W * s)), np.uint8)
    x0, y0, x1, y1 = (round(v * s) for v in marker_box(tray))
    area[y0:y1, x0:x1] = 255
    w, h = tray["marker_size"]
    for x, y in tray["markers"].values():
        area[round((y - QUIET) * s):round((y + h + QUIET) * s),
             round((x - QUIET) * s):round((x + w + QUIET) * s)] = 0
    return area


def marker_area(tray, margin=2):
    """The markers with margin mm around them, in rectified pixels."""
    s = tray["px_per_mm"]
    W, H = tray["page"]
    area = np.zeros((round(H * s), round(W * s)), np.uint8)
    w, h = tray["marker_size"]
    for x, y in tray["markers"].values():
        area[max(round((y - margin) * s), 0):round((y + h + margin) * s),
             max(round((x - margin) * s), 0):round((x + w + margin) * s)] = 255
    return area


def _px(v, s):
    return int(round(v * s))


def _fill(img, x0, y0, x1, y1, s, value):
    img[_px(y0, s):_px(y1, s), _px(x0, s):_px(x1, s)] = value


def render(tray, s, centre=None, paper=255, ink=0, notes=True):
    """Draw the tray page at s px per mm as a grey image.

    centre is the grey level of the area inside the markers, or None to leave
    it as paper. Markers always keep a white quiet zone so they stay readable.
    """
    W, H = tray["page"]
    img = np.full((_px(H, s), _px(W, s)), paper, np.uint8)
    w, h = tray["marker_size"]

    if centre is not None:
        _fill(img, *marker_box(tray), s, centre)
        for x, y in tray["markers"].values():
            _fill(img, x - QUIET, y - QUIET, x + w + QUIET, y + h + QUIET, s, paper)

    bg = paper if centre is None else centre
    faint = int(bg + (ink - bg) * 0.3)
    arm = 2
    for n, (x0, y0, x1, y1) in cells(tray).items():
        for cx, cy in [(x0, y0), (x1, y0), (x0, y1), (x1, y1)]:
            _fill(img, cx - arm, cy - 0.15, cx + arm, cy + 0.15, s, faint)
            _fill(img, cx - 0.15, cy - arm, cx + 0.15, cy + arm, s, faint)
        org = (_px(x0 + 1.5, s), _px(y0 + 5.5, s))
        cv2.putText(img, str(n), org, cv2.FONT_HERSHEY_SIMPLEX, 0.12 * s, faint, max(1, _px(0.3, s)), cv2.LINE_AA)

    for i, (x, y) in tray["markers"].items():
        bits = marker_bits(tray, i)
        mw, mh = w / len(bits), h / len(bits)
        for r, c in zip(*np.nonzero(~bits)):
            _fill(img, x + c * mw, y + r * mh, x + (c + 1) * mw, y + (r + 1) * mh, s, ink)

    if notes:
        x0, y0, x1, y1 = marker_box(tray)
        text = (f"VisionGauge tray. Print at 100% (actual size). "
                f"Outer edges of markers 0 and 1: {x1 - x0:g} mm, markers 0 and 3: {y1 - y0:g} mm.")
        # Start right of marker 3's quiet zone so the text can't touch it.
        org = (_px(x0 + w + QUIET + 2, s), _px(H - 5.5, s))
        cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.075 * s, ink, max(1, _px(0.2, s)), cv2.LINE_AA)
    return img
