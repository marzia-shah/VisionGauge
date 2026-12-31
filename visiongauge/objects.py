"""Find things on the sheet that are no bolt, washer or nut.

The network only knows the parts. Whatever else lies there shows because it
is darker than the paper or has a colour: this works on a small copy of the
tray, 2 px per mm, and compares every pixel with the paper around it. White
things on white paper can't be found this way.
"""

import cv2
import numpy as np

from .sort import UNKNOWN
from .tray import cell_of, marker_area, tray_area

SCALE = 2          # px per mm of the small copy
DIM = 0.62         # share of the paper's brightness below which a pixel isn't paper; soft shadows are lighter
TINT = 14          # difference in colour (Lab a and b) from the paper; wood seen past the edge is masked out
EDGE = 0.10        # change in brightness across 1 mm, as a share of the paper's, that a real outline has
CRISP = 0.5        # share of a thing's outline that must be that sharp; the shadow of a phone or a hand is soft all around
MIN_AREA = 45      # mm2; the printed crosses and numbers are far smaller
MIN_WIDTH = 4.0    # mm; creases and pen lines are thinner
KEEP_OFF = 3.0     # mm around a part that belong to the part and its shadow


def paper_level(small):
    """Brightness of the bare sheet at every pixel: a smooth surface through what is most likely paper."""
    h, w = small.shape
    y, x = np.mgrid[0:h:6, 0:w:6]
    v = small[::6, ::6].astype(np.float64).ravel()
    x, y = x.ravel() / w - 0.5, y.ravel() / h - 0.5
    A = np.column_stack([np.ones_like(x), x, y, x * x, x * y, y * y])
    use = v > np.percentile(v, 35)
    for _ in range(6):
        c = np.linalg.lstsq(A[use], v[use], rcond=None)[0]
        off = v - A @ c
        use = (off > -0.08 * v.max()) & (off < 0.12 * v.max())
        if use.sum() < 50:
            break
    y, x = np.mgrid[0:h, 0:w]
    x, y = x / w - 0.5, y / h - 0.5
    return np.maximum(c[0] + c[1] * x + c[2] * y + c[3] * x * x + c[4] * x * y + c[5] * y * y, 1).astype(np.float32)


def find(top, masks, tray):
    """What lies on the rectified tray and isn't covered by masks, the parts' own: a list like the pipeline's parts.

    Their kind is "object" and their flag UNKNOWN. edge is True if the thing reaches out of the area between the markers, as a hand does.
    """
    s = tray["px_per_mm"]
    k = SCALE / s
    small = cv2.resize(top, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    size = small.shape[1::-1]
    area = cv2.resize(tray_area(tray), size, interpolation=cv2.INTER_NEAREST)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    paper = paper_level(np.where(area > 0, lab[..., 0], np.median(lab[..., 0][area > 0])))
    inside = area > 0
    a, b = (np.median(lab[..., i][inside & (lab[..., 0] > 0.85 * paper)]) if inside.any() else 128 for i in (1, 2))
    tint = np.hypot(lab[..., 1] - a, lab[..., 2] - b)
    odd = ((lab[..., 0] < DIM * paper) | (tint > TINT)).astype(np.uint8)
    v = cv2.GaussianBlur(lab, (0, 0), 0.8)
    steep = sum(cv2.Sobel(v, cv2.CV_32F, dx, dy, ksize=3, scale=SCALE / 8) ** 2 for dx, dy in ((1, 0), (0, 1)))
    steep = np.sqrt(steep.sum(axis=2)) / paper  # change per mm
    near = cv2.dilate(steep, np.ones((5, 5), np.uint8))
    odd |= (steep > 1.5 * EDGE).astype(np.uint8)
    odd[cv2.resize(marker_area(tray), size, interpolation=cv2.INTER_NEAREST) > 0] = 0
    part = np.zeros(odd.shape, np.uint8)
    for m in masks:
        part |= (cv2.resize(m, size, interpolation=cv2.INTER_NEAREST) > 0).astype(np.uint8)
    r = 2 * round(KEEP_OFF * SCALE) + 1
    odd[cv2.dilate(part, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r, r))) > 0] = 0
    odd[~inside] = 0
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    joined = cv2.morphologyEx(odd, cv2.MORPH_CLOSE, disc)  # a light thing shows as its outline: close and fill it
    cnts, _ = cv2.findContours(joined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(joined, cnts, -1, 1, cv2.FILLED)
    thin = round(MIN_WIDTH * SCALE * 0.75)
    joined = cv2.morphologyEx(joined, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (thin, thin)))
    n, labels, stats, centres = cv2.connectedComponentsWithStats(joined)
    rim = cv2.erode(area, np.ones((5, 5), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0) == 0
    out = []
    for i in range(1, n):
        x, y, w, h, _ = stats[i]
        box = np.s_[y:y + h, x:x + w]
        m = (labels[box] == i).astype(np.uint8)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        line = cnts[0][:, 0] if len(cnts) == 1 else np.vstack(cnts)[:, 0]
        ys, xs = line[:, 1] + y, line[:, 0] + x
        free = ~rim[ys, xs]  # what is cut off at the edge of the area has no outline there
        if free.sum() < 10 or (near[ys, xs][free] > EDGE).mean() < CRISP:
            continue
        if m.sum() < MIN_AREA * SCALE ** 2 or min(cv2.minAreaRect(max(cnts, key=cv2.contourArea))[1]) < MIN_WIDTH * SCALE:
            continue
        cv2.drawContours(m, cnts, -1, 1, cv2.FILLED)
        full = np.zeros(top.shape[:2], np.uint8)
        X, Y = round(x / k), round(y / k)
        big = cv2.resize(m * np.uint8(255), None, fx=1 / k, fy=1 / k, interpolation=cv2.INTER_LINEAR)
        big = (big > 127).astype(np.uint8)[:full.shape[0] - Y, :full.shape[1] - X] * np.uint8(255)
        full[Y:Y + big.shape[0], X:X + big.shape[1]] = big
        centre = np.array([x + w / 2, y + h / 2]) / SCALE
        out.append({"kind": "object", "mask": full, "measure": None, "size": None, "length": None, "flag": UNKNOWN,
                    "confidence": None, "centre_mm": centre, "cell": cell_of(tray, centre), "edge": bool((rim[box] & (m > 0)).any())})
    return out
