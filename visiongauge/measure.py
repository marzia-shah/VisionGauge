"""Measure bolts and washers in the rectified top-down image.

A mask only says where a part is. The numbers come from Canny edges near the
part, fitted with our RANSAC lines and circles, so a mask that is a few
pixels off does not move the result. One pixel is 1/s mm.
"""

import cv2
import numpy as np

from .geometry import line_distances, ransac_circle, ransac_line
from .shadow import bounds

# Edge sharpness below this is a shadow, not a part. On synthetic trays the
# 5th percentile on true outlines was 1.23 and the median on shadow edges 0.93.
SHARP = 1.15


def crop(img, mask, pad):
    """Crop around the mask; the mask comes back as 0/255 uint8."""
    x, y, w, h = bounds(mask)
    x0, y0 = max(x - pad, 0), max(y - pad, 0)
    x1, y1 = min(x + w + pad, mask.shape[1]), min(y + h + pad, mask.shape[0])
    m = (mask[y0:y1, x0:x1] > 0).astype(np.uint8) * 255
    return img[y0:y1, x0:x1], m, np.array([x0, y0])


def crop_dark(dark, mask, pad):
    return None if dark is None else (crop(dark[0], mask, pad)[0], dark[1])


def _ring(mask, r):
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    return cv2.dilate(mask, k, iterations=r) & ~cv2.erode(mask, k, iterations=r)


def edge_points(gray, mask, s, band_mm=0.8, dark=None, sharp=SHARP):
    """Sharp sub-pixel Canny edge points of a part's crop: (x, y) rows, and which lie near the outline.

    Thresholds come from the gradient along the mask outline, so they follow
    the part's own contrast: white paper, dark card, shiny or dull. They are
    low on purpose, because a shadow can leave one side of a part with little
    contrast; the band around the outline keeps the clutter out, including
    the bright stripe a lamp puts along a bolt's shank.

    Canny marks whole pixels and, on a step between two pixels, always picks
    the same side. Each point is moved to the peak of a parabola through the
    gradient magnitude across the edge (Devernay 1995).

    dark is (level image, limit) for a dark part, from shadow.py: edges whose
    darker side is lighter than the limit are the edge of a shadow. Edges less
    sharp than sharp are dropped too, for the same reason.
    """
    blur = cv2.GaussianBlur(gray, (0, 0), max(0.1 * s, 0.7))
    gx, gy = cv2.Sobel(blur, cv2.CV_32F, 1, 0), cv2.Sobel(blur, cv2.CV_32F, 0, 1)
    mag = np.hypot(gx, gy)
    hi = 0.3 * np.percentile(mag[_ring(mask, max(1, round(0.5 * s))) > 0], 90)
    ys, xs = np.nonzero(cv2.Canny(blur, 0.4 * hi, hi, L2gradient=True))
    near = _ring(mask, max(1, round(band_mm * s)))[ys, xs] > 0

    if len(xs) == 0:
        return np.zeros((0, 2)), np.zeros(0, bool)
    n = np.column_stack([gx[ys, xs], gy[ys, xs]])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
    p = np.column_stack([xs, ys]).astype(np.float32)

    m0, mp, mm = mag[ys, xs], sample(mag, p + n), sample(mag, p - n)
    den = mm - 2 * m0 + mp
    off = np.where(den < 0, 0.5 * (mm - mp) / np.where(den < 0, den, -1), 0)
    p = p + np.clip(off, -0.5, 0.5)[:, None] * n
    ok = sharpness(blur, m0, p, n, s) > sharp
    if dark is not None:
        lev, limit = dark
        inner = [sample(lev, (p - q * s * n).astype(np.float32)) for q in (0.3, 0.5)]
        ok &= np.minimum(*inner) < limit
    return p[ok], near[ok]


def sharpness(blur, mag, p, n, s):
    """Gradient peak over the step across 1 mm: high for a crisp edge, low for a soft one.

    A part's outline is as sharp as the camera allows; the edge of a lamp's
    shadow is spread over about a millimetre. Across a sharp step this ratio
    is near the Sobel gain over the blur width; across a gentle ramp it drops
    towards 8/(2 * 0.5 * s).
    """
    f = blur.astype(np.float32)
    w = 0.5 * s * n
    return mag / (np.abs(sample(f, p + w) - sample(f, p - w)) + 1)


def sample(img, q):
    """Bilinear values of img at the (x, y) rows of q."""
    # remap wants a 2-D map under 32767 rows, so lay the points out in rows of 1024.
    n = len(q)
    pad = np.zeros(((n + 1023) // 1024 * 1024, 2), np.float32)
    pad[:n] = q
    grid = pad.reshape(-1, 1024, 2)
    return cv2.remap(img, grid[..., 0], grid[..., 1], cv2.INTER_LINEAR).ravel()[:n]


def _points(binary):
    ys, xs = np.nonzero(binary)
    return np.column_stack([xs, ys]).astype(float)


def _axis_frame(mask):
    """Centre and rotation (columns: axis, normal) of a mask's long axis."""
    p = _points(mask)
    c = p.mean(axis=0)
    _, _, vt = np.linalg.svd(p - c, full_matrices=False)
    a = vt[0]
    return c, np.column_stack([a, [-a[1], a[0]]])


def _width_profile(uv):
    """Mask width across the axis, per whole-pixel step along it; 0 where the mask has a gap."""
    u = np.round(uv[:, 0]).astype(int)
    lo, n = u.min(), u.max() - u.min() + 1
    vmax = np.full(n, -np.inf)
    vmin = np.full(n, np.inf)
    np.maximum.at(vmax, u - lo, uv[:, 1])
    np.minimum.at(vmin, u - lo, uv[:, 1])
    return np.arange(lo, lo + n), np.where(np.isfinite(vmax), vmax - vmin, 0)


def _crests(euv, u0, u1, step):
    """Outermost edge point on each side in every step-long window of [u0, u1], and the window count."""
    top, bottom = [], []
    windows = np.arange(u0, u1 - step / 2, step)
    for a in windows:
        w = euv[(euv[:, 0] >= a) & (euv[:, 0] < a + step)]
        if (w[:, 1] > 0).any():
            top.append(w[w[:, 1].argmax()])
        if (w[:, 1] < 0).any():
            bottom.append(w[w[:, 1].argmin()])
    return np.array(top), np.array(bottom), len(windows)


def _coverage(x, lo, hi, step):
    """Share of the step-wide bins of [lo, hi) that hold at least one of x."""
    n = int(np.ceil((hi - lo) / step))
    if n <= 0:
        return 0.0
    x = x[(x >= lo) & (x < hi)]
    return len(np.unique(((x - lo) // step).astype(int))) / n


def _teeth(euv, line, u0, u1, s):
    """Depth of the zigzag that the outermost edge points make along a crest line, in px."""
    e = euv[(euv[:, 0] >= u0) & (euv[:, 0] < u1)]
    n = np.array([-line[1][1], line[1][0]])
    n = n * np.sign((line[0] - [line[0][0], 0]) @ n)
    out = (e - line[0]) @ n  # positive is outside the crest line
    near = (out < 0.3 * s) & (out > -1.0 * s)
    if near.sum() < 10:
        return 0.0
    b = ((e[near, 0] - u0) // (0.12 * s)).astype(int)
    far = np.full(b.max() + 1, -np.inf)
    np.maximum.at(far, b, out[near])
    lo, hi = np.percentile(far[np.isfinite(far)], [15, 85])
    return float(hi - lo)


def measure_bolt(gray, mask, s, dark=None, sharp=SHARP):
    """Thread crest diameter d and length L under the head, in mm.

    Returns a dict, or None if the shape doesn't look like a bolt with a head.
    "lines" holds the two crest lines and the axis from face to tip, as
    (x0, y0, x1, y1) in image pixels, for drawing. "outline" says how much of
    the outline the fits found, from 0 to 1: "edges" is the share of the
    shank where the weaker crest line has an inlier, "head" the share of the
    weaker shoulder under the head, "tip" the share of the end face. Another
    part lying across the bolt shows up as a gap in one of them. "thread"
    compares how deep the thread's zigzag is on the two sides: near 0 means
    one side is smooth, so a dark shadow was taken for the shank's edge.
    """
    g, m, o = crop(gray, mask, int(2 * s))
    dark = crop_dark(dark, mask, int(2 * s))
    c, R = _axis_frame(m)
    uv = (_points(m) - c) @ R
    us, width = _width_profile(uv)
    n = len(us)
    if n < 4 * s:
        return None
    shank_w = np.median(width[int(0.3 * n):int(0.7 * n)])
    if shank_w <= 0:
        return None
    head = width > 1.3 * shank_w
    # Keep the head at -u.
    if head[: n // 2].sum() < head[n // 2:].sum():
        R = -R
        uv = -uv
        us, width = _width_profile(uv)
        head = width > 1.3 * shank_w
    first = head[: int(0.4 * n)]
    if not first.any():
        return None
    u_face = us[: int(0.4 * n)][first].max()
    head_w = np.median(width[: int(0.4 * n)][first])
    u_end = us[-1]

    p, near = edge_points(g, m, s, dark=dark, sharp=sharp)
    euv = (p[near] - c) @ R
    top, bottom, windows = _crests(euv, u_face + 1.0 * s, u_end - 1.5 * s, 1.5 * s)
    if len(top) < 5 or len(bottom) < 5:
        return None
    lt, it = ransac_line(top, 0.15 * s)
    lb, ib = ransac_line(bottom, 0.15 * s)
    if lt is None or lb is None:
        return None
    # A lopsided mask can tilt its principal axis a degree or two off the bolt,
    # which puts the two shoulders under the head at different u. The crest
    # lines can't tilt that way, so the rest happens in a frame turned to them.
    along = lt[1] * np.sign(lt[1][0]) + lb[1] * np.sign(lb[1][0])
    along /= np.linalg.norm(along)
    F = np.column_stack([along, [-along[1], along[0]]])
    euv, R = euv @ F, R @ F
    lt, lb = (lt[0] @ F, lt[1] @ F), (lb[0] @ F, lb[1] @ F)
    mid = np.array([(u_face + u_end) / 2, 0.0])
    pt = lt[0] + lt[1] * (mid[0] - lt[0][0]) / lt[1][0]
    pb = lb[0] + lb[1] * (mid[0] - lb[0][0]) / lb[1][0]
    d = (line_distances(lb, pt[None])[0] + line_distances(lt, pb[None])[0]) / 2

    # The end face of the tip, found from edges: a rough mask can overshoot it.
    # Edges more than 0.3 mm past the mask are the tip's shadow on white paper.
    tip = euv[(euv[:, 0] > u_end - 2 * s) & (euv[:, 0] < u_end + 0.3 * s) & (np.abs(euv[:, 1]) < 0.4 * shank_w), 0]
    if len(tip):
        tip = tip[tip > np.percentile(tip, 95) - 0.3 * s]
    u_tip = np.median(tip) if len(tip) else u_end
    # Each side of the head is judged about its own position. Seen from an
    # angle, the underside of a round head is an ellipse, so its two sides
    # show at different u and are not straight.
    bin_w = 0.25 * s
    sides, head = [], 1.0
    for v in (euv[:, 1], -euv[:, 1]):
        w = euv[(np.abs(euv[:, 0] - u_face) < 1.2 * s) & (v > 0.6 * shank_w) & (v < 0.45 * head_w)]
        at = np.median(w[:, 0]) if len(w) else u_face
        if len(w):
            sides.append(at)
        shoulder = np.abs(w[np.abs(w[:, 0] - at) < 0.35 * s, 1])
        head = min(head, _coverage(shoulder, 0.6 * shank_w, 0.45 * head_w, bin_w))
    u_face = np.mean(sides) if sides else u_face
    end = euv[np.abs(euv[:, 0] - u_tip) < 0.15 * s, 1]
    teeth = sorted(_teeth(euv, line, u_face + 1.0 * s, u_tip - 1.0 * s, s) for line in (lt, lb))
    thread = 1.0 if teeth[1] < 0.15 * s else teeth[0] / teeth[1]
    outline = {"edges": min(it.sum(), ib.sum()) / windows, "thread": thread, "head": head,
               "tip": _coverage(end, -0.3 * shank_w, 0.3 * shank_w, bin_w)}

    def seg(line):
        a, b = (line[0] + line[1] * (u - line[0][0]) / line[1][0] for u in (u_face, u_tip))
        return np.concatenate([a @ R.T + c + o, b @ R.T + c + o]).tolist()

    axis = np.concatenate([np.array([u_face, 0]) @ R.T + c + o, np.array([u_tip, 0]) @ R.T + c + o])
    return {"d": d / s, "L": (u_tip - u_face) / s, "fit_points": int(it.sum() + ib.sum()),
            "outline": {k: round(float(v), 3) for k, v in outline.items()},
            "lines": [seg(lt), seg(lb), axis.tolist()]}


def measure_washer(gray, mask, s, dark=None, sharp=SHARP):
    """Inner diameter d1 and outer diameter d2, in mm. d1 is None if no hole is found.

    "circles" holds (cx, cy, r) in image pixels for drawing. "outline" holds
    the share of each circle, by angle, that has inliers of its fit.
    """
    g, m, o = crop(gray, mask, int(1.5 * s))
    dark = crop_dark(dark, mask, int(1.5 * s))
    cnt = max(cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)
    (cx, cy), r0 = cv2.minEnclosingCircle(cnt)
    c0 = np.array([cx, cy])
    p, near = edge_points(g, m, s, dark=dark, sharp=sharp)
    dist = np.linalg.norm(p - c0, axis=1)

    outer = p[near & (np.abs(dist - r0) < 0.1 * r0 + 0.5 * s)]
    if len(outer) < 10:
        return None
    circle, io = ransac_circle(
        outer, 0.15 * s, accept=lambda c, r: (abs(r - r0) < 0.25 * r0) & (np.linalg.norm(c - c0, axis=1) < 0.25 * r0))
    if circle is None:
        return None
    co, ro = circle

    inner = p[np.linalg.norm(p - co, axis=1) < ro - 0.6 * s]
    inner = inner[_radial(g, inner, co, s) > 0.9]
    d1, circles, hole_cover = None, [[*(co + o), ro]], 0.0
    hole, cover = _hole(inner, co, ro, s)
    if hole is not None:
        d1 = 2 * hole[1] / s
        circles.append([*(hole[0] + o), hole[1]])
        hole_cover = cover
    return {"d1": d1, "d2": 2 * ro / s, "fit_points": int(io.sum()),
            "outline": {"outer": round(_arc_coverage(outer[io], co), 3), "hole": round(hole_cover, 3)},
            "circles": [[float(v) for v in q] for q in circles]}


NUT_ANGLES = np.radians(np.arange(0, 360, 5.0))


def measure_nut(mask, s):
    """How far a nut's outline reaches in every direction, for height.fit_nut to fit a hexagon to.

    The outline is the mask's, not the edges': a nut's bright side faces hardly
    stand out from white paper, and the sizes are so far apart (8, 10 and 13 mm
    across the flats) that the mask is good enough to tell them. "reach" is in mm from "centre", which is
    in image px, in the directions NUT_ANGLES.
    """
    _, m, o = crop(mask, mask, 2)
    cnt = max(cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)
    hull = cv2.convexHull(cnt).reshape(-1, 2).astype(float)
    c = _points(m).mean(axis=0)
    n = np.column_stack([np.cos(NUT_ANGLES), np.sin(NUT_ANGLES)])
    return {"reach": (((hull - c) @ n.T).max(axis=0) + 0.5) / s, "centre": (c + o).tolist(),
            "filled": float(cv2.contourArea(cnt) / max(cv2.contourArea(hull.astype(np.float32)), 1)), "outline": {}}


def _radial(gray, pts, centre, s):
    """How well each edge faces the centre, 0 to 1. Scratches and pits in the metal face any way."""
    if not len(pts):
        return np.zeros(0)
    blur = cv2.GaussianBlur(gray, (0, 0), max(0.1 * s, 0.7))
    n = np.column_stack([sample(cv2.Sobel(blur, cv2.CV_32F, *d), pts.astype(np.float32)) for d in ((1, 0), (0, 1))])
    u = pts - centre
    return np.abs((n * u).sum(axis=1)) / (np.linalg.norm(n, axis=1) * np.linalg.norm(u, axis=1) + 1e-9)


def _hole(pts, co, ro, s, whole=0.65):
    """The washer's hole as (circle, share of it found), or (None, 0).

    A real washer shows more circles than its hole: the bevel of the outer rim
    is often the clearest of them, and the hole has a bevel too. All are
    concentric, and the hole is the smallest. What lies inside it, such as the
    edge of a shadow, doesn't make a whole circle about the same centre.
    """
    found, dist = [], np.linalg.norm(pts - co, axis=1) if len(pts) else np.zeros(0)
    # Search one ring at a time: a scratched face gives so many edges that no circle stands out among all of them.
    for i, mid in enumerate(np.arange(0.25, 0.9, 0.08) * ro):
        ring = pts[np.abs(dist - mid) < 0.12 * ro]
        if len(ring) < 10:
            continue
        c, inliers = ransac_circle(
            ring, 0.15 * s, seed=i,
            accept=lambda c, r: (0.2 * ro < r) & (r < 0.9 * ro) & (np.linalg.norm(c - co, axis=1) < 0.12 * ro))
        if c is not None:
            found.append((c, _arc_coverage(ring[inliers], c[0])))
    if not found:
        return None, 0.0
    return min((f for f in found if f[1] >= whole), key=lambda f: f[0][1], default=max(found, key=lambda f: f[1]))


def _arc_coverage(pts, centre, bins=72):
    a = np.arctan2(pts[:, 1] - centre[1], pts[:, 0] - centre[0])
    return _coverage(a, -np.pi, np.pi, 2 * np.pi / bins)


def measure(gray, mask, kind, s, dark=None, sharp=SHARP):
    if kind == "bolt":
        return measure_bolt(gray, mask, s, dark, sharp)
    if kind == "washer":
        return measure_washer(gray, mask, s, dark, sharp)
    if kind == "nut":
        return measure_nut(mask, s)
    return None
