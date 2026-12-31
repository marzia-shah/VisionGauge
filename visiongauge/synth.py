"""Synthetic tray photos with exact ground truth.

Parts are drawn flat on the paper, so these images test calibration,
rectification and measurement, but not the error caused by part height.
"""

import cv2
import numpy as np

from .calibrate import PATTERN, SQUARE, board_origin, render_board
from .geometry import apply_homography
from .sort import load_sizes  # noqa: F401  (tools import it from here)
from .tray import QUIET, cells, marker_box, render

TEX = 20   # texture px per mm
SHIFT = 4  # sub-pixel bits for cv2 drawing
LENGTHS = {"M5": [16, 20, 25, 30], "M6": [16, 20, 25, 30, 40], "M8": [20, 25, 30, 40, 50]}


def to_tex(pts_mm, s=TEX):
    # Pixel i of the texture covers [i/s, (i+1)/s) mm, so its centre is at
    # (i + 0.5)/s. cv2 drawing and remap work in pixel-centre coordinates.
    return np.asarray(pts_mm, float) * s - 0.5


def _fill_poly(img, polys_mm, value, k=8):
    """Fill polygons with edges weighted by the area they cover.

    cv2.fillPoly grows a shape by about half a pixel (0.6 px with LINE_AA),
    which here is 0.06 mm on a washer's diameter. Drawing at k times the
    resolution and averaging down leaves 0.5/k px.
    """
    pts = [to_tex(q) for q in polys_mm]
    lo = np.floor(np.vstack(pts).min(axis=0)).astype(int) - 2
    hi = np.ceil(np.vstack(pts).max(axis=0)).astype(int) + 3
    lo = np.maximum(lo, 0)
    hi = np.minimum(hi, img.shape[1::-1])
    (x0, y0), (x1, y1) = lo, hi
    big = np.zeros(((y1 - y0) * k, (x1 - x0) * k), np.uint8)
    # Texture pixel centre x sits at (x - x0 + 0.5) * k - 0.5 in the big image.
    sp = [np.round(((q - lo + 0.5) * k - 0.5) * (1 << SHIFT)).astype(np.int32) for q in pts]
    cv2.fillPoly(big, sp, 255, cv2.LINE_8, SHIFT)
    cover = cv2.resize(big, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    roi = img[y0:y1, x0:x1].astype(np.float32)
    img[y0:y1, x0:x1] = np.round(roi * (1 - cover) + value * cover).astype(np.uint8)


def _place(local, centre, angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.asarray(local) @ np.array([[c, s], [-s, c]]) + centre


def thread_profile(r, L, pitch, phase):
    """One side of an ISO metric thread from x=0 to the tip, as (x, distance from axis).

    Basic profile: crest flat p/8, root flat p/4, depth 0.541p. phase shifts
    the crests along the axis.
    """
    depth = 0.541 * pitch
    pts = []
    for a in np.arange(-pitch + phase, L - pitch, pitch):
        for dx, h in [(0, r), (pitch / 8, r), (7 * pitch / 16, r - depth), (11 * pitch / 16, r - depth)]:
            if 0 <= a + dx < L - pitch:
                pts.append((a + dx, h))
    return pts


def bolt_outline(d, L, pitch, s, k):
    """Side view of a hex bolt lying on a flat, axis along +x, x=0 under the head."""
    e = s / np.cos(np.pi / 6)  # across corners, the width seen from above
    r, depth = d / 2, 0.541 * pitch
    # Crests on the two sides are half a pitch apart, as on a real helix.
    top = [(x, -h) for x, h in thread_profile(r, L, pitch, 0)]
    bottom = [(x, h) for x, h in thread_profile(r, L, pitch, pitch / 2)]
    tip = [(L, -(r - depth)), (L, r - depth)]
    head_top = [(-k, -e / 2), (0, -e / 2), (0, -r)]
    head_bottom = [(0, r), (0, e / 2), (-k, e / 2)]
    return np.array(head_top + top + tip + bottom[::-1] + head_bottom)


def circle(r, n=180):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.stack([r * np.cos(t), r * np.sin(t)], 1)


def random_part(rng, sizes, p_odd):
    size = str(rng.choice(["M5", "M6", "M8"]))
    odd = rng.random() < p_odd
    if rng.random() < 0.55:
        b = sizes["bolts"][size]
        d = rng.uniform(*b["major"])
        if odd:
            d += rng.choice([-1, 1]) * rng.uniform(0.4, 0.6)
        part = {"kind": "bolt", "size": None if odd else size, "d": d,
                "L": float(rng.choice(LENGTHS[size])), "pitch": b["pitch"], "s": b["s"], "k": b["k"]}
    else:
        w = sizes["washers"]["normal"][size]
        d1 = rng.uniform(*w["d1"])
        d2 = rng.uniform(*w["d2"])
        if odd:
            d1 *= rng.uniform(1.12, 1.2)
        part = {"kind": "washer", "size": None if odd else size, "d1": d1, "d2": d2}
    part["odd"] = bool(odd)
    return part


def outline(part):
    """Polygons in local mm coordinates; a washer is (outer, hole)."""
    if part["kind"] == "bolt":
        return [bolt_outline(part["d"], part["L"], part["pitch"], part["s"], part["k"])]
    return [circle(part["d2"] / 2), circle(part["d1"] / 2)]


GRID = 5  # px per mm of the occupancy grid used to place parts


def _raster(polys, shape, grow_mm=0):
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [np.round(polys[0] * GRID).astype(np.int32)], 1)
    if grow_mm:
        k = 2 * round(grow_mm * GRID) + 1
        m = cv2.dilate(m, np.ones((k, k), np.uint8))
    return m


def _inside(polys, box):
    x0, y0, x1, y1 = box
    return all(((p > [x0, y0]) & (p < [x1, y1])).all() for p in polys)


def _against(rng, part, anchor, occ, markers, box, overlap):
    """Put part against anchor: touching (gap under 0.2 mm) or overlapping it by overlap mm."""
    direction = rng.uniform(0, 2 * np.pi)
    u = np.array([np.cos(direction), np.sin(direction)])
    angle = rng.uniform(0, 2 * np.pi)

    def polys_at(dist):
        return [_place(p, np.asarray(anchor["origin"]) + dist * u, angle) for p in outline(part)]

    def clear(dist):
        return not (_raster(polys_at(dist), occ.shape) & occ).any()

    hi = next((d for d in np.arange(2, 90, 2) if clear(d)), None)
    if hi is None:
        return None
    lo = 0.0
    while hi - lo > 0.05:
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if clear(mid) else (mid, hi)
    dist = hi - overlap if overlap else hi + rng.uniform(0, 0.15)
    polys = polys_at(dist)
    if not _inside(polys, box) or (_raster(polys, occ.shape) & markers).any():
        return None
    return polys, angle, np.asarray(anchor["origin"]) + dist * u


def place_parts(rng, tray, parts, layout="apart"):
    """Give each part a centre and an angle on the tray.

    layout is "apart" (3 mm clear of each other), "touching" (most parts laid
    against one already down, gap under 0.2 mm), "overlapping" (most parts
    lying 1 to 2 mm onto one already down, which they then hide), or "cells"
    (one part per numbered evaluation cell, as in the photos matched to
    caliper readings).
    """
    W, H = tray["page"]
    shape = (int(H * GRID), int(W * GRID))
    markers = np.zeros(shape, np.uint8)
    w, h = tray["marker_size"]
    for x, y in tray["markers"].values():
        markers[int((y - QUIET) * GRID):int((y + h + QUIET) * GRID),
                int((x - QUIET) * GRID):int((x + w + QUIET) * GRID)] = 1
    occ = markers.copy()
    box = marker_box(tray)
    cell_boxes = list(cells(tray).items())
    placed = []
    for part in parts:
        spot = None
        if layout == "cells":
            if len(placed) == len(cell_boxes):
                break
            n, (cx0, cy0, cx1, cy1) = cell_boxes[len(placed)]
            centre = np.array([(cx0 + cx1) / 2, (cy0 + cy1) / 2])
            for _ in range(100):
                angle = rng.uniform(0, 2 * np.pi)
                polys = [_place(p, centre, angle) for p in outline(part)]
                if _inside(polys, (cx0 + 1, cy0 + 1, cx1 - 1, cy1 - 1)):
                    spot = polys, angle, centre
                    break
            if spot is None:
                continue
            part = {**part, "cell": n}
        elif layout in ("touching", "overlapping") and placed and rng.random() < 0.8:
            j = int(rng.integers(len(placed)))
            spot = _against(rng, part, placed[j], occ, markers, box,
                            rng.uniform(1, 2) if layout == "overlapping" else 0)
            if spot is not None:
                placed[j]["contact"] = True
                part = {**part, "contact": True}
        if spot is None and layout != "cells":
            for _ in range(300):
                centre = rng.uniform([box[0] + 10, box[1] + 10], [box[2] - 10, box[3] - 10])
                angle = rng.uniform(0, 2 * np.pi)
                polys = [_place(p, centre, angle) for p in outline(part)]
                if _inside(polys, box) and not (_raster(polys, shape, grow_mm=3) & occ).any():
                    spot = polys, angle, centre
                    break
        if spot is None:
            continue
        polys, angle, origin = spot
        occ |= _raster(polys, shape)
        # origin is the part's own (0, 0), under a bolt's head; centre is the middle of its outline.
        placed.append({"contact": False, **part, "origin": np.asarray(origin).tolist(),
                       "centre": np.mean(polys[0], axis=0).tolist(), "angle": float(angle),
                       "polygon_mm": [p.tolist() for p in polys]})
    return placed


def _sector(r0, r1, a0, a1, n=40):
    t = np.linspace(a0, a1, n)
    outer = np.stack([r1 * np.cos(t), r1 * np.sin(t)], 1)
    inner = np.stack([r0 * np.cos(t), r0 * np.sin(t)], 1)[::-1]
    return np.vstack([outer, inner])


def draw_parts(tex, parts, rng, s=TEX, shadows=True, shiny=0.0):
    """Draw parts in order, so a later part hides an earlier one it overlaps.

    shiny is the share of parts given highlights brighter than the paper, the
    way polished zinc catches a lamp. Each part records whether it got one.
    """
    for part in parts:
        polys = [np.asarray(p) for p in part["polygon_mm"]]
        mask = np.zeros_like(tex)
        _fill_poly(mask, polys, 255)

        off = rng.uniform(0.3, 1.2, 2) * rng.choice([-1, 1], 2)
        depth = rng.uniform(0.15, 0.35) if shadows else 0
        sh = np.roll(mask, (int(off[1] * s), int(off[0] * s)), axis=(0, 1))
        sh = cv2.GaussianBlur(sh, (0, 0), 0.8 * s).astype(np.float32) / 255
        tex[:] = (tex * (1 - depth * sh)).astype(np.uint8)

        part["shiny"] = bool(rng.random() < shiny)
        g = int(rng.uniform(170, 215) if part["shiny"] else rng.uniform(110, 200))
        _fill_poly(tex, polys, g)
        glint = 255 if part["shiny"] else min(255, g + 45)
        o, a = part["origin"], part["angle"]
        if part["kind"] == "bolt":
            # A bright stripe along the shank, where a cylinder catches the light.
            r = part["d"] / 2
            v0, v1 = (-0.6 * r, 0.15 * r) if part["shiny"] else (-0.35 * r, -0.05 * r)
            stripe = np.array([(0.5, v0), (part["L"] - 1, v0), (part["L"] - 1, v1), (0.5, v1)])
            _fill_poly(tex, [_place(stripe, o, a)], glint)
            if part["shiny"]:
                e, k = part["s"] / np.cos(np.pi / 6), part["k"]
                face = np.array([(-0.8 * k, -0.35 * e), (-0.2 * k, -0.35 * e), (-0.2 * k, 0.05 * e), (-0.8 * k, 0.05 * e)])
                _fill_poly(tex, [_place(face, o, a)], glint)
        elif part["shiny"]:
            ring = (part["d2"] - part["d1"]) / 2
            start = rng.uniform(0, 2 * np.pi)
            arc = _sector(part["d1"] / 2 + 0.25 * ring, part["d2"] / 2 - 0.2 * ring, start, start + 2.2)
            _fill_poly(tex, [_place(arc, o, a)], glint)


def look_at(target, dist, tilt, tilt_dir, yaw):
    """World-to-camera (R, t) for a camera dist mm from target on the table.

    World axes: x right and y down the page, z into the table.
    """
    Rz = cv2.Rodrigues(np.array([0, 0, np.deg2rad(yaw)]))[0]
    axis = np.array([np.cos(np.deg2rad(tilt_dir)), np.sin(np.deg2rad(tilt_dir)), 0])
    Rt = cv2.Rodrigues(axis * np.deg2rad(tilt))[0]
    R = Rz @ Rt
    C = np.append(target, 0) - dist * (R.T @ [0, 0, 1])
    return R, -R @ C


def plane_homography(K, R, t):
    """H mapping table mm (x, y) to ideal (undistorted) image px."""
    H = K @ np.column_stack([R[:, 0], R[:, 1], t])
    return H / H[2, 2]


def random_camera(rng, size=(2000, 1500)):
    w, h = size
    f = rng.uniform(0.75, 0.875) * w  # about a 60 to 67 degree view across, like a phone's main camera
    K = np.array([[f, 0, w / 2 + rng.uniform(-20, 20)], [0, f, h / 2 + rng.uniform(-20, 20)], [0, 0, 1]])
    dist = np.array([rng.uniform(-0.15, 0.05), rng.uniform(-0.05, 0.08),
                     rng.uniform(-1e-3, 1e-3), rng.uniform(-1e-3, 1e-3), 0.0])
    return K, dist


def project(pts_mm, K, dist, R, t):
    obj = np.hstack([pts_mm, np.zeros((len(pts_mm), 1))])
    img, _ = cv2.projectPoints(obj, cv2.Rodrigues(R)[0], t, K, dist)
    return img.reshape(-1, 2)


def pose_seeing(rng, K, dist, size, corners_mm, target, max_tilt, fill, margin=40):
    """Random pose that keeps every corner inside the image.

    Checked with and without lens distortion, since undistorting a photo
    moves points near the border outwards.
    """
    w, h = size
    span = np.ptp(corners_mm, axis=0).max()

    def inside(p):
        return (p > margin).all() and (p < [w - margin, h - margin]).all()

    for _ in range(200):
        tilt, tilt_dir, yaw = rng.uniform(0, max_tilt), rng.uniform(0, 360), rng.uniform(-20, 20)
        dist_mm = K[0, 0] * span / (fill * w)
        for _ in range(15):
            R, t = look_at(target, dist_mm, tilt, tilt_dir, yaw)
            if inside(project(corners_mm, K, dist, R, t)) and inside(project(corners_mm, K, None, R, t)):
                return R, t
            dist_mm *= 1.08
    raise RuntimeError("no pose keeps the target in view")


def render_view(tex, s, K, dist, R, t, size, border=70):
    """Photograph a flat texture (s px per mm) lying on the table."""
    w, h = size
    u, v = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    px = np.stack([u.ravel(), v.ravel()], 1).reshape(-1, 1, 2)
    crit = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 30, 1e-6)
    ideal = cv2.undistortPoints(px, K, dist, P=K, criteria=crit).reshape(-1, 2)
    mm = apply_homography(np.linalg.inv(plane_homography(K, R, t)), ideal)
    m = to_tex(mm, s).astype(np.float32)
    return cv2.remap(tex, m[:, 0].reshape(h, w), m[:, 1].reshape(h, w), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=border)


def camera_effects(gray, rng):
    """Uneven light, colour cast, blur, noise and JPEG, as from a phone."""
    h, w = gray.shape
    y, x = np.mgrid[-1:1:h * 1j, -1:1:w * 1j]
    light = 1 + rng.uniform(-0.12, 0.12) * x + rng.uniform(-0.12, 0.12) * y - rng.uniform(0, 0.2) * (x * x + y * y) / 2
    img = gray.astype(np.float32)[..., None] * light[..., None] * rng.uniform(0.9, 1.05, 3)
    img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.3, 0.9))
    img += rng.normal(0, rng.uniform(1.5, 4), img.shape)
    img = np.clip(img, 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(85, 96))])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def tray_photo(rng, tray, sizes, cam=None, size=(2000, 1500), max_tilt=15, centre=None,
               n_parts=(4, 9), p_odd=0.15, shadows=True, layout="apart", shiny=0.0, parts=None):
    """Return (BGR image, ground truth dict) for one synthetic tray photo.

    layout and shiny are passed to place_parts and draw_parts. parts, if
    given, are placed instead of new random ones (random_part dicts).
    """
    K, dist = cam if cam is not None else random_camera(rng, size)
    tex = render(tray, TEX, centre=centre, paper=235, ink=25)
    if parts is None:
        parts = [random_part(rng, sizes, p_odd) for _ in range(rng.integers(*n_parts))]
    parts = place_parts(rng, tray, parts, layout)
    draw_parts(tex, parts, rng, shadows=shadows, shiny=shiny)
    tex = cv2.GaussianBlur(tex, (0, 0), 0.6)

    x0, y0, x1, y1 = marker_box(tray)
    box = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)
    target = box.mean(axis=0) + rng.uniform(-15, 15, 2)
    R, t = pose_seeing(rng, K, dist, size, box, target, max_tilt, fill=0.85)
    img = camera_effects(render_view(tex, TEX, K, dist, R, t, size), rng)
    truth = {"size": list(size), "K": K.tolist(), "dist": dist.tolist(), "R": R.tolist(),
             "t": t.tolist(), "H_img_from_mm": plane_homography(K, R, t).tolist(),
             "background": "grey" if centre is not None else "white", "parts": parts}
    return img, truth


def board_photo(rng, cam, size=(2000, 1500), max_tilt=40, pattern=PATTERN, square=SQUARE):
    """Return (BGR image, (R, t)) for one synthetic checkerboard photo."""
    K, dist = cam
    s = 10
    tex = cv2.GaussianBlur(render_board(s, pattern, square, paper=235, ink=25), (0, 0), 0.6)
    x0, y0 = board_origin(pattern, square)
    cols, rows = pattern
    box = np.array([[x0, y0], [x0 + (cols + 1) * square, y0],
                    [x0 + (cols + 1) * square, y0 + (rows + 1) * square], [x0, y0 + (rows + 1) * square]])
    target = box.mean(axis=0) + rng.uniform(-20, 20, 2)
    R, t = pose_seeing(rng, K, dist, size, box, target, max_tilt, fill=rng.uniform(0.45, 0.85))
    return camera_effects(render_view(tex, s, K, dist, R, t, size), rng), (R, t)
