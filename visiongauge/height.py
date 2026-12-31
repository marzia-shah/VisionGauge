"""Correct bolt and washer measurements for the height of the part above the tray.

The homography is true on the paper. A point at height h above it appears
where the ray from the camera through that point meets the paper, which is
further from the camera's foot by Z / (Z - h), with Z the camera height. A
bolt's outline also widens when the camera sees it from the side. See
docs/reviews/sol_math.md for the derivation.

Assumes the bolt rests on the rim or a flat of its head and on its tip, with
the head's half width taken from config/sizes.yaml for its diameter.
"""

import numpy as np

from .measure import NUT_ANGLES

NUT_HEIGHTS = np.arange(0.3, 0.61, 0.05)  # as shares of the width across flats; standard ones are 0.46 to 0.59, thin ones 0.3


def camera_centre(H, K):
    """Camera position (x, y, height) in tray mm. H maps undistorted image px to tray mm."""
    B = np.linalg.inv(K) @ np.linalg.inv(H)
    B /= (np.linalg.norm(B[:, 0]) + np.linalg.norm(B[:, 1])) / 2
    if B[2, 2] < 0:  # the tray is in front of the camera
        B = -B
    U, _, Vt = np.linalg.svd(np.column_stack([B[:, 0], B[:, 1], np.cross(B[:, 0], B[:, 1])]))
    C = -(U @ Vt).T @ B[:, 2]
    return np.array([C[0], C[1], abs(C[2])])


def head_radius(d, sizes):
    """Half the head's width for a thread diameter, between and beyond the listed sizes too."""
    b = sorted((v["d"], v["s"]) for v in sizes["bolts"].values())
    return float(np.interp(d, *zip(*b))) / 2


def correct_washer(m, C, sizes):
    """A copy of measure_washer's result with both circles corrected for the washer's thickness.

    The rims seen from above are on its top face, h above the paper; h is the
    standard's for the washer with the nearest outside diameter.
    """
    h = min((w for series in sizes["washers"].values() for w in series.values()),
            key=lambda w: abs(sum(w["d2"]) / 2 - m["d2"]))["h"]
    k = (C[2] - h) / C[2]
    return {**m, "d1": None if m["d1"] is None else m["d1"] * k, "d2": m["d2"] * k, "d1_raw": m["d1"], "d2_raw": m["d2"]}


def fit_nut(m, C, s):
    """A copy of measure_nut's result with the width across flats "s" of the nut that explains it best, and by how much not: "fit".

    A nut lying flat shows its hexagon on the paper and the one on top, which
    looks larger and is shifted away from the camera's foot; the outline is
    around both. Every width, height (thin nuts are half as high as others)
    and turn of such a nut is tried, the place comes from least squares.
    "fit" is the typical distance (RMS) in mm that is left. C is None if the
    camera's place is unknown; then the height is left out.
    """
    n = np.column_stack([np.cos(NUT_ANGLES), np.sin(NUT_ANGLES)])
    still = np.eye(len(n)) - n @ np.linalg.pinv(n)  # takes out what moving the nut would explain
    shift = 0 if C is None else n @ (np.array(m["centre"]) / s - C[:2])

    def off(widths, turns, high):
        # Distance of a hexagon's edge line from its centre, across the direction n: longest at its corners.
        a = (NUT_ANGLES - turns[:, None]) % (np.pi / 3) - np.pi / 6
        flat = widths[:, None, None] / 2 / np.cos(np.pi / 6) * np.cos(a)
        if C is not None:
            k = (C[2] / (C[2] - high * widths))[:, None, None]
            flat = np.maximum(flat, k * flat + (k - 1) * shift)
        return np.sqrt((((m["reach"] - flat) @ still) ** 2).mean(axis=2))
    best = np.inf, 0, 0, 0
    for high in NUT_HEIGHTS if C is not None else (0,):
        widths, turns = np.arange(5, 18, 0.25), np.radians(np.arange(0, 60, 4))
        for _ in range(2):
            e = off(widths, turns, high)
            i, j = np.unravel_index(e.argmin(), e.shape)
            best = min(best, (float(e[i, j]), float(widths[i]), high, float(turns[j])))
            widths, turns = widths[i] + np.arange(-5, 6) * 0.05, turns[j] + np.radians(np.arange(-4, 5))
    return {**m, "s": best[1], "h": best[1] * best[2], "fit": best[0]}


def correct_bolt(m, C, s, sizes):
    """A copy of measure_bolt's result with d and L corrected; the raw values stay as d_raw and L_raw.

    C is camera_centre(); s is px per mm of the rectified image.
    """
    (l1, l2, axis), Z = np.asarray(m["lines"], float) / s, C[2]
    a, b = axis[:2], axis[2:]
    u = (b - a) / np.linalg.norm(b - a)
    n = np.array([-u[1], u[0]])

    # In the plane through the camera across the axis, both crest lines are
    # tangents to the shank: the angle between them gives its radius.
    t1, t2 = (np.arctan(((q[:2] + q[2:]) / 2 - C[:2]) @ n / Z) for q in (l1, l2))
    half, middle = abs(t1 - t2) / 2, (t1 + t2) / 2
    r = m["d"] / 2
    for _ in range(30):
        R = head_radius(2 * r, sizes)
        r = (Z - (r + R) / 2) * np.sin(half) / np.cos(middle)

    # Along the axis, what shows of the head's underside and of the tip's end
    # face is the upper part of the rim if the camera is behind it, else the
    # lower part. The fractions are for where measure_bolt looks for them.
    xa, xb = (a - C[:2]) @ u, (b - C[:2]) @ u
    ha = R + 0.66 * R * np.sign(xa)
    hb = r + 0.8 * r * np.sign(xb)
    run = xb * (1 - hb / Z) - xa * (1 - ha / Z)
    return {**m, "d": float(2 * r), "L": float(np.hypot(run, R - r)), "d_raw": m["d"], "L_raw": m["L"]}
