"""Tell dark parts from their shadows on a light tray.

A shadow dims the paper, but black steel is darker still. For a part with a
dark core, everything clearly lighter than the core is shadow or paper: it
is cut from the mask, and edges that don't have the part on their dark side
are ignored. Light parts are left alone, because a grey part and a shadow
can have the same brightness.
"""

import cv2
import numpy as np

DARK = 0.38    # a part whose core is below this share of the paper's brightness is a dark part
STEP = 0.17    # how much lighter than the core a pixel can be and still belong to the part


def bounds(mask, k=16):
    """cv2.boundingRect(mask), looked for on every k-th line first: masks are as large as the tray, the parts small."""
    x, y, w, h = cv2.boundingRect(mask[::k, ::k].copy())
    if not w:
        return cv2.boundingRect(mask)
    x0, y0 = max((x - 2) * k, 0), max((y - 2) * k, 0)
    x, y, w, h = cv2.boundingRect(mask[y0:(y + h + 2) * k, x0:(x + w + 2) * k])
    return x + x0, y + y0, w, h


def level(gray, s):
    """Brightness of every pixel relative to the paper around it."""
    k = max(1, round(s))  # work at about 1 px per mm
    half = cv2.resize(gray, None, fx=2 / k, fy=2 / k, interpolation=cv2.INTER_AREA) if k > 1 else gray
    small = cv2.resize(cv2.GaussianBlur(half, (0, 0), 0.6), None, fx=0.5 if k > 1 else 1, fy=0.5 if k > 1 else 1,
                       interpolation=cv2.INTER_AREA)
    paper = cv2.morphologyEx(small, cv2.MORPH_CLOSE, np.ones((41, 41), np.uint8))
    paper = cv2.resize(cv2.GaussianBlur(paper, (0, 0), 5), gray.shape[::-1])
    return cv2.divide(gray, np.maximum(paper, 1), dtype=cv2.CV_32F)


def limit(lev, mask, s):
    """The level that separates a dark part from its shadow, or None if the part isn't dark.

    A dark part is also darker than what lies around it. A bright washer on a
    dark card isn't, though the card shows dark through its hole.
    """
    pad = round(4 * s)
    x, y, w, h = bounds(mask)
    box = np.s_[max(y - pad, 0):y + h + pad, max(x - pad, 0):x + w + pad]
    lev, m = lev[box], (mask[box] > 0).astype(np.uint8)
    v = lev[m > 0]
    core = np.percentile(v, 25)
    if core >= DARK:
        return None
    k = np.ones((3, 3), np.uint8)
    ring = cv2.dilate(m, k, iterations=round(3 * s)) & ~cv2.dilate(m, k, iterations=round(s))
    if ring.any() and np.median(lev[ring > 0]) < np.median(v) + 0.1:
        return None
    return float(core + STEP)


def blank(gray, mask, s, near=0.08):
    """True if the mask is as bright as what lies around it: paper with a pen mark or a stain, not a part."""
    pad = round(4 * s)
    x, y, w, h = bounds(mask)
    box = np.s_[max(y - pad, 0):y + h + pad, max(x - pad, 0):x + w + pad]
    g, m = gray[box], (mask[box] > 0).astype(np.uint8)
    k = np.ones((3, 3), np.uint8)
    ring = cv2.dilate(m, k, iterations=round(3 * s)) & ~cv2.dilate(m, k, iterations=round(s))
    return bool(ring.any()) and abs(np.median(g[m > 0]) / max(np.median(g[ring > 0]), 1) - 1) < near


def cut(lev, mask, t, s):
    """The dark part of a mask: its largest dark blob, with highlights filled in."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, round(0.5 * s)),) * 2)
    out = np.zeros(mask.shape, mask.dtype)
    x, y, w, h = bounds(mask)
    pad = 2 * round(s) + 2
    box = np.s_[max(y - pad, 0):y + h + pad, max(x - pad, 0):x + w + pad]
    dark = cv2.morphologyEx(((lev[box] < t) & (mask[box] > 0)).astype(np.uint8) * 255, cv2.MORPH_CLOSE, k)
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, k)
    cnts, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if cnts:
        part = np.zeros_like(dark)
        cv2.drawContours(part, [max(cnts, key=cv2.contourArea)], -1, 255, cv2.FILLED)
        out[box] = part
    return out


def separate(found, lev, s, near_mm=3, nested=0.6):
    """Cut shadows out of the masks: [(kind, mask, confidence, limit or None, suspect)].

    found is [(kind, mask, confidence)], strongest first. suspect marks a detection with
    no dark core that touches a dark part or has the paper's own brightness:
    most likely a shadow or a smudge. The caller decides, because it could be
    a bright washer lying against a black bolt.
    """
    out, light, small = [], [], []
    k = 8  # masks are compared at 1/k of the size: the same answer, much faster
    for kind, mask, conf in found:
        # A nut has bright faces and dark ones, so its darkest part is not the nut.
        t = None if kind == "nut" else limit(lev, mask, s)
        if t is None:
            light.append((kind, mask, conf))
            continue
        m = cut(lev, mask, t, s)
        q = m[::k, ::k] > 0
        n = q.sum()
        # A detection of a bolt's shadow often takes in part of the bolt.
        if n and not any((q & o).sum() > nested * n for o in small):
            small.append(q)
            out.append((kind, m, conf, t, False))
    if not out:
        return [(kind, mask, conf, None, False) for kind, mask, conf in light]
    r = 2 * round(near_mm * s / k) + 1
    around = cv2.dilate(np.logical_or.reduce(small).astype(np.uint8), np.ones((r, r), np.uint8)) > 0
    for kind, mask, conf in light:
        q = mask[::k, ::k] > 0
        out.append((kind, mask, conf, None, bool((around & q).any() or np.median(lev[::k, ::k][q]) > 0.97)))
    return out
