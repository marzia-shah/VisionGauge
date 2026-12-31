"""Draw the pipeline's results on the rectified tray, and flatten them for a CSV."""

import cv2
import numpy as np

from .counts import name as count_name
from .counts import total
from .shadow import bounds
from .sort import UNKNOWN, length_only, needs_reshoot

GREEN, RED, ORANGE, BLUE, PURPLE = (0, 160, 0), (0, 0, 220), (0, 140, 255), (200, 80, 0), (190, 0, 150)


def describe(p):
    m = p["measure"]
    if m is None:
        return ""
    if p["kind"] == "bolt":
        return f"d {m['d']:.2f}  L {m['L']:.1f}"
    if p["kind"] == "nut":
        return f"{m['s']:.1f} across flats"
    return f"{m['d1']:.2f} / {m['d2']:.2f}" if m["d1"] is not None else f"- / {m['d2']:.2f}"


def name(p):
    """A part's name for the live view: its size and kind, or what is known of a part without a size."""
    if p["size"]:
        return f"{p['size']} {p['kind']}"
    if p["flag"] == UNKNOWN:
        return UNKNOWN
    if needs_reshoot(p["flag"]) or p["measure"] is None:
        return "checking" if "enough frames" in p["flag"] else f"{p['kind']}? not sure"
    return f"{p['kind']}: no such size"


def millimetres(p):
    """What was measured, one line for each value, for the live view's labels. Empty while a part is still being checked."""
    m = p["measure"]
    if m is None or not p["size"] and needs_reshoot(p["flag"]):
        return []
    named = {"bolt": (("diameter", "d"), ("length", "L")), "washer": (("outside", "d2"), ("hole", "d1")),
             "nut": (("across flats", "s"),)}[p["kind"]]
    return [f"{word} {m[q]:.1f} mm" for word, q in named if m.get(q) is not None]


def _place(size, box, taken, shape):
    """Top left corner for a label of size (w, h) next to its part's box, where it covers the least of taken, a list of boxes.

    Boxes are (x, y, w, h). Above the part comes first, then below, right and left of it, then between these.
    """
    (w, h), (x, y, bw, bh), gap = size, box, 12
    middle = y + (bh - h) // 2
    spots = [(x, y - h - gap), (x + bw - w, y - h - gap), (x, y + bh + gap), (x + bw - w, y + bh + gap),
             (x + bw + gap, middle), (x - w - gap, middle)]
    spots += [(x + bw - w + i * (w - bw) // 4, b) for b in (y - h - gap, y + bh + gap) for i in (2, 1, 3, 5, -1)]
    spots += [(a, b) for a in (x + bw + gap, x - w - gap) for b in (y + bh - h, y, y - h // 2, y + bh - h // 2)]
    spots = [(max(0, min(a, shape[1] - w)), max(0, min(b, shape[0] - h))) for a, b in spots]

    def covered(spot):
        a, b = spot
        return sum(max(0, min(a + w, tx + tw) - max(a, tx)) * max(0, min(b + h, ty + th) - max(b, ty)) for tx, ty, tw, th in taken)
    best, least = spots[0], float("inf")
    for spot in spots:
        if (c := covered(spot)) < least:
            best, least = spot, c
        if least == 0:
            break
    return best


def _text(img, text, org, colour, scale=1.0):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), round(6 * scale), cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, colour, round(2 * scale), cv2.LINE_AA)


def annotate(top, parts, counted=None, brief=False, shrink=1, avoid=()):
    """The tray with each part's outline, box and label. counted (see counts.py) adds a strip of counts below it.

    brief is for the live view: large labels with the name, the size and the millimetres, kept clear
    of each other and of the parts, and no counts of 0.
    avoid is a list of (x, y, w, h) in the tray's picture that brief labels keep clear of too.
    shrink makes the drawing that many times smaller; brief labels shrink with it.
    """
    k = shrink
    out = top.copy() if k == 1 else cv2.resize(top, None, fx=1 / k, fy=1 / k, interpolation=cv2.INTER_AREA)
    big = 2 / k  # of the brief labels
    boxes = [(x // k - 8, y // k - 8, w // k + 16, h // k + 16) for x, y, w, h in (bounds(p["mask"]) for p in parts)]
    taken, labels = boxes + [tuple(v // k for v in b) for b in avoid], []
    for i, p in enumerate(parts, 1):
        if p["flag"] == UNKNOWN:
            colour = PURPLE
        elif needs_reshoot(p["flag"]):
            colour = ORANGE
        else:
            colour = GREEN if p["size"] and (not p["flag"] or length_only(p["flag"])) else RED
        x, y, w, h = bounds(p["mask"])
        inside = cv2.copyMakeBorder(p["mask"][y:y + h, x:x + w][::k, ::k], 1, 1, 1, 1, cv2.BORDER_CONSTANT)
        x, y, w, h = x // k, y // k, w // k, h // k
        cnts, _ = cv2.findContours(inside, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE, offset=(x - 1, y - 1))
        cv2.drawContours(out, cnts, -1, colour, 3)
        m = p["measure"] or {}
        for x0, y0, x1, y1 in m.get("lines", []):
            cv2.line(out, (round(x0 / k), round(y0 / k)), (round(x1 / k), round(y1 / k)), BLUE, 2)
        for cx, cy, r in m.get("circles", []):
            cv2.circle(out, (round(cx / k), round(cy / k)), round(r / k), BLUE, 2)

        cv2.rectangle(out, (x - 8, y - 8), (x + w + 7, y + h + 7), colour, 2)
        full = f"{i} {p['size'] or '?'} {p['kind']}" + (f" x{p['length']}" if p["length"] else "")
        if p.get("confidence") is not None:
            full += f"  detection {p['confidence']:.0%}"
        if brief:
            lines = [(name(p), 1.5 * big, round(46 * big))] + [(t, 1.15 * big, round(36 * big)) for t in millimetres(p)]
            wide = max(cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, s, round(2 * s))[0][0] for t, s, _ in lines)
            size = wide + round(8 * big), sum(h for *_, h in lines) + round(8 * big)
            x0, y0 = _place(size, boxes[i - 1], taken, out.shape)
            taken.append((x0, y0, *size))
            labels.append((lines, x0, y0, colour))
            continue
        lines = [t for t in (full, describe(p), p["flag"]) if t]
        first = max(y - 20 - 34 * (len(lines) - 1), 30)
        for j, text in enumerate(lines):
            width = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)[0][0]
            _text(out, text, (max(min(x, out.shape[1] - width - 10), 0), first + 34 * j), colour)
    for lines, x0, y0, colour in labels:  # last, so that no outline crosses them
        for text, scale, high in lines:
            y0 += high
            _text(out, text, (x0, y0), colour, scale)
    if counted:
        grow = big if brief else 1
        strip = np.full((round(90 * grow), *out.shape[1:]), 255, np.uint8)
        text = "   ".join(f"{count_name(k, s)}: {n}" for k, s, n in counted if n or not brief) + f"   total{' parts' * any(s == UNKNOWN for _, s, _ in counted)}: {total(counted)}"
        most = 2.2 * big if brief else 1.5
        scale = min(most, 1.5 * (out.shape[1] - 60) / cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.5, 3)[0][0])
        cv2.putText(strip, text, (30, round(60 * grow)), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), round(3 * grow), cv2.LINE_AA)
        out = np.vstack([out, strip])
    return out


def rows(photo, parts):
    out = []
    for i, p in enumerate(parts, 1):
        m = p["measure"] or {}

        def mm(q):
            return "" if m.get(q) is None else round(m[q], 3)

        out.append({"photo": photo, "part": i, "cell": p["cell"] or "", "kind": p["kind"],
                    "size": p["size"] or "", "length": p["length"] or "", "flag": p["flag"],
                    "detection_confidence": "" if p.get("confidence") is None else round(p["confidence"], 3),
                    "d_mm": mm("d"), "L_mm": mm("L"), "d1_mm": mm("d1"), "d2_mm": mm("d2"), "s_mm": mm("s"),
                    "x_mm": round(p["centre_mm"][0], 1), "y_mm": round(p["centre_mm"][1], 1)})
    return out


FIELDS = ["photo", "part", "cell", "kind", "size", "length", "flag", "detection_confidence",
          "d_mm", "L_mm", "d1_mm", "d2_mm", "s_mm", "x_mm", "y_mm"]
