"""Compare the pipeline's measurements with caliper readings of the same parts.

A part is usually photographed several times, in different cells. Offsets
are fitted per quantity as the median of measured minus caliper; the median
because one photo with a partial mask can be off by several mm and would
drag a mean. Their effect is judged by leaving one part out at a time: every
photo of that part is corrected with an offset fitted on the other parts
only. A part's own readings never help correct it.
"""

import csv
from collections import defaultdict

import numpy as np

from .sort import classify, needs_reshoot

QUANTITIES = {"bolt": ("d", "L"), "washer": ("d1", "d2")}
CALIPER_COLUMN = {"d": "d_mm", "L": "length_mm", "d1": "d1_mm", "d2": "d2_mm"}


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _num(v):
    return float(v) if v not in ("", None) else None


def match(measured, layout, calipers):
    """One record per (photo, cell) in the layout: the caliper part and what the pipeline found there."""
    parts = {r["part_id"]: r for r in calipers}
    by_cell = defaultdict(list)
    for r in measured:
        if r.get("cell"):
            by_cell[r["photo"], int(r["cell"])].append(r)
    photos = {r["photo"] for r in measured}
    out = []
    for r in layout:
        part = parts[r["part_id"]]
        key = (r["photo"], int(r["cell"]))
        found = [f for f in by_cell[key] if f["kind"] == part["kind"]]
        if r["photo"] not in photos:
            status = "photo failed"
        elif not by_cell[key]:
            status = "missed"
        elif not found:
            status = "wrong kind"
        elif needs_reshoot(found[0]["flag"]):
            status = "re-shoot"
        else:
            status = "found"
        out.append({"photo": r["photo"], "cell": key[1], "part": part, "status": status,
                    "found": found[0] if found else None, "in_cell": len(by_cell[key])})
    return out


def errors(records):
    """{(kind, q): (array of measured minus caliper, array of part ids)} over found parts with both values.

    Parts flagged for a re-shoot are left out: their outline was incomplete.
    """
    acc = defaultdict(lambda: ([], []))
    for r in records:
        if r["status"] != "found":
            continue
        kind = r["part"]["kind"]
        for q in QUANTITIES[kind]:
            got, true = _num(r["found"][f"{q}_mm"]), _num(r["part"][CALIPER_COLUMN[q]])
            if got is not None and true is not None:
                acc[kind, q][0].append(got - true)
                acc[kind, q][1].append(r["part"]["part_id"])
    return {k: (np.array(e), np.array(p)) for k, (e, p) in acc.items()}


def leave_one_part_out(err, part_ids):
    """Each reading corrected by the median error of the other parts' readings."""
    out = np.empty_like(err)
    for p in np.unique(part_ids):
        held = part_ids == p
        out[held] = err[held] - np.median(err[~held])
    return out


def offsets(errs, min_parts=2):
    """Offset per quantity, fitted on every part. Keys match Pipeline's corrections."""
    return {f"{kind}_{q}": round(float(np.median(e)), 3)
            for (kind, q), (e, p) in errs.items() if len(np.unique(p)) >= min_parts}


def true_sort(part, sizes):
    """What the part should sort as: (size or None, nominal length or None)."""
    if part["nominal"] not in sizes["bolts"]:
        return None, None
    if part["kind"] == "bolt":
        return part["nominal"], min(sizes["lengths"], key=lambda v: abs(v - float(part["length_mm"])))
    return part["nominal"], None


def outcome(r, sizes, shift=None):
    """correct, wrong, flagged or missed, with each quantity first lowered by shift[(kind, q)].

    A misfit rejected as one is correct; a good part rejected is wrong.
    """
    if r["status"] == "re-shoot":
        return "flagged"
    if r["status"] in ("missed", "photo failed"):
        return "missed"
    if r["status"] == "wrong kind":
        return "wrong"
    kind = r["part"]["kind"]
    m = {q: _num(r["found"][f"{q}_mm"]) for q in QUANTITIES[kind]}
    for q in QUANTITIES[kind]:
        if shift and m[q] is not None:
            m[q] -= shift.get((kind, q), 0.0)
    size, length, flag = classify(kind, None if None in m.values() else m, sizes)
    if needs_reshoot(flag):
        return "flagged"
    want_size, want_length = true_sort(r["part"], sizes)
    if want_size is None:
        return "correct" if size is None else "wrong"
    right = size == want_size and not flag and (kind != "bolt" or length == want_length)
    return "correct" if right else "wrong"


def loo_shifts(records, errs):
    """For each part, the offsets fitted on all the other parts."""
    out = {}
    for pid in {r["part"]["part_id"] for r in records}:
        out[pid] = {k: float(np.median(e[p != pid])) for k, (e, p) in errs.items() if (p != pid).any()}
    return out
