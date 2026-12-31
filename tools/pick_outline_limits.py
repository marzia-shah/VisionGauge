"""Choose the outline limits in config/sizes.yaml from synthetic trays.

    python tools/evaluate.py --seed 2 --setups yolo --dump results/outline_calibration/outline_seed2.csv
    python tools/pick_outline_limits.py results/outline_calibration/outline_seed2.csv

Every measured part in the dump has its outline coverage (see measure.py)
and what the sorter did with it before any outline check. A limit flags a
part for re-shooting when its coverage is below it. The limits are chosen
to minimise

    wrong sorts + RESHOOT_COST * flagged parts

one check at a time, a few rounds over all checks, from 0 to 0.95 in steps
of 0.05. With RESHOOT_COST = 0.25 a limit is worth raising while it turns at
least one wrong sort into a flag for every three good sorts it gives up.
Whether a later part really lies on the part ("hidden") is printed as a
check of the result, not used to choose.

Use other trays (another --seed) to report the result.
"""

import argparse
import csv
from collections import Counter

import numpy as np

RESHOOT_COST = 0.25
CHECKS = [("bolt", "edges"), ("bolt", "head"), ("bolt", "tip"), ("washer", "outer"), ("washer", "hole")]
GRID = np.round(np.arange(0, 1.0, 0.05), 2)


def outcomes(rows, limits):
    out = []
    for r in rows:
        low = any(r[f"outline_{c}"] < limits[k, c] for k, c in CHECKS if k == r["kind"])
        out.append("flagged" if low and r["without"] != "flagged" else r["without"])
    return out


def cost(rows, limits):
    c = Counter(outcomes(rows, limits))
    return c["wrong"] + RESHOOT_COST * c["flagged"]


ap = argparse.ArgumentParser()
ap.add_argument("dump", nargs="+")
ap.add_argument("--setup", default="yolo")
args = ap.parse_args()

rows = []
for path in args.dump:
    with open(path, newline="") as f:
        rows += [r for r in csv.DictReader(f) if r["setup"] == args.setup]
for r in rows:
    for k, c in CHECKS:
        if r["kind"] == k:
            r[f"outline_{c}"] = float(r[f"outline_{c}"])
    r["hidden"] = r["hidden"] == "1"

print(f"{len(rows)} measured parts, {sum(r['hidden'] for r in rows)} of them partly under another part\n")
print("| check | parts | 5th percentile, free parts | median, free | median, hidden parts |")
print("|---|---|---|---|---|")
for k, c in CHECKS:
    free = [r[f"outline_{c}"] for r in rows if r["kind"] == k and not r["hidden"]]
    hid = [r[f"outline_{c}"] for r in rows if r["kind"] == k and r["hidden"]]
    print(f"| {k} {c} | {len(free) + len(hid)} | {np.percentile(free, 5):.2f} | {np.median(free):.2f} |"
          f" {np.median(hid) if hid else float('nan'):.2f} |")

limits = {kc: 0.0 for kc in CHECKS}
for _ in range(3):
    for kc in CHECKS:
        costs = [cost(rows, {**limits, kc: v}) for v in GRID]
        limits[kc] = float(GRID[int(np.argmin(costs))])  # argmin takes the lowest limit on a tie

print("\nlimits:", {f"{k}_{c}": v for (k, c), v in limits.items()})
for name, lim in (("no outline check", {kc: 0.0 for kc in CHECKS}), ("with these limits", limits)):
    res = outcomes(rows, lim)
    c = Counter(res)
    hidden_flagged = sum(o == "flagged" for o, r in zip(res, rows) if r["hidden"])
    free_flagged = sum(o == "flagged" for o, r in zip(res, rows) if not r["hidden"])
    print(f"{name}: correct {c['correct']}, wrong {c['wrong']}, flagged {c['flagged']}"
          f" (hidden parts flagged {hidden_flagged} of {sum(r['hidden'] for r in rows)},"
          f" free parts flagged {free_flagged} of {sum(not r['hidden'] for r in rows)})")
