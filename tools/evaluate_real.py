"""Score the pipeline on the evaluation photos against caliper readings.

First run the pipeline on the evaluation photos without corrections:

    python -m visiongauge photos/evaluation --out results/evaluation --no-corrections

then

    python tools/evaluate_real.py results/evaluation/measurements.csv --write-corrections

Prints the error per quantity before correction and after a leave-one-part-out
correction (see visiongauge/caliper.py), sorting accuracy both ways, and
writes config/corrections.yaml with offsets fitted on all parts, which the
command-line tool then applies to new photos.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import yaml

from visiongauge import CONFIG, ROOT
from visiongauge.caliper import errors, leave_one_part_out, loo_shifts, match, offsets, outcome, read_csv
from visiongauge.sort import load_sizes

ap = argparse.ArgumentParser()
ap.add_argument("measurements", help="measurements.csv written by python -m visiongauge")
ap.add_argument("--layout", default=str(ROOT / "printables" / "evaluation_layout.csv"))
ap.add_argument("--calipers", default=str(ROOT / "printables" / "caliper_readings.csv"))
ap.add_argument("--write-corrections", action="store_true")
ap.add_argument("--corrections", default=str(CONFIG / "corrections.yaml"))
args = ap.parse_args()

sizes = load_sizes()
records = match(read_csv(args.measurements), read_csv(args.layout), read_csv(args.calipers))
errs = errors(records)
status = Counter(r["status"] for r in records)
n_parts = len({r["part"]["part_id"] for r in records})
n_photos = len({r["photo"] for r in records})
print(f"{len(records)} placements of {n_parts} parts in {n_photos} photos: {dict(status)}")
print(f"cells with more than one detection: {sum(r['in_cell'] > 1 for r in records)}\n")

report = {"placements": len(records), "parts": n_parts, "photos": n_photos, "status": dict(status), "quantities": {}}
print("| quantity | readings | parts | median error | MAE raw | max raw | MAE leave-one-part-out | median abs | max |")
print("|---|---|---|---|---|---|---|---|---|")
for (kind, q), (e, p) in sorted(errs.items()):
    row = {"readings": len(e), "parts": len(np.unique(p)), "median": float(np.median(e)),
           "mae_raw": float(np.abs(e).mean()), "max_raw": float(np.abs(e).max())}
    if row["parts"] >= 2:
        c = leave_one_part_out(e, p)
        row |= {"mae_loo": float(np.abs(c).mean()), "median_abs_loo": float(np.median(np.abs(c))),
                "max_loo": float(np.abs(c).max())}
    report["quantities"][f"{kind}_{q}"] = row
    loo = (f"{row['mae_loo']:.3f} | {row['median_abs_loo']:.3f} | {row['max_loo']:.3f}" if "mae_loo" in row
           else "- | - | -")
    print(f"| {kind} {q} | {row['readings']} | {row['parts']} | {row['median']:+.3f} | {row['mae_raw']:.3f} |"
          f" {row['max_raw']:.3f} | {loo} |")

shifts = loo_shifts(records, errs)
print()
for name, shift in (("as measured", lambda r: None), ("leave-one-part-out", lambda r: shifts[r["part"]["part_id"]])):
    c = Counter(outcome(r, sizes, shift(r)) for r in records)
    report[f"sorting {name}"] = {k: c[k] for k in ("correct", "wrong", "flagged", "missed")}
    print(f"{name}: correct {c['correct']}, wrong {c['wrong']}, flagged for re-shoot {c['flagged']},"
          f" missed {c['missed']} of {len(records)}")

fitted = offsets(errs)
report["offsets_all_parts"] = fitted
print(f"offsets fitted on all {n_parts} parts: {fitted}")
if args.write_corrections:
    with open(args.corrections, "w") as f:
        f.write(f"# Subtracted from measurements before sorting. Median of measured minus caliper over\n"
                f"# {n_parts} parts in {n_photos} photos, written by tools/evaluate_real.py.\n")
        yaml.safe_dump(fitted, f)
    print(f"wrote {args.corrections}")
out = Path(args.measurements).with_name("caliper_report.json")
out.write_text(json.dumps(report, indent=2))
print(f"wrote {out}")
