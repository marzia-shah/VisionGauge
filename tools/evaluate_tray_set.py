"""Score a model on trays from make_tray_set.py --full, where every part's place and size is known.

    python tools/evaluate_tray_set.py data/tray_set/test --model models/best.pt

Runs the whole pipeline on the full-size trays. A part is found when a
detection of the same kind lies within 4 mm of it. Washer sizes and
diameters are checked too; the washers are drawn, so this says nothing about
glare or wear on real ones. Bolts are cut from real photos without their
height above the paper, so only finding them is scored.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from visiongauge import ROOT
from visiongauge.pipeline import Pipeline
from visiongauge.segment import Segmenter
from visiongauge.sort import load_sizes, needs_reshoot
from visiongauge.tray import load_tray


def score(folder, model, limit=None, device=None):
    tray, sizes = load_tray(), load_sizes()
    pipe = Pipeline(tray, sizes, None, Segmenter(model, tray, device=device))
    truth = {k: v for f in Path(folder).glob("truth_*.json") for k, v in json.loads(f.read_text()).items()}
    n, err, wrong, seconds = Counter(), {"d1": [], "d2": []}, [], []
    for name in sorted(truth)[:limit]:
        _, parts, t = pipe(cv2.imread(str(Path(folder) / "full" / f"{name}.jpg")))
        seconds.append(sum(t.values()))
        free = list(parts)
        for q in truth[name]:
            n[q["kind"], "all"] += 1
            near = [p for p in free if p["kind"] == q["kind"] and np.linalg.norm(p["centre_mm"] - q["centre"]) < 4]
            if not near:
                n[q["kind"], "missed"] += 1
                wrong.append(f"{name}: missed {q['size'] or 'real'} {q['kind']} at {np.round(q['centre'])}")
                continue
            p = near[0]
            free = [f for f in free if f is not p]
            if q["kind"] == "washer" and q["size"]:  # cut-outs of real washers have no known size
                what = "right" if p["size"] == q["size"] else "wrong size" if p["size"] else \
                    "uncertain" if needs_reshoot(p["flag"]) else "suspicious"
                n["washer", what] += 1
                if what != "right":
                    wrong.append(f"{name}: {q['size']} washer at {np.round(q['centre'])} {what} {p['size'] or ''} {p['flag']}")
                for d in err:
                    if p["measure"] and p["measure"].get(d):
                        err[d].append(abs(p["measure"][d] - q[d]))
        for p in free:
            n[p["kind"], "extra"] += 1
            wrong.append(f"{name}: extra {p['kind']} at {np.round(p['centre_mm'])} {p['confidence']:.2f}")
    return n, {k: float(np.mean(v)) if v else None for k, v in err.items()}, wrong, 1 / np.median(seconds)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("folder")
    ap.add_argument("--model", default=str(ROOT / "models" / "best.pt"))
    ap.add_argument("--limit", type=int)
    ap.add_argument("--device", help="cpu, mps or cuda; the fastest by default")
    args = ap.parse_args()
    n, mae, wrong, fps = score(args.folder, args.model, args.limit, args.device)
    print("\n".join(wrong))
    for kind in ("bolt", "washer", "nut"):
        print(kind, {k: v for (g, k), v in sorted(n.items()) if g == kind})
    print("washer MAE in mm", {k: v and round(v, 3) for k, v in mae.items()}, f"  {fps:.2f} photos per second")
