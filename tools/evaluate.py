"""Evaluate the full pipeline on synthetic trays with known sizes.

Each synthetic photo goes through the same Pipeline the command-line tool
uses, in several setups:

  yolo                  the full system
  otsu                  the classical baseline instead of the network
  yolo, no undistort    ablation: skip lens undistortion
  yolo, one scale       ablation: one rotation and px-per-mm scale for the
                        whole tray instead of the homography

on these scenes, on white paper and on a dark card, with lamp shadows:

  apart                 parts 3 mm apart
  touching, shiny       most parts touch another; half have highlights
                        brighter than the paper
  overlapping, shiny    most parts lie 1 to 2 mm onto another; half shiny

The ablations run on "apart" only. Each true part is matched to the
detection nearest its centre (within 5 mm, measured with the true camera)
and gets one outcome:

  correct   right kind, size and nominal length; or an off-size part rejected
            as a misfit
  wrong     anything else the sorter commits to: a wrong kind, size or
            length, or a good part rejected
  flagged   "separate and re-shoot"
  missed    no detection

Outcomes are counted with the outline check in config/sizes.yaml and
without it. One detection covering two or more true parts counts as merged.
--dump writes every measured part's outline coverage and whether a later
part really lies on it, for tools/pick_outline_limits.py.

    python tools/evaluate.py --trays 8 --model models/best.pt
"""

import argparse
import csv
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from visiongauge import ROOT
from visiongauge.annotate import annotate
from visiongauge.calibrate import calibrate
from visiongauge.geometry import apply_homography
from visiongauge.pipeline import Pipeline
from visiongauge.segment import Segmenter
from visiongauge.sort import classify, load_sizes, needs_reshoot
from visiongauge.synth import board_photo, random_camera, tray_photo
from visiongauge.tray import load_tray

BACKGROUNDS = {"white paper": None, "dark card": 50}
SCENES = {"apart": ("apart", 0.0), "touching, shiny": ("touching", 0.5), "overlapping, shiny": ("overlapping", 0.5)}
QUANTITIES = {"bolt": ("d", "L"), "washer": ("d1", "d2")}
MATCH_MM = 5


def true_mask(part, shape, s):
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [np.round(np.array(part["polygon_mm"][0]) * s).astype(np.int32)], 255)
    return m > 0


def true_mm(pipe, found, truth):
    """Where each detection really is on the tray, in mm.

    A setup's own mm can be off by several mm (the one-scale ablation on a
    tilted tray), so detections are mapped back to the photo with the
    setup's matrix and then onto the tray with the true camera.
    """
    if not found:
        return np.zeros((0, 2))
    px = apply_homography(np.linalg.inv(pipe.H), np.array([f["centre_mm"] for f in found]))
    K, dist = np.array(truth["K"]), np.array(truth["dist"])
    if pipe.cal is None:
        px = cv2.undistortPoints(px.reshape(-1, 1, 2).astype(np.float32), K, dist, P=K).reshape(-1, 2)
    return apply_homography(np.linalg.inv(np.array(truth["H_img_from_mm"])), px)


def outcome(part, kind, size, length, flag):
    if kind != part["kind"]:
        return "wrong"
    if needs_reshoot(flag):
        return "flagged"
    if part["size"] is None:
        return "correct" if size is None else "wrong"
    if size == part["size"] and not flag and (kind != "bolt" or length == part["L"]):
        return "correct"
    return "wrong"


def score(parts, found, where, shape, s, plain):
    """Per-true-part results, merged detections and extra detections. where is true_mm()."""
    masks = [true_mask(p, shape, s) for p in parts]
    later = np.zeros(shape, bool)
    hidden = [False] * len(parts)
    for j in range(len(parts) - 1, -1, -1):
        hidden[j] = (masks[j] & later).sum() > 0.5 * s * s  # more than 0.5 mm2 under a part drawn later
        later |= masks[j]
    centres = np.array([p["centre"] for p in parts])
    merged = sum(sum(((f["mask"] > 0) & m).sum() > 0.5 * m.sum() for m in masks) >= 2 for f in found)
    taken, out = set(), []
    for j, p in enumerate(parts):
        d = [np.linalg.norm(where[i] - centres[j]) if i not in taken else np.inf for i in range(len(found))]
        i = int(np.argmin(d)) if d else -1
        if i < 0 or d[i] > MATCH_MM:
            out.append({"part": p, "hidden": hidden[j], "with": "missed", "without": "missed"})
            continue
        taken.add(i)
        f = found[i]
        out.append({"part": p, "hidden": hidden[j], "found": f,
                    "with": outcome(p, f["kind"], f["size"], f["length"], f["flag"]),
                    "without": outcome(p, f["kind"], *classify(f["kind"], f["measure"], plain))})
    return out, merged, len(found) - len(taken)


def summarise(results, merged, extra, seconds):
    res = {"parts": len(results), "merged": merged, "extra": extra, "seconds_per_photo": round(float(np.mean(seconds)), 2)}
    for check in ("with", "without"):
        c = Counter(r[check] for r in results)
        res[check] = {k: c[k] for k in ("correct", "wrong", "flagged", "missed")}
    errs = defaultdict(list)
    for r in results:
        m = r.get("found", {}).get("measure")
        if m and r["found"]["kind"] == r["part"]["kind"]:
            for q in QUANTITIES[r["part"]["kind"]]:
                if m.get(q) is not None:
                    errs[q].append(abs(m[q] - r["part"][q]))
    for q in ("d", "L", "d1", "d2"):
        if errs[q]:
            res[f"{q}_mae"] = round(float(np.mean(errs[q])), 3)
            res[f"{q}_max"] = round(float(np.max(errs[q])), 3)
    return res


def dump_rows(bg, scene, name, results):
    for r in results:
        m = r.get("found", {}).get("measure")
        if m and r["found"]["kind"] == r["part"]["kind"]:
            yield {"background": bg, "scene": scene, "setup": name, "kind": r["part"]["kind"],
                   "size": r["part"]["size"] or "off", "hidden": int(r["hidden"]), "without": r["without"],
                   **{f"outline_{k}": v for k, v in m["outline"].items()}}


ap = argparse.ArgumentParser()
ap.add_argument("--trays", type=int, default=8)
ap.add_argument("--boards", type=int, default=15)
ap.add_argument("--size", type=int, nargs=2, default=(4000, 3000))
ap.add_argument("--model", default=str(ROOT / "models" / "best.pt"))
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--out", default=str(ROOT / "results" / "week3"))
ap.add_argument("--setups", nargs="+", help="run only these setups, e.g. --setups yolo")
ap.add_argument("--dump", help="CSV of every measured part's outline coverage")
args = ap.parse_args()

out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(args.seed)
tray, sizes = load_tray(), load_sizes()
plain = {k: v for k, v in sizes.items() if k != "outline"}
s = tray["px_per_mm"]
size = tuple(args.size)
cam = random_camera(rng, size)
cal = calibrate((f"board{i}", board_photo(rng, cam, size=size)[0]) for i in range(args.boards))
seg = Segmenter(args.model, tray)
setups = {
    "yolo": Pipeline(tray, sizes, cal, seg),
    "otsu": Pipeline(tray, sizes, cal, None),
    "yolo, no undistort": Pipeline(tray, sizes, None, seg),
    "yolo, one scale": Pipeline(tray, sizes, cal, seg, homography="similarity"),
}

acc = defaultdict(lambda: {"results": [], "merged": 0, "extra": 0, "seconds": []})
for bg, centre in BACKGROUNDS.items():
    for scene, (layout, shiny) in SCENES.items():
        names = list(setups) if scene == "apart" else ["yolo", "otsu"]
        names = [n for n in names if not args.setups or n in args.setups]
        for i in range(args.trays):
            img, truth = tray_photo(rng, tray, sizes, cam=cam, size=size, centre=centre,
                                    layout=layout, shiny=shiny, n_parts=(6, 11))
            for name in names:
                t0 = time.perf_counter()
                top, found, _ = setups[name](img)
                sec = time.perf_counter() - t0
                where = true_mm(setups[name], found, truth)
                results, merged, extra = score(truth["parts"], found, where, top.shape[:2], s, plain)
                a = acc[bg, scene, name]
                a["results"] += results
                a["merged"] += merged
                a["extra"] += extra
                a["seconds"].append(sec)
                if i == 0 and name in ("yolo", "otsu"):
                    small = cv2.resize(annotate(top, found), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
                    cv2.imwrite(str(out / f"{bg}_{scene}_{name}.jpg".replace(" ", "_").replace(",", "")), small)
            print(f"{bg} / {scene}: tray {i + 1}/{args.trays}", flush=True)

table = {f"{bg} | {scene} | {name}": summarise(a["results"], a["merged"], a["extra"], a["seconds"])
         for (bg, scene, name), a in acc.items()}
report = {"image_size": size, "seed": args.seed, "trays_per_scene": args.trays, "calibration_rms_px": cal["rms"],
          "outline_limits": sizes.get("outline", {}), "model_detections": seg.detections,
          "removed_by_filter": dict(seg.dropped), "results": table}
(out / "evaluation.json").write_text(json.dumps(report, indent=2, default=float))
if args.dump:
    rows = [row for (bg, scene, name), a in acc.items() for row in dump_rows(bg, scene, name, a["results"])]
    with open(args.dump, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} parts to {args.dump}")

print("\n| background | scene | setup | parts | correct | wrong | flagged | missed |"
      " without check: correct | wrong | flagged | merged | bolt d MAE | bolt L MAE | hole MAE | outer MAE | s/photo |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for key, r in table.items():
    bg, scene, name = key.split(" | ")
    w, wo = r["with"], r["without"]
    cells = [f"{r[q]:.3f}" if q in r else "-" for q in ("d_mae", "L_mae", "d1_mae", "d2_mae")]
    print(f"| {bg} | {scene} | {name} | {r['parts']} | {w['correct']} | {w['wrong']} | {w['flagged']} | {w['missed']} |"
          f" {wo['correct']} | {wo['wrong']} | {wo['flagged']} | {r['merged']} | " + " | ".join(cells)
          + f" | {r['seconds_per_photo']} |")
print("\nmodel detections", seg.detections, "removed by filter", dict(seg.dropped))
