"""Week 2 check on synthetic trays: measurement error for each kind of mask.

Every part's true size and outline are known, so the same measurement code
runs on masks from up to four sources:

  true    the exact outline
  rough   the outline drawn at the 640 px resolution YOLO predicts masks at,
          scaled back up and shifted by up to a pixel
  otsu    the classical baseline; parts it misses or mislabels are counted
  yolo    the trained model, with --model

on white paper and on a dark card, with lamp shadows. One simulated phone
(12 MP by default) is calibrated from checkerboard shots first.

    python tools/check_week2.py --trays 15 --boards 15 [--model models/best.pt]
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
from visiongauge.baseline import segment as otsu
from visiongauge.calibrate import calibrate, undistort
from visiongauge.measure import measure
from visiongauge.rectify import rectify, tray_homography
from visiongauge.synth import board_photo, load_sizes, random_camera, tray_photo
from visiongauge.tray import load_tray

QUANTITIES = {"bolt": ("d", "L"), "washer": ("d1", "d2")}
BACKGROUNDS = {"white paper": None, "dark card": 50}
MATCH_MM = 5


def outline_mask(part, shape, scale):
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [np.round(np.array(part["polygon_mm"][0]) * scale).astype(np.int32)], 255)
    return m


def rough_mask(part, shape, s, rng):
    k = 640 / shape[1]
    small = outline_mask(part, (round(shape[0] * k), 640), s * k)
    m = cv2.resize(small, shape[::-1], interpolation=cv2.INTER_LINEAR) > 127
    dy, dx = rng.integers(-1, 2, 2)
    return np.roll(m, (dy, dx), axis=(0, 1)).astype(np.uint8) * 255


def centroid(mask):
    mo = cv2.moments(mask, binaryImage=True)
    return np.array([mo["m10"], mo["m01"]]) / mo["m00"]


def match(found, centres, s):
    """Pair each found (kind, mask, confidence) with the nearest true part within MATCH_MM."""
    pairs, used = {}, set()
    for kind, mask, _ in found:
        d = np.linalg.norm(centres - centroid(mask), axis=1) / s
        j = int(d.argmin())
        if d[j] < MATCH_MM and j not in used:
            pairs[j] = (kind, mask)
            used.add(j)
    return pairs, len(found) - len(pairs)


def draw(top, results, s):
    out = top.copy()
    for kind, mask, r in results:
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, cnts, -1, (0, 200, 0), 2)
        if r is None:
            continue
        if kind == "bolt":
            for x0, y0, x1, y1 in r["lines"]:
                cv2.line(out, (round(x0), round(y0)), (round(x1), round(y1)), (0, 0, 255), 2)
            text = f"d {r['d']:.2f} L {r['L']:.1f}"
        else:
            for cx, cy, rr in r["circles"]:
                cv2.circle(out, (round(cx), round(cy)), round(rr), (0, 0, 255), 2)
            text = f"{r['d1']:.2f}/{r['d2']:.2f}" if r["d1"] else f"-/{r['d2']:.2f}"
        x, y, _, _ = cv2.boundingRect(cnts[0])
        cv2.putText(out, text, (x, max(y - 8, 20)), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 0, 0), 2, cv2.LINE_AA)
    return out


ap = argparse.ArgumentParser()
ap.add_argument("--trays", type=int, default=15)
ap.add_argument("--boards", type=int, default=15)
ap.add_argument("--size", type=int, nargs=2, default=(4000, 3000))
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--model")
ap.add_argument("--out", default=str(ROOT / "results" / "week2"))
args = ap.parse_args()

out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(args.seed)
tray, sizes = load_tray(), load_sizes()
s = tray["px_per_mm"]
size = tuple(args.size)
cam = random_camera(rng, size)
cal = calibrate((f"board{i}", board_photo(rng, cam, size=size)[0]) for i in range(args.boards))
print(f"calibrated from {len(cal['used'])} boards, rms {cal['rms']:.3f} px")

segmenters = {"otsu": lambda top: otsu(top, tray)}
if args.model:
    from visiongauge.segment import Segmenter
    segmenters["yolo"] = Segmenter(args.model, tray)

rows, extras, seconds = [], Counter(), defaultdict(list)
for bg, centre in BACKGROUNDS.items():
    for i in range(args.trays):
        img, truth = tray_photo(rng, tray, sizes, cam=cam, size=size, centre=centre)
        und = undistort(img, cal)
        H, _, _ = tray_homography(und, tray)
        top = rectify(und, H, tray)
        gray = cv2.cvtColor(top, cv2.COLOR_BGR2GRAY)
        parts = truth["parts"]
        true_masks = [outline_mask(p, gray.shape, s) for p in parts]
        centres = np.array([centroid(m) for m in true_masks])

        sources = {"true": {j: (p["kind"], m) for j, (p, m) in enumerate(zip(parts, true_masks))},
                   "rough": {j: (p["kind"], rough_mask(p, gray.shape, s, rng)) for j, p in enumerate(parts)}}
        for name, seg in segmenters.items():
            t0 = time.perf_counter()
            found = seg(top)
            seconds[name].append(time.perf_counter() - t0)
            sources[name], extra = match(found, centres, s)
            extras[bg, name] += extra

        for name, pairs in sources.items():
            drawn = []
            for j, p in enumerate(parts):
                base = {"background": bg, "tray": i, "source": name, "part": j, "kind": p["kind"],
                        "size": p["size"] or "odd"}
                if j not in pairs:
                    rows.append({**base, "status": "missed"})
                    continue
                kind, mask = pairs[j]
                if kind != p["kind"]:
                    rows.append({**base, "status": f"labelled {kind}"})
                    continue
                t0 = time.perf_counter()
                r = measure(gray, mask, kind, s)
                seconds["measure"].append(time.perf_counter() - t0)
                drawn.append((kind, mask, r))
                if r is None:
                    rows.append({**base, "status": "not measured"})
                    continue
                for q in QUANTITIES[kind]:
                    if r[q] is None:
                        rows.append({**base, "status": f"no {q}", "quantity": q})
                        continue
                    rows.append({**base, "status": "ok", "quantity": q, "true": round(p[q], 4),
                                 "measured": round(r[q], 4), "error": round(r[q] - p[q], 4)})
            if i == 0 and name in ("otsu", "yolo", "rough"):
                small = cv2.resize(draw(top, drawn, s), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
                cv2.imwrite(str(out / f"{bg.replace(' ', '_')}_{name}.jpg"), small)
        print(f"{bg} tray {i + 1}/{args.trays}")

fields = ["background", "tray", "source", "part", "kind", "size", "status", "quantity", "true", "measured", "error"]
with open(out / "measurements.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    w.writerows(rows)

summary = {"image_size": size, "trays_per_background": args.trays, "calibration_rms_px": cal["rms"],
           "seconds_per_tray": {k: round(float(np.mean(v)), 3) for k, v in seconds.items() if k != "measure"},
           "seconds_per_part_measured": round(float(np.mean(seconds["measure"])), 4), "results": {}}
if "yolo" in segmenters:
    seg = segmenters["yolo"]
    summary["yolo_filters"] = {"detections": seg.detections, "dropped": dict(seg.dropped)}
    print("YOLO detections", seg.detections, "dropped by filter", dict(seg.dropped))
print(f"\n| background | masks | parts | measured | missed | wrong kind | not measured | extra |"
      f" bolt d MAE | bolt L MAE | washer d1 MAE | washer d2 MAE | worst error |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for bg in BACKGROUNDS:
    for name in ["true", "rough", *segmenters]:
        r = [x for x in rows if x["background"] == bg and x["source"] == name]
        parts = {(x["tray"], x["part"]) for x in r}
        status = Counter(x["status"] for x in r if x["status"] != "ok" and not x["status"].startswith("no "))
        measured = {(x["tray"], x["part"]) for x in r if x["status"] == "ok"}
        errs = {q: np.array([x["error"] for x in r if x.get("quantity") == q and x["status"] == "ok"])
                for q in ("d", "L", "d1", "d2")}
        res = {"parts": len(parts), "measured": len(measured), "missed": status["missed"],
               "wrong_kind": sum(v for k, v in status.items() if k.startswith("labelled")),
               "not_measured": status["not measured"], "extra": extras[bg, name]}
        for q, e in errs.items():
            if len(e):
                res[q] = {"n": len(e), "mean": round(float(e.mean()), 3), "mae": round(float(np.abs(e).mean()), 3),
                          "max": round(float(np.abs(e).max()), 3)}
        summary["results"][f"{bg} / {name}"] = res
        worst = max((v["max"] for k, v in res.items() if isinstance(v, dict)), default=float("nan"))
        cells = [f"{res[q]['mae']:.3f}" if q in res else "-" for q in ("d", "L", "d1", "d2")]
        print(f"| {bg} | {name} | {res['parts']} | {res['measured']} | {res['missed']} | {res['wrong_kind']} |"
              f" {res['not_measured']} | {res['extra']} | " + " | ".join(cells) + f" | {worst:.3f} |")

(out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
