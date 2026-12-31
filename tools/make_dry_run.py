"""Make a synthetic stand-in for our real photo set, to try the real-photo tools on.

    python tools/make_dry_run.py --out data/dry_run

Writes, under --out:

  calib/camera.npz            calibration from synthetic checkerboard photos
  photos/evaluation/*.jpg     one part per cell, the same parts shuffled between photos
  photos/training/*.jpg       random layouts, some parts touching
  caliper_readings.csv        the parts' true sizes, standing in for caliper readings
  evaluation_layout.csv       which part is in which cell of which photo

Every number that comes out of this is about synthetic photos, not our parts.
"""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from visiongauge.calibrate import calibrate, save
from visiongauge.synth import board_photo, random_camera, random_part, tray_photo
from visiongauge.sort import load_sizes
from visiongauge.tray import load_tray

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="data/dry_run")
ap.add_argument("--parts", type=int, default=12)
ap.add_argument("--eval-photos", type=int, default=5)
ap.add_argument("--train-photos", type=int, default=6)
ap.add_argument("--size", type=int, nargs=2, default=(4000, 3000))
ap.add_argument("--seed", type=int, default=3)
args = ap.parse_args()

out = Path(args.out)
for d in ("calib", "photos/evaluation", "photos/training"):
    (out / d).mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(args.seed)
tray, sizes = load_tray(), load_sizes()
size = tuple(args.size)
cam = random_camera(rng, size)
save(out / "calib" / "camera.npz", calibrate((f"b{i}", board_photo(rng, cam, size=size)[0]) for i in range(15)))

parts = []
for i in range(args.parts):
    p = random_part(rng, sizes, p_odd=0.15)
    if p["kind"] == "bolt":
        p["L"] = float(rng.choice([10, 12, 16, 20, 25, 30]))  # longer bolts don't fit a 50 x 60 mm cell
    p["part_id"] = f"{p['kind'][0].upper()}{i + 1:02d}"
    parts.append(p)

with open(out / "caliper_readings.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["part_id", "kind", "nominal", "length_mm", "d_mm", "d1_mm", "d2_mm", "notes"])
    for p in parts:
        bolt = p["kind"] == "bolt"
        w.writerow([p["part_id"], p["kind"], p["size"] or "misfit", p["L"] if bolt else "",
                    round(p["d"], 3) if bolt else "", "" if bolt else round(p["d1"], 3),
                    "" if bolt else round(p["d2"], 3), "synthetic"])

layout = []
for i in range(args.eval_photos):
    order = [parts[j] for j in rng.permutation(len(parts))]
    img, truth = tray_photo(rng, tray, sizes, cam=cam, size=size, layout="cells", parts=order,
                            centre=50 if i % 2 else None)
    name = f"eval_{i + 1:02d}.jpg"
    cv2.imwrite(str(out / "photos" / "evaluation" / name), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    layout += [(name, p["cell"], p["part_id"]) for p in truth["parts"]]
with open(out / "evaluation_layout.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["photo", "cell", "part_id"])
    w.writerows(layout)

for i in range(args.train_photos):
    img, _ = tray_photo(rng, tray, sizes, cam=cam, size=size, layout="touching", shiny=0.3,
                        centre=50 if i % 2 else None)
    cv2.imwrite(str(out / "photos" / "training" / f"train_{i + 1:02d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
print(f"{len(parts)} parts, {len(layout)} placements in {args.eval_photos} evaluation photos, "
      f"{args.train_photos} training photos in {out}")
