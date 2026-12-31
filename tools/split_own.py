"""Split our hand-fixed tray photos into train, val and test, by photo.

    python tools/split_own.py data/own_fixed --zip

The input is a YOLOv8 segmentation export from Roboflow or CVAT, in any
folder layout: every image with a label file of the same name is used.
Each photo goes to one split, whole. The same physical part shows up in
many photos, so parts are shared between splits on purpose; the model must
learn parts it will see again, and what is held out is the photo (layout,
light, angle). Photos listed in evaluation_layout.csv all go to test, so
the caliper evaluation never scores a photo the model was tuned on.
"""

import argparse
import csv
import re
import shutil
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import yaml

from visiongauge import ROOT

IMAGE_TYPES = (".jpg", ".jpeg", ".png")


def stem(p):
    # Roboflow renames IMG_0001.jpg to IMG_0001_jpg.rf.<hash>.jpg
    return re.sub(r"_(jpe?g|png)\.rf\.[0-9a-f]+$", "", p.stem)


ap = argparse.ArgumentParser()
ap.add_argument("input")
ap.add_argument("--out", default=str(ROOT / "data" / "own_yolo"))
ap.add_argument("--layout", default=str(ROOT / "printables" / "evaluation_layout.csv"))
ap.add_argument("--val", type=float, default=0.15)
ap.add_argument("--test", type=float, default=0.15)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--zip", action="store_true")
args = ap.parse_args()

src = Path(args.input)
labels = {stem(p): p for p in src.rglob("*.txt") if "labels" in p.parts}
images = {stem(p): p for p in src.rglob("*") if p.suffix.lower() in IMAGE_TYPES and stem(p) in labels}
with open(args.layout, newline="") as f:
    held = {Path(r["photo"]).stem for r in csv.DictReader(f)}
names = yaml.safe_load(next(src.rglob("data.yaml")).read_text())["names"]

rest = sorted(s for s in images if s not in held)
rng = np.random.default_rng(args.seed)
rng.shuffle(rest)
n_val, n_test = round(args.val * len(rest)), round(args.test * len(rest))
split = {s: "test" for s in images if s in held}
split |= {s: "val" for s in rest[:n_val]} | {s: "test" for s in rest[n_val:n_val + n_test]}
split |= {s: "train" for s in rest[n_val + n_test:]}

out = Path(args.out)
if out.exists():
    shutil.rmtree(out)
counts = {k: Counter() for k in ("train", "val", "test")}
for s, k in split.items():
    for d in ("images", "labels"):
        (out / k / d).mkdir(parents=True, exist_ok=True)
    shutil.copy(images[s], out / k / "images" / f"{s}{images[s].suffix.lower()}")
    shutil.copy(labels[s], out / k / "labels" / f"{s}.txt")
    counts[k]["photos"] += 1
    for line in labels[s].read_text().splitlines():
        if line.strip():
            counts[k][names[int(line.split()[0])]] += 1
(out / "data.yaml").write_text(yaml.safe_dump({"train": "train/images", "val": "val/images", "test": "test/images",
                                               "names": names}, sort_keys=False))

print(f"{len(images)} labelled photos, {len(held & set(images))} of them evaluation photos (all in test)")
for k, c in counts.items():
    print(f"{k:5s} {dict(c)}")
if args.zip:
    z = out.with_suffix(".zip")
    with zipfile.ZipFile(z, "w", zipfile.ZIP_STORED) as f:
        for p in out.rglob("*"):
            if p.is_file():
                f.write(p, p.relative_to(out))
    print(f"wrote {z}, {z.stat().st_size / 1e6:.1f} MB")
