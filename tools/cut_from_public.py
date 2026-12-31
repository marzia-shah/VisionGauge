"""Cut bolts, washers and nuts out of the public web photos, along their labels.

    python tools/cut_from_public.py data/yolo/train --out data/web_cutouts

These are the photos listed under "Training data" in the README (CC BY 4.0).
Their scale is unknown, so every part gets a random size from the range of real
ones. tools/make_tray_set.py --cutouts lays them out on our own paper, which
teaches the model many more kinds of parts than we have. Keep the cut-outs of the train and
test photos apart.
"""

import argparse
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from prepare_dataset import CLASSES, _hole, local_background, poly_mask

from visiongauge import ROOT

S = 10  # px per mm, as on the rectified tray
LONGEST = {"bolt": (16, 50), "washer": (10, 24), "nut": (8.5, 16)}  # mm
SMALLEST, STRETCH = 60, 2.5  # px across in the web photo, and how much it may be enlarged


def cut_outs(img, polys, rng):
    """Yield (kind, BGR crop with alpha) for every whole part that is large enough."""
    h, w = img.shape[:2]
    masks = [(CLASSES[c], poly_mask(xy, w, h)) for c, xy in polys]
    objects = np.maximum.reduce([m for _, m in masks])
    if (objects == 0).mean() < 0.1:
        return
    bg = local_background(img, cv2.dilate(objects, np.ones((7, 7), np.uint8)))
    diff = np.linalg.norm(img.astype(np.float32) - bg, axis=2)
    like_bg = (diff < max(20.0, 3 * float(np.median(diff[objects == 0])))).astype(np.uint8)
    for i, (kind, m) in enumerate(masks):
        x, y, a, b = cv2.boundingRect(m)
        k = rng.uniform(*LONGEST[kind]) * S / max(a, b, 1)
        if max(a, b) < SMALLEST or k > STRETCH or x < 2 or y < 2 or x + a > w - 2 or y + b > h - 2:
            continue
        if any(((m > 0) & (n > 0)).any() for j, (_, n) in enumerate(masks) if j != i):
            continue  # another part lies on it
        alpha = cv2.erode(m, np.ones((3, 3), np.uint8))
        if kind != "bolt":
            hole = _hole(m, like_bg)
            if hole is None:
                continue  # its hole would show the photo's own background
            cv2.ellipse(alpha, hole, 0, cv2.FILLED)
        box = np.s_[max(y - 3, 0):y + b + 3, max(x - 3, 0):x + a + 3]
        q = cv2.resize(np.dstack([img[box], alpha[box]]), None, fx=k, fy=k,
                       interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
        q = cv2.copyMakeBorder(q, S, S, S, S, cv2.BORDER_REPLICATE)
        q[..., 3] = cv2.GaussianBlur(q[..., 3], (0, 0), 1.2)
        yield kind, q


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("folder", help="a split of the YOLO set, with images and labels")
    ap.add_argument("--out", default=str(ROOT / "data" / "web_cutouts"))
    ap.add_argument("--number", type=int, default=400, help="of each kind, at most")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng, out, n = np.random.default_rng(args.seed), Path(args.out), Counter()
    out.mkdir(parents=True, exist_ok=True)
    files = [p for p in sorted((Path(args.folder) / "images").iterdir()) if "paper" not in p.name]  # those are copies
    for i in rng.permutation(len(files)):
        if len(n) == len(CLASSES) and min(n.values()) >= args.number:
            break
        lines = (Path(args.folder) / "labels" / f"{files[i].stem}.txt").read_text().splitlines()
        rows = [np.array(v.split(), float) for v in lines if v.strip()]
        if not rows or all(n[CLASSES[int(r[0])]] >= args.number for r in rows):
            continue
        for kind, q in cut_outs(cv2.imread(str(files[i])), [(int(r[0]), r[1:].reshape(-1, 2)) for r in rows], rng):
            if n[kind] < args.number:
                cv2.imwrite(str(out / f"{kind}_{n[kind]:04d}.png"), q)
                n[kind] += 1
    print(dict(n))


if __name__ == "__main__":
    main()
