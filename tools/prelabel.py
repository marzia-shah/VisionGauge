"""Pre-label our own tray photos with the current model, for fixing by hand.

    python tools/prelabel.py photos/training --out data/own_prelabel

Each photo is undistorted and rectified exactly as the pipeline does it, so
the model is later fine-tuned on the same top-down view it sees at run time.
Writes a YOLO segmentation dataset (images/, labels/, data.yaml) that
Roboflow or CVAT can import, plus previews/ with the masks drawn, so wrong
or missing masks are quick to spot. Fix the masks, export as YOLOv8
segmentation, and split the export with tools/split_own.py.
"""

import argparse
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import yaml

from visiongauge import ROOT, calibrate
from visiongauge.capture import load_image
from visiongauge.cli import photos
from visiongauge.rectify import TrayNotFound, rectify, tray_homography
from visiongauge.segment import Segmenter
from visiongauge.tray import load_tray

COLOURS = {"bolt": (0, 160, 0), "washer": (200, 80, 0), "nut": (0, 140, 220)}


def polygon(mask, tolerance_px):
    """Outline of the mask's largest blob, simplified and normalised to 0..1."""
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = cv2.approxPolyDP(max(cnts, key=cv2.contourArea), tolerance_px, True).reshape(-1, 2)
    h, w = mask.shape
    return c / [w, h]


ap = argparse.ArgumentParser()
ap.add_argument("input", help="folder of tray photos")
ap.add_argument("--out", default=str(ROOT / "data" / "own_prelabel"))
ap.add_argument("--calib", default=str(ROOT / "calib" / "camera.npz"))
ap.add_argument("--model", default=str(ROOT / "models" / "best.pt"))
ap.add_argument("--max-side", type=int, default=1600, help="long side of the saved images in px")
args = ap.parse_args()

tray = load_tray()
cal = calibrate.load(args.calib) if Path(args.calib).exists() else None  # a phone photo works without, a little less exactly
seg = Segmenter(args.model, tray)
names = seg.model.names
ids = {v: k for k, v in names.items()}
out = Path(args.out)
for d in ("images", "labels", "previews"):
    (out / d).mkdir(parents=True, exist_ok=True)

counts, failed, done = Counter(), [], 0
for p in photos(args.input):
    img = load_image(p)
    if img is None:
        failed.append(f"{p.name}: can't read it")
        continue
    try:
        if cal is not None:
            img = calibrate.undistort(img, cal)
        H, _, _ = tray_homography(img, tray)
    except (TrayNotFound, ValueError) as e:
        failed.append(f"{p.name}: {e}")
        continue
    top = rectify(img, H, tray)
    found = seg(top)
    scale = args.max_side / max(top.shape[:2])
    small = cv2.resize(top, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(out / "images" / f"{p.stem}.jpg"), small, [cv2.IMWRITE_JPEG_QUALITY, 92])
    lines, preview = [], small.copy()
    for kind, mask, _ in found:
        poly = polygon(mask, tolerance_px=0.15 * tray["px_per_mm"])
        lines.append(f"{ids[kind]} " + " ".join(f"{v:.5f}" for v in poly.ravel()))
        pts = np.round(poly * [small.shape[1], small.shape[0]]).astype(np.int32)
        cv2.polylines(preview, [pts], True, COLOURS.get(kind, (0, 0, 220)), 2)
        counts[kind] += 1
    (out / "labels" / f"{p.stem}.txt").write_text("\n".join(lines) + "\n" if lines else "")
    cv2.imwrite(str(out / "previews" / f"{p.stem}.jpg"), preview, [cv2.IMWRITE_JPEG_QUALITY, 80])
    done += 1
    print(f"{p.name}: {len(found)} parts", flush=True)

(out / "data.yaml").write_text(yaml.safe_dump({"path": ".", "train": "images", "val": "images",
                                               "names": dict(names)}, sort_keys=False))
print(f"\n{sum(counts.values())} masks ({dict(counts)}) in {done} photos")
print(f"model detections {seg.detections}, removed by filter: {dict(seg.dropped)}")
for f in failed:
    print("skipped", f)
