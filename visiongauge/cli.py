"""Measure and sort the parts in one tray photo or a folder of them.

    python -m visiongauge PHOTO_OR_FOLDER [--out results/run]

Writes <out>/<photo>_annotated.jpg for every photo, <out>/measurements.csv
with one row per part and <out>/counts.csv with the parts counted by size. Misfits have the reason in the flag column; parts
that couldn't be measured whole say "separate and re-shoot" there instead
of a size.
"""

import argparse
import csv
import sys
from pathlib import Path

import cv2
import yaml

from . import CONFIG, ROOT, calibrate, counts, objects
from .annotate import FIELDS, annotate, rows
from .capture import HEIF_TYPES, as_1x, focal_px, lens_problem, load_image, read_camera, uncropped
from .pipeline import Pipeline
from .rectify import TrayNotFound
from .sort import length_only, load_sizes, needs_reshoot
from .tray import load_tray

PHOTO_TYPES = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", *HEIF_TYPES)


def photos(path):
    p = Path(path)
    if p.is_dir():
        return sorted(q for q in p.iterdir() if q.suffix.lower() in PHOTO_TYPES)
    return [p]


def build(args, tray, sizes):
    cal = None
    if not args.no_undistort:
        if Path(args.calib).exists():
            cal = calibrate.load(args.calib)
        else:
            print(f"no calibration at {args.calib}; photos are not undistorted", file=sys.stderr)
    seg = None
    if args.seg == "yolo":
        from .segment import Segmenter
        seg = Segmenter(args.model, tray, imgsz=args.imgsz, conf=args.conf)
    corrections = {}
    if not args.no_corrections and Path(args.corrections).exists():
        corrections = yaml.safe_load(open(args.corrections)) or {}
    return Pipeline(tray, sizes, cal, seg, args.homography, corrections, height=not args.no_height,
                    shadows=not args.no_shadows)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="visiongauge", description=__doc__.split("\n\n")[0])
    ap.add_argument("input", help="a photo or a folder of photos")
    ap.add_argument("--out", default="results/run")
    ap.add_argument("--calib", default=str(ROOT / "calib" / "camera.npz"))
    ap.add_argument("--model", default=str(ROOT / "models" / "best.pt"))
    ap.add_argument("--seg", choices=["yolo", "otsu"], default="yolo")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--homography", choices=["ours", "opencv", "similarity"], default="ours")
    ap.add_argument("--corrections", default=str(CONFIG / "corrections.yaml"))
    ap.add_argument("--no-corrections", action="store_true")
    ap.add_argument("--no-undistort", action="store_true")
    ap.add_argument("--no-height", action="store_true",
                    help="don't correct for bolts lying above the paper; use it for synthetic photos, whose parts are flat")
    ap.add_argument("--no-shadows", action="store_true", help="don't remove the shadows of dark parts")
    ap.add_argument("--as-1x", action="store_true",
                    help="measure ultrawide photos as 1x ones: only for close-ups where the phone showed 1x and switched"
                         " lens by itself. Real 0.6x photos would get wrong sizes")
    args = ap.parse_args(argv)

    tray, sizes = load_tray(), load_sizes()
    pipe = build(args, tray, sizes)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    table, counted = [], []
    for p in photos(args.input):
        img = load_image(p)
        if img is None:
            print(f"{p.name}: can't read it")
            continue
        try:
            f35 = read_camera(p)["f35"]
            if args.as_1x and pipe.cal is None and as_1x(f35) != f35:
                print(f"{p.name}: ultrawide lens ({f35:g} mm), measured as 1x as you asked")
                f35 = as_1x(f35)
            problem = lens_problem(f35, img.shape, pipe.cal)
            if problem:
                raise ValueError(f"not measured: {problem}")
            if pipe.cal is None and not f35:
                print(f"{p.name}: no calibration and no lens data, so the lens can't be checked"
                      + (" and sizes are not corrected for height" if pipe.height else ""), file=sys.stderr)
            frame = uncropped(img.shape)
            if f35 and frame != img.shape[:2]:
                print(f"{p.name}: looks cropped, so the camera height is worked out for a whole 12 MP photo."
                      " Don't crop photos before measuring", file=sys.stderr)
            top, parts, t = pipe(img, focal_px(f35, frame) if f35 else None)
        except (TrayNotFound, ValueError) as e:
            print(f"{p.name}: {e}")
            table.append({"photo": p.name, "flag": str(e)})
            continue
        others = objects.find(top, [q["mask"] for q in parts], tray) if pipe.segmenter else []
        n = counts.count(parts + others, sizes)
        counted += counts.rows(p.name, n)
        cv2.imwrite(str(out / f"{p.stem}_annotated.jpg"), annotate(top, parts + others, n), [cv2.IMWRITE_JPEG_QUALITY, 90])
        table += rows(p.name, parts + others)
        reshoot = sum(needs_reshoot(q["flag"]) for q in parts)
        misfit = sum(bool(q["flag"]) and not length_only(q["flag"]) for q in parts) - reshoot
        print(f"{p.name}: {len(parts)} parts, {len(parts) - misfit - reshoot} sorted, {misfit} suspicious,"
              f" {reshoot} to separate and re-shoot, {len(others)} other objects, {sum(t.values()):.2f} s")
        print(counts.table(n))

    with open(out / "measurements.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(table)
    with open(out / "counts.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=counts.FIELDS)
        w.writeheader()
        w.writerows(counted)
    print(f"wrote {out / 'measurements.csv'} and {out / 'counts.csv'}")
    if pipe.segmenter is not None:
        seg = pipe.segmenter
        print(f"model detections {seg.detections}, removed by filter: {dict(seg.dropped)}")
