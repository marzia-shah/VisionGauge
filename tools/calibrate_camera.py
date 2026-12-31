"""Calibrate the phone from checkerboard photos.

    python tools/calibrate_camera.py calib/images --out calib/camera.npz
"""

import argparse
from pathlib import Path

from visiongauge.calibrate import PATTERN, SQUARE, calibrate, save
from visiongauge.capture import load_image

ap = argparse.ArgumentParser()
ap.add_argument("folder")
ap.add_argument("--out", default="calib/camera.npz")
ap.add_argument("--square", type=float, default=SQUARE, help="measured square size in mm")
ap.add_argument("--pattern", type=int, nargs=2, default=PATTERN, metavar=("COLS", "ROWS"))
args = ap.parse_args()

paths = sorted(p for p in Path(args.folder).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".heic", ".heif"))
cal = calibrate(((p.name, load_image(p)) for p in paths), tuple(args.pattern), args.square)
Path(args.out).parent.mkdir(parents=True, exist_ok=True)
save(args.out, cal)

print(f"board found in {len(cal['used'])} of {len(paths)} photos")
print(f"rms reprojection error {cal['rms']:.3f} px")
print("K =\n", cal["K"].round(2))
print("dist (k1 k2 p1 p2 k3) =", cal["dist"].round(5))
print(f"saved {args.out}")
