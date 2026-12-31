"""Week 1 check on synthetic photos: calibration, then rectification error in mm.

One synthetic "phone" takes checkerboard shots for calibration and tray shots
for rectification. For every tray shot a 5 mm grid of tray points is pushed
through the true camera into the photo and back through our pipeline; the
distance from where it lands to where it started is the rectification error.

    python tools/check_week1.py --trays 20 --boards 15
"""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from visiongauge import ROOT
from visiongauge.calibrate import calibrate, undistort
from visiongauge.geometry import apply_homography
from visiongauge.rectify import TrayNotFound, rectify, tray_homography
from visiongauge.synth import board_photo, load_sizes, project, random_camera, tray_photo
from visiongauge.tray import load_tray, marker_box

ap = argparse.ArgumentParser()
ap.add_argument("--trays", type=int, default=20)
ap.add_argument("--boards", type=int, default=15)
ap.add_argument("--max-tilt", type=float, default=20)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default=str(ROOT / "results" / "week1"))
args = ap.parse_args()

out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(args.seed)
tray, sizes = load_tray(), load_sizes()
cam = random_camera(rng)
K, dist = cam

cal = calibrate((f"board{i}", board_photo(rng, cam)[0]) for i in range(args.boards))
calib = {
    "boards_used": len(cal["used"]), "rms_px": cal["rms"],
    "fx_true": K[0, 0], "fx_est": cal["K"][0, 0], "fy_true": K[1, 1], "fy_est": cal["K"][1, 1],
    "cx_true": K[0, 2], "cx_est": cal["K"][0, 2], "cy_true": K[1, 2], "cy_est": cal["K"][1, 2],
    "k1_true": dist[0], "k1_est": cal["dist"][0], "k2_true": dist[1], "k2_est": cal["dist"][1],
}

x0, y0, x1, y1 = marker_box(tray)
gx, gy = np.meshgrid(np.arange(x0, x1 + 1e-9, 5), np.arange(y0, y1 + 1e-9, 5))
grid = np.stack([gx.ravel(), gy.ravel()], 1)
crit = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 30, 1e-6)

rows = []
for i in range(args.trays):
    img, truth = tray_photo(rng, tray, sizes, cam=cam, max_tilt=args.max_tilt)
    R, t = np.array(truth["R"]), np.array(truth["t"])
    tilt = np.degrees(np.arccos(np.clip(R[2, 2], -1, 1)))
    seen = project(grid, K, dist, R, t)
    ideal = cv2.undistortPoints(seen.reshape(-1, 1, 2), cal["K"], cal["dist"], P=cal["K"], criteria=crit).reshape(-1, 2)
    und = undistort(img, cal)

    found = {}
    for setup, image, pts, method in [("ours", und, ideal, "ours"),
                                      ("opencv", und, ideal, "opencv"),
                                      ("ours, no undistortion", img, seen, "ours")]:
        try:
            H, inliers, ids = tray_homography(image, tray, method)
        except TrayNotFound as e:
            rows.append({"image": i, "tilt_deg": round(tilt, 1), "setup": setup, "markers": str(e),
                         "inliers": "", "mean_mm": "", "max_mm": ""})
            continue
        found[setup] = apply_homography(H, pts)
        err = np.linalg.norm(found[setup] - grid, axis=1)
        rows.append({"image": i, "tilt_deg": round(tilt, 1), "setup": setup, "markers": len(ids),
                     "inliers": f"{inliers.sum()}/{len(inliers)}",
                     "mean_mm": round(err.mean(), 4), "max_mm": round(err.max(), 4)})
    if "ours" in found and "opencv" in found:
        gap = np.linalg.norm(found["ours"] - found["opencv"], axis=1).max()
        rows.append({"image": i, "tilt_deg": round(tilt, 1), "setup": "ours vs opencv", "markers": "",
                     "inliers": "", "mean_mm": "", "max_mm": round(gap, 4)})

    if i < 2 and "ours" in found:
        H, _, _ = tray_homography(und, tray)
        cv2.imwrite(str(out / f"synth{i}_photo.jpg"), img)
        cv2.imwrite(str(out / f"synth{i}_rectified.jpg"), rectify(und, H, tray))

with open(out / "rectification.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0])
    w.writeheader()
    w.writerows(rows)

summary = {"calibration": calib, "rectification": {}}
for setup in ["ours", "opencv", "ours, no undistortion", "ours vs opencv"]:
    r = [x for x in rows if x["setup"] == setup and x["max_mm"] != ""]
    summary["rectification"][setup] = {
        "images": len(r),
        "tray_not_found": sum(1 for x in rows if x["setup"] == setup and x["max_mm"] == ""),
        "mean_mm": None if setup == "ours vs opencv" else round(float(np.mean([x["mean_mm"] for x in r])), 4),
        "max_mm": round(float(np.max([x["max_mm"] for x in r])), 4)}
with open(out / "summary.json", "w") as f:
    json.dump(summary, f, indent=2, default=float)
print(json.dumps(summary, indent=2, default=float))
