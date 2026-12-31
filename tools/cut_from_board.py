"""Cut washers and nuts out of photos where they lie on the printed checkerboard.

    python tools/cut_from_board.py photos/on_board --out data/cutouts

The board gives the scale, so every cut-out comes at the tray's 10 px per mm.
tools/make_tray_set.py --cutouts lays them out on tray photos for training.
Look through the cut-outs and delete bad ones before using them.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

from visiongauge import ROOT, calibrate
from visiongauge.capture import load_image
from visiongauge.cli import photos
from visiongauge.geometry import ransac_circle, ransac_homography

S, MARGIN = 10, 45  # px per mm; mm kept around the inner corners


def flatten(img):
    """Top-down view of the board at S px per mm, or None if the board isn't found."""
    k = min(1, 2000 / max(img.shape[:2]))  # the board is found faster, and more surely, in a smaller picture
    c = calibrate.find_corners(cv2.cvtColor(cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY))
    if c is None:
        return None
    c = c / k
    mm = calibrate.board_points()[:, :2] + MARGIN
    H, _ = ransac_homography(c, mm, 1.5)
    size = tuple(int(v) for v in (mm.max(axis=0) + MARGIN) * S)
    return cv2.warpPerspective(img, np.diag([S, S, 1.0]) @ H, size, flags=cv2.INTER_CUBIC)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("folder")
    ap.add_argument("--out", default=str(ROOT / "data" / "cutouts"))
    ap.add_argument("--model", default=str(ROOT / "models" / "best.pt"))
    args = ap.parse_args()
    from ultralytics import YOLO

    from visiongauge.segment import best_device
    model, out = YOLO(args.model), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for p in photos(args.folder):
        top = flatten(load_image(p))
        if top is None:
            print(f"{p.name}: checkerboard not found")
            continue
        r = model.predict(top, imgsz=1280, conf=0.4, retina_masks=True, verbose=False, device=best_device(), agnostic_nms=True)[0]
        kept = 0
        for i, (k, m) in enumerate(zip(r.boxes.cls.int().tolist(), r.masks.data.cpu().numpy() if r.masks else [])):
            kind, mask = r.names[k], (m > 0.5).astype(np.uint8)
            cnt = max(cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)
            hull = cv2.convexHull(cnt)  # washers and nuts are convex; dents are the squares showing through
            x, y, w, h = cv2.boundingRect(hull)
            if kind == "bolt" or min(w, h) < 6 * S or max(w, h) > 1.4 * min(w, h):
                continue
            alpha = np.zeros(mask.shape, np.uint8)
            # The model's mask can take in some of the white square around a washer.
            circle = ransac_circle(cnt.reshape(-1, 2).astype(float), 0.25 * S)[0] if kind == "washer" else None
            if circle is not None:
                cv2.circle(alpha, tuple(int(round(v)) for v in circle[0]), int(circle[1]), 255, -1)
            else:
                cv2.drawContours(alpha, [hull], -1, 255, -1)
            alpha = cv2.GaussianBlur(cv2.erode(alpha, np.ones((3, 3), np.uint8)), (0, 0), 1.5)
            box = np.s_[max(y - S, 0):y + h + S, max(x - S, 0):x + w + S]
            cv2.imwrite(str(out / f"{kind}_{p.stem}_{i}.png"), np.dstack([top[box], alpha[box]]))
            kept += 1
        print(f"{p.name}: {kept} cut-outs")


if __name__ == "__main__":
    main()
