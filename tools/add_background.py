"""Put things that are not parts onto a training set's trays, without a label, so that the model learns to leave them alone.

    python tools/add_background.py data/tray_set/train/images --objects data/objects --out data/tray_set_bg/train --number 500

--objects holds cut-outs as PNG files with transparency, named <what>_<id>.png:
pens are drawn, the rest came from COCO val2017 (scissors, cutlery, remotes,
phones ...), see docs/background_sources.csv. The pictures are
rectified trays, 297 mm wide, with YOLO polygon labels in labels/ next to
images/. Objects never cover a labelled part or more than a little of the page's edge.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

LENGTH = {"scissors": (80, 180), "knife": (90, 200), "fork": (90, 190), "spoon": (90, 180), "toothbrush": (90, 180),
          "remote": (60, 170), "cell-phone": (70, 150), "mouse": (60, 110), "keyboard": (120, 250)}  # mm


def pen(rng, s):
    """A drawn pen, marker, battery or small box as (BGR, alpha): a rounded bar in a few colours, lit from one side."""
    long, wide = (rng.uniform(80, 150), rng.uniform(6, 13)) if rng.random() < 0.6 else (rng.uniform(12, 60), rng.uniform(6, 26))
    h, w = max(int(wide * s), 6), max(int(long * s), 12)
    img = np.empty((h, w, 3), np.float32)
    cuts = np.sort(rng.uniform(0, 1, rng.integers(0, 4)))
    for a, b in zip([0, *cuts], [*cuts, 1]):
        dark = rng.random() < 0.6
        base = rng.uniform(15, 70) if dark else rng.uniform(120, 235)
        img[:, int(a * w):int(np.ceil(b * w))] = np.clip(base + rng.uniform(-1, 1, 3) * (12 if rng.random() < 0.6 else 70), 5, 245)
    across = np.linspace(-1, 1, h)
    img *= (1 - 0.45 * np.abs(across - rng.uniform(-0.5, 0.5)))[:, None, None]
    if rng.random() < 0.6:  # a gloss line along it
        img += (rng.uniform(20, 110) * np.exp(-((across - rng.uniform(-0.6, 0.6)) / 0.12) ** 2))[:, None, None]
    img += rng.normal(0, 3, img.shape)
    alpha = np.zeros((h, w), np.uint8)
    r = int(rng.uniform(0.05, 0.5) * h)
    cv2.rectangle(alpha, (r, 0), (w - 1 - r, h - 1), 255, -1)
    cv2.rectangle(alpha, (0, r), (w - 1, h - 1 - r), 255, -1)
    for c in ((r, r), (w - 1 - r, r), (r, h - 1 - r), (w - 1 - r, h - 1 - r)):
        cv2.circle(alpha, c, r, 255, -1)
    return np.clip(img, 0, 255).astype(np.uint8), alpha


def turned(img, alpha, k, angle):
    h, w = alpha.shape
    a = np.radians(angle)
    W, H = int(k * (abs(w * np.cos(a)) + abs(h * np.sin(a)))) + 4, int(k * (abs(w * np.sin(a)) + abs(h * np.cos(a)))) + 4
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, k)
    M[:, 2] += [W / 2 - w / 2, H / 2 - h / 2]
    if k < 0.7:  # blur first, or shrinking leaves jagged edges
        img, alpha = (cv2.GaussianBlur(v, (0, 0), 0.4 / k) for v in (img, alpha))
    return cv2.warpAffine(img, M, (W, H)), cv2.warpAffine(alpha, M, (W, H))


def add(img, taken, objects, rng, tries=25):
    """Paste one object into img where taken is 0, with a soft shadow. Returns True if it found room."""
    H, W = taken.shape
    s = W / 297
    drawn = not objects or rng.random() < 0.45
    if drawn:
        (crop, alpha), k = pen(rng, s), 1.0
    else:
        what, path = objects[rng.integers(len(objects))]
        q = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        crop, alpha = q[..., :3], q[..., 3]
        k = rng.uniform(*LENGTH.get(what, (25, 130))) * s / max(alpha.shape)
        crop = np.clip(crop * rng.uniform(0.7, 1.3), 0, 255).astype(np.uint8)
    for _ in range(tries):
        c, a = turned(crop, alpha, k, rng.uniform(0, 360))
        h, w = a.shape
        x, y = rng.integers(-w // 5, W - 4 * w // 5 + 1), rng.integers(-h // 5, H - 4 * h // 5 + 1)
        x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
        if x1 - x0 < 8 or y1 - y0 < 8:
            continue
        c, a = c[y0 - y:y1 - y, x0 - x:x1 - x], a[y0 - y:y1 - y, x0 - x:x1 - x]
        if (taken[y0:y1, x0:x1][a > 60] > 0).any():
            continue
        roi = img[y0:y1, x0:x1].astype(np.float32)
        off = rng.uniform(-1.5, 1.5, 2) * s
        shadow = cv2.GaussianBlur(cv2.warpAffine(a, np.float32([[1, 0, off[0]], [0, 1, off[1]]]), a.shape[::-1]), (0, 0), rng.uniform(0.4, 1.5) * s)
        roi *= (1 - rng.uniform(0.1, 0.45) * shadow.astype(np.float32) / 255)[..., None]
        t = a[..., None].astype(np.float32) / 255
        img[y0:y1, x0:x1] = roi * (1 - t) + c * t
        taken[y0:y1, x0:x1][cv2.dilate(a, np.ones((5, 5), np.uint8)) > 60] = 255
        return True
    return False


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("images")
    ap.add_argument("--objects", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--number", type=int, default=500)
    ap.add_argument("--part", choices=["train", "test"], default="train", help="every 5th object is kept for test")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng, out = np.random.default_rng(args.seed), Path(args.out)
    objects = [(p.name.rsplit("_", 1)[0], p) for i, p in enumerate(sorted(Path(args.objects).glob("*.png")))
               if (i % 5 == 0) == (args.part == "test")]
    for d in ("images", "labels"):
        (out / d).mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in Path(args.images).glob("*.jpg") if not p.name.startswith("pub_"))
    for i in range(args.number):
        p = files[rng.integers(len(files))] if args.number > len(files) else files[i]
        img, text = cv2.imread(str(p)), (p.parent.parent / "labels" / f"{p.stem}.txt").read_text()
        taken = np.zeros(img.shape[:2], np.uint8)
        for line in text.splitlines():
            q = np.array(line.split()[1:], float).reshape(-1, 2) * img.shape[1::-1]
            cv2.fillPoly(taken, [q.round().astype(np.int32)], 255)
        taken = cv2.dilate(taken, np.ones((7, 7), np.uint8))
        for _ in range(rng.integers(1, 5)):
            add(img, taken, objects, rng)
        cv2.imwrite(str(out / "images" / f"bg{args.seed}_{i:04d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 93])
        (out / "labels" / f"bg{args.seed}_{i:04d}.txt").write_text(text)
    print(f"{args.number} pictures in {out}, with {len(objects)} cut-outs to choose from")


if __name__ == "__main__":
    main()
