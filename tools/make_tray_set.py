"""Build a fine-tuning set that looks like our tray, from real tray photos.

    python tools/make_tray_set.py --photos ../M5-Image ../M6-Image ../M8-Image --out data/tray_set

Real bolts are cut out of the photos with the current model's shadow-free
masks and laid out again, on the photos' own paper, next to drawn washers
(standard and wide ones, in zinc, steel, yellow zinc and black). A few things that are
not parts are drawn too, without a label: rubber bands, pen circles, coins.

The washers are drawn, not photographed. They teach the model what a washer
on white paper looks like, but only real washer photos can show how well it
does. Real ones, labelled by tools/prelabel.py, can be added to the set.

Writes images/ and labels/ for each split, and truth.json with the size and
place of every part.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from visiongauge import ROOT
from visiongauge.capture import ONE_X, focal_px, load_image
from visiongauge.cli import photos
from visiongauge.pipeline import Pipeline
from visiongauge.rectify import TrayNotFound
from visiongauge.sort import load_sizes
from visiongauge.tray import load_tray, tray_area

IDS = {"bolt": 0, "washer": 1, "nut": 2}


def disc(shape, c, r, soft=1.0):
    """Coverage 0..1 of a filled circle with an edge soft px wide."""
    y, x = np.ogrid[:shape[0], :shape[1]]
    return np.clip((r - np.hypot(x - c[0], y - c[1])) / soft + 0.5, 0, 1).astype(np.float32)


def shade(roi, cover, rng, s, height):
    """Darken the paper with a contact shadow of the shape in cover."""
    a = rng.uniform(0, 2 * np.pi)
    off = rng.uniform(0.2, 1.0) * height * s * np.array([np.cos(a), np.sin(a)])
    M = np.float32([[1, 0, off[0]], [0, 1, off[1]]])
    sh = cv2.warpAffine(cover, M, cover.shape[::-1])
    sh = cv2.GaussianBlur(sh, (0, 0), rng.uniform(0.2, 0.8) * s)
    return roi * (1 - rng.uniform(0.1, 0.5) * sh)[..., None]


def draw_washer(img, centre, d1, d2, rng, s, look=None):
    """Draw a flat washer with a brushed, unevenly lit face and bevelled rims; return its solid mask."""
    look = look or rng.choice(["zinc", "steel", "yellow", "black"], p=[0.4, 0.25, 0.1, 0.25])
    pad = int(d2 / 2 * s + 3 * s)
    x0, y0 = int(centre[0] * s) - pad, int(centre[1] * s) - pad
    roi = img[y0:y0 + 2 * pad, x0:x0 + 2 * pad].astype(np.float32)
    if roi.shape[:2] != (2 * pad, 2 * pad):
        return None
    c = (centre[0] * s - x0, centre[1] * s - y0)
    r1, r2 = d1 / 2 * s, d2 / 2 * s
    ring = disc(roi.shape, c, r2) * (1 - disc(roi.shape, c, r1))
    roi = shade(roi, ring, rng, s, 1.2)

    y, x = np.mgrid[:2 * pad, :2 * pad].astype(np.float32)
    ang, rad = np.arctan2(y - c[1], x - c[0]), np.hypot(x - c[0], y - c[1])
    light = rng.uniform(0, 2 * np.pi)
    base = {"zinc": rng.uniform(110, 215), "steel": rng.uniform(80, 170), "yellow": rng.uniform(110, 190),
            "black": rng.uniform(18, 60)}[look]
    gloss = rng.uniform(0.05, 0.45)
    # A turned or brushed face shows bright sectors facing the lamp, a flat stamped one a plain gradient.
    if rng.random() < 0.5:
        face = 1 + gloss * (2 * np.abs(np.cos(ang - light)) ** rng.uniform(1, 6) - 0.7)
    else:
        face = 1 + gloss * ((x - c[0]) * np.cos(light) + (y - c[1]) * np.sin(light)) / r2
    grain = cv2.GaussianBlur(rng.normal(0, 1, rad.shape).astype(np.float32), (0, 0), rng.uniform(0.6, 2.5))
    face = face + grain / (grain.std() + 1e-6) * rng.uniform(0.01, 0.07)
    # Rims: one side of each catches the light, the other is dark.
    bevel = rng.uniform(0.08, 0.3) * s
    side = np.cos(ang - light)
    rim = np.exp(-((rad - r2 + bevel) / bevel) ** 2) * side - np.exp(-((rad - r1 - bevel) / bevel) ** 2) * side
    face = base * (face + rng.uniform(0.1, 0.6) * rim) + (15 * rim if look == "black" else 0)
    tint = {"yellow": (0.62, 0.92, 1.05), "zinc": (1.03, 1.0, 0.97)}.get(look, (1, 1, 1))
    roi = roi * (1 - ring[..., None]) + np.clip(face, 0, 255)[..., None] * np.float32(tint) * ring[..., None]
    img[y0:y0 + 2 * pad, x0:x0 + 2 * pad] = np.clip(roi, 0, 255).astype(np.uint8)
    solid = np.zeros(img.shape[:2], np.uint8)
    cv2.circle(solid, (round(centre[0] * s), round(centre[1] * s)), round(r2), 255, -1)
    return solid


def draw_clutter(img, centre, rng, s):
    """A rubber band, a pen circle or a coin: round, but no washer."""
    c = (int(centre[0] * s), int(centre[1] * s))
    what = rng.integers(3)
    if what == 0:
        axes = (int(rng.uniform(8, 16) * s), int(rng.uniform(5, 14) * s))
        colour = [(60, 90, 190), (90, 170, 200), (50, 50, 50), (60, 140, 60)][rng.integers(4)]
        cv2.ellipse(img, c, axes, rng.uniform(0, 180), 0, 360, colour, int(rng.uniform(1.0, 2.0) * s), cv2.LINE_AA)
    elif what == 1:
        a = rng.uniform(0, 360)
        cv2.ellipse(img, c, (int(rng.uniform(4, 16) * s),) * 2, a, 0, rng.uniform(150, 360),
                    [(120, 60, 40), (50, 50, 50)][rng.integers(2)], max(2, int(0.4 * s)), cv2.LINE_AA)
    else:
        r, g = rng.uniform(8, 13) * s, rng.uniform(90, 170)
        cv2.circle(img, c, int(r), (0.7 * g, 0.9 * g, g), -1, cv2.LINE_AA)
        cv2.circle(img, c, int(0.9 * r), (0.6 * g, 0.75 * g, 0.85 * g), int(0.3 * s), cv2.LINE_AA)
        cv2.ellipse(img, c, (int(0.4 * r), int(0.55 * r)), rng.uniform(0, 180), 0, 360,
                    (0.8 * g, g, min(255, 1.15 * g)), -1, cv2.LINE_AA)


def cut_out(top, mask, s):
    """A bolt with a soft edge: (BGR crop, alpha), padded so that it can be turned."""
    x, y, w, h = cv2.boundingRect(mask)
    pad = int(s)
    y0, x0 = max(y - pad, 0), max(x - pad, 0)
    alpha = cv2.GaussianBlur(mask[y0:y + h + pad, x0:x + w + pad], (0, 0), 1.2).astype(np.float32) / 255
    return top[y0:y + h + pad, x0:x + w + pad].copy(), alpha


def paste(img, bolt, centre, angle, gain, rng, s):
    crop, alpha = bolt
    h, w = alpha.shape
    n = int(np.hypot(h, w)) + 2 * int(3 * s)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
    M[:, 2] += [n / 2 - w / 2, n / 2 - h / 2]
    a = cv2.warpAffine(alpha, M, (n, n))
    c = cv2.warpAffine(crop, M, (n, n), borderMode=cv2.BORDER_REPLICATE).astype(np.float32) * gain
    x0, y0 = int(centre[0] * s - n / 2), int(centre[1] * s - n / 2)
    if x0 < 0 or y0 < 0 or x0 + n > img.shape[1] or y0 + n > img.shape[0]:
        return None
    roi = shade(img[y0:y0 + n, x0:x0 + n].astype(np.float32), a, rng, s, 2.5)
    img[y0:y0 + n, x0:x0 + n] = np.clip(roi * (1 - a[..., None]) + c * a[..., None], 0, 255).astype(np.uint8)
    solid = np.zeros(img.shape[:2], np.uint8)
    solid[y0:y0 + n, x0:x0 + n] = (a > 0.5) * np.uint8(255)
    return solid


def empty_tray(top, masks, s):
    """The photo with its parts and their shadows painted over with the paper around them."""
    hole = cv2.dilate(np.maximum.reduce(masks), np.ones((int(5 * s),) * 2, np.uint8))
    k = 8
    small = cv2.resize(top, None, fx=1 / k, fy=1 / k, interpolation=cv2.INTER_AREA)
    fill = cv2.inpaint(small, cv2.resize(hole, small.shape[1::-1], interpolation=cv2.INTER_NEAREST), 5, cv2.INPAINT_TELEA)
    fill = cv2.resize(fill, top.shape[1::-1], interpolation=cv2.INTER_CUBIC).astype(np.float32)
    fill += np.random.default_rng(0).normal(0, 2, top.shape)
    a = cv2.GaussianBlur(hole, (0, 0), 0.8 * s).astype(np.float32)[..., None] / 255
    return np.clip(top * (1 - a) + fill * a, 0, 255).astype(np.uint8)


def phone_look(img, rng, width):
    """Shrink to the size the model works at, with the exposure, blur and noise of a photo or a video frame."""
    video = rng.random() < 0.4
    small = cv2.resize(img, None, fx=width / img.shape[1], fy=width / img.shape[1], interpolation=cv2.INTER_AREA)
    out = small.astype(np.float32) * rng.uniform(0.75, 1.2) * rng.uniform(0.93, 1.07, 3)
    out = cv2.GaussianBlur(out, (0, 0), rng.uniform(0.7, 1.4) if video else rng.uniform(0.2, 0.7))
    out += rng.normal(0, rng.uniform(1, 5), out.shape)
    ok, buf = cv2.imencode(".jpg", np.clip(out, 0, 255).astype(np.uint8),
                           [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(60, 95) if video else rng.integers(85, 96))])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def compose(blank, bolts, tray, sizes, rng, width=1280, cutouts=()):
    """One new layout: (small image, full-size image, [part dicts with mask, kind, size, centre])."""
    s = tray["px_per_mm"]
    img, area = blank.copy(), tray_area(tray)
    k = 8  # free space is tracked at 1/k of the size
    q = s / k
    free = cv2.erode(area[::k, ::k], np.ones((int(4 * q),) * 2, np.uint8))
    parts = []

    def spot(room):
        """A free place for something room mm across."""
        ys, xs = np.nonzero(cv2.distanceTransform(cv2.copyMakeBorder(free, 1, 1, 1, 1, cv2.BORDER_CONSTANT), cv2.DIST_L2, 5)
                            > room * q / 2)
        if not len(xs):
            return None
        i = rng.integers(len(xs))
        return np.array([xs[i] - 1, ys[i] - 1]) / q

    def taken(mask, gap):
        small = cv2.resize(mask, free.shape[::-1], interpolation=cv2.INTER_AREA)
        free[cv2.dilate(small, np.ones((max(1, round(2 * gap * q)),) * 2, np.uint8)) > 0] = 0

    def beside(alpha):
        """A place where a cut-out just touches a bolt that is there already, or None."""
        bolts_here = [p for p in parts if p["kind"] == "bolt"]
        if not bolts_here:
            return None
        b = bolts_here[rng.integers(len(bolts_here))]
        others = np.maximum.reduce([cv2.resize(p["mask"], free.shape[::-1], interpolation=cv2.INTER_AREA) for p in parts]) > 127
        r = np.sqrt((alpha > 0.5).sum() / np.pi) / k  # cut-outs are round, or nearly
        away = cv2.distanceTransform((~others).astype(np.uint8), cv2.DIST_L2, 5)
        way = rng.uniform(0, 2 * np.pi)
        for d in np.arange(0, 40 * q, 0.5):
            x, y = np.array(b["centre"]) * q + d * np.array([np.cos(way), np.sin(way)])
            if not (2 * r < x < free.shape[1] - 2 * r and 2 * r < y < free.shape[0] - 2 * r) or not area[int(y) * k, int(x) * k]:
                return None
            if away[int(y), int(x)] >= r + 0.5:
                return np.array([x, y]) / q
        return None

    for _ in range(rng.integers(0, 3)):
        if rng.random() < 0.4 and (c := spot(34)) is not None:
            draw_clutter(img, c, rng, s)
            m = np.zeros(img.shape[:2], np.uint8)
            cv2.circle(m, tuple(int(v * s) for v in c), int(17 * s), 255, -1)
            taken(m, 1)
    paper = np.median(blank[area > 0])
    for _ in range(rng.integers(0, 8)):
        crop, alpha, size, brightness = bolts[rng.integers(len(bolts))]
        if (c := spot(max(alpha.shape) / s + 2)) is None:
            continue
        m = paste(img, (crop, alpha), c, rng.uniform(0, 360), np.clip(paper / brightness, 0.6, 1.6), rng, s)
        if m is not None:
            parts.append({"kind": "bolt", "size": size, "mask": m, "centre": c.tolist()})
            taken(m, rng.choice([0.5, 3]))
    for _ in range(rng.integers(1, 11)):
        # Mostly small washers, which are the hard ones, but every series now and then.
        series = sizes["washers"][["normal", "normal", "large", "extra_large"][rng.integers(4)]]
        size = str(rng.choice(list(series)))
        w = series[size]
        d1, d2 = rng.uniform(*w["d1"]), rng.uniform(*w["d2"])
        if (c := spot(d2 + 0.5)) is None:
            continue
        m = draw_washer(img, c, d1, d2, rng, s)
        if m is not None:
            parts.append({"kind": "washer", "size": size, "mask": m, "centre": c.tolist(), "d1": d1, "d2": d2})
            taken(m, rng.choice([0.3, 3]))
    for _ in range(rng.integers(0, 7) if cutouts else 0):
        kind, crop, alpha = cutouts[rng.integers(len(cutouts))]
        angle = rng.uniform(0, 360)
        c = beside(alpha) if kind != "bolt" and rng.random() < 0.3 else None
        if c is None and (c := spot(max(alpha.shape) / s + 1)) is None:
            continue
        m = paste(img, (crop, alpha), c, angle, np.clip(paper / 215, 0.5, 1.15), rng, s)
        if m is not None:
            parts.append({"kind": kind, "size": None, "mask": m, "centre": c.tolist()})
            taken(m, rng.choice([0.5, 3]))
    return phone_look(img, rng, width), img, parts


def load_cutouts(folder):
    """[(kind, BGR crop, alpha)] from tools/cut_from_board.py or cut_from_public.py."""
    out = []
    for p in sorted(Path(folder).glob("*.png")):
        q = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        out.append((p.name.split("_")[0], q[..., :3], q[..., 3].astype(np.float32) / 255))
    return out


def label(parts, shape):
    lines = []
    for p in parts:
        cnts, _ = cv2.findContours(p["mask"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        q = cv2.approxPolyDP(max(cnts, key=cv2.contourArea), 1.5, True).reshape(-1, 2) / [shape[1], shape[0]]
        lines.append(f"{IDS[p['kind']]} " + " ".join(f"{v:.5f}" for v in q.ravel()))
    return "\n".join(lines) + "\n" if lines else ""


def harvest(folder, pipe, limit):
    """Up to limit (blank trays, bolts, [(name, top, real parts)]) from the photos in a folder, using sure and whole detections only."""
    blanks, bolts, real = [], [], []
    files = photos(folder)
    for p in files[::max(1, len(files) // limit)]:
        if len(real) == limit:
            break
        try:
            img = load_image(p)
            top, parts, _ = pipe(img, focal_px(ONE_X, img.shape))
        except (TrayNotFound, ValueError):
            continue
        if not parts:
            continue
        paper = np.median(top[tray_area(pipe.tray) > 0])
        blanks.append(empty_tray(top, [q["mask"] for q in parts], pipe.tray["px_per_mm"]))
        real.append((p.stem, top, parts))
        bolts += [(*cut_out(top, q["mask"], pipe.tray["px_per_mm"]), q["size"], paper)
                  for q in parts if q["kind"] == "bolt" and q["size"] and q["length"]]
        print(f"{folder}/{p.name}: {len(parts)} parts", flush=True)
    return blanks, bolts, real


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--photos", nargs="+", required=True, help="folders of real tray photos")
    ap.add_argument("--out", default=str(ROOT / "data" / "tray_set"))
    ap.add_argument("--split", default="train")
    ap.add_argument("--number", type=int, default=300, help="new layouts to make")
    ap.add_argument("--limit", type=int, default=12, help="photos to take the bolts and paper from, per folder")
    ap.add_argument("--no-real", action="store_true", help="leave the photos themselves out of the set")
    ap.add_argument("--cutouts", nargs="+", default=[],
                    help="folders from tools/cut_from_board.py and cut_from_public.py: real parts to lay out too, as often from each")
    ap.add_argument("--empty", help="folder of photos of the empty sheet: used as paper, and as pictures with nothing in them")
    ap.add_argument("--full", action="store_true", help="also keep full-size images, to measure on")
    ap.add_argument("--model", default=str(ROOT / "models" / "best.pt"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from visiongauge.segment import Segmenter
    tray, sizes = load_tray(), load_sizes()
    pipe = Pipeline(tray, sizes, None, Segmenter(args.model, tray), height=True)
    rng = np.random.default_rng(args.seed)
    out = Path(args.out)
    for d in ("images", "labels", *(["full"] if args.full else [])):
        (out / args.split / d).mkdir(parents=True, exist_ok=True)

    blanks, bolts, truth = [], [], {}
    sets = [load_cutouts(f) for f in args.cutouts]
    cutouts = [c for s in sets for c in s * max(1, round(max(map(len, sets)) / max(len(s), 1)))]
    for folder in args.photos:
        b, k, real = harvest(folder, pipe, args.limit)
        blanks, bolts = blanks + b, bolts + k
        for name, top, parts in [] if args.no_real else real:
            cv2.imwrite(str(out / args.split / "images" / f"real_{name}.jpg"),
                        cv2.resize(top, (1280, round(1280 * top.shape[0] / top.shape[1])), interpolation=cv2.INTER_AREA))
            (out / args.split / "labels" / f"real_{name}.txt").write_text(label(parts, top.shape))
    for p in photos(args.empty) if args.empty else []:
        top, _, _ = pipe(load_image(p))
        blanks += [top] * 3  # clean paper is better than paper with its parts painted over
        cv2.imwrite(str(out / args.split / "images" / f"empty_{p.stem}.jpg"),
                    cv2.resize(top, (1280, round(1280 * top.shape[0] / top.shape[1])), interpolation=cv2.INTER_AREA))
        (out / args.split / "labels" / f"empty_{p.stem}.txt").write_text("")
    for i in range(args.number):
        small, full, parts = compose(blanks[rng.integers(len(blanks))], bolts, tray, sizes, rng, cutouts=cutouts)
        name = f"made_{args.seed}_{i:04d}"
        cv2.imwrite(str(out / args.split / "images" / f"{name}.jpg"), small, [cv2.IMWRITE_JPEG_QUALITY, 94])
        if args.full:
            cv2.imwrite(str(out / args.split / "full" / f"{name}.jpg"), full, [cv2.IMWRITE_JPEG_QUALITY, 95])
        (out / args.split / "labels" / f"{name}.txt").write_text(label(parts, full.shape))
        truth[name] = [{k: v for k, v in p.items() if k != "mask"} for p in parts]
    (out / args.split / f"truth_{args.seed}.json").write_text(json.dumps(truth))
    print(f"{args.number} layouts from {len(blanks)} trays and {len(bolts)} bolt cut-outs in {out / args.split}")


if __name__ == "__main__":
    main()
