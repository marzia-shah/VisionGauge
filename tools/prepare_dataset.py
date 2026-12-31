"""Merge the Roboflow exports in data/raw into one YOLO-seg dataset.

    python tools/prepare_dataset.py [--paper 0.5] [--seed 0] [--zip]

Classes become bolt, washer, nut. Splitting: Roboflow names an augmented copy
after its source photo ("IMG_12_jpg.rf.<hash>.jpg"), and copies made before
upload hide under other names ("bolt_0028_aug_1", "bolt_0028_aug_2"), as do
consecutive video frames. Images are grouped by source name and by the
similarity of small thumbnails, and a whole group goes to one split. Val and
test keep one image per group; train keeps every copy. With --paper, some
train groups also get a copy with the dark background replaced by light
paper, closer to our white tray.
"""

import argparse
import json
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "yolo"
CLASSES = ["bolt", "washer", "nut"]
SPLITS = {"train": 0.8, "val": 0.1, "test": 0.1}

BOLT = ["alloy_socket_cap_bolt", "carbon_socket_cap_bolt", "cross_countersunk_tapping_screw",
        "cross_pan_head_machine_screw", "hex_bolt", "socket_pan_head_bolt", "step_bolt"]
REMAP = {
    "factory_seg": {**{n: "bolt" for n in BOLT}, "washer": "washer", "spring washer": "washer", "nut": "nut"},
    "seagrass": {"bolt": "bolt", "washer": "washer", "nut": "nut"},
    "nuts_and_bolts": {"Bolt": "bolt", "washer": "washer", "Nut": "nut"},
}
# Thumbnail correlation at which two differently named images count as one
# photo. Perceptual hashes failed here: noise on the flat dark backgrounds
# flips their bits. At 0.95 the merges are near-identical frames, *_aug_N
# uploads (0.999) and some photos taken the same way, such as two washers
# centred in frame. Those land in one split, which is the safe direction.
SIMILAR = 0.95


def read_names(ds_dir):
    with open(ds_dir / "data.yaml") as f:
        names = yaml.safe_load(f)["names"]
    return names if isinstance(names, list) else [names[k] for k in sorted(names)]


def read_labels(path, names, remap):
    """Return (polygons as (class, Nx2 normalised)), number of box-only lines)."""
    polys, boxes = [], 0
    if not path.exists():
        return polys, boxes
    for line in path.read_text().split("\n"):
        v = line.split()
        if not v:
            continue
        xy = np.array(v[1:], float).reshape(-1, 2)
        if len(xy) < 3:
            boxes += 1
            continue
        polys.append((CLASSES.index(remap[names[int(v[0])]]), xy))
    return polys, boxes


def thumbs(img):
    """Unit-length 32x32 thumbnails under all 8 flips and quarter turns."""
    g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (32, 32), interpolation=cv2.INTER_AREA)
    g = g.astype(np.float32)
    g -= cv2.GaussianBlur(g, (0, 0), 4)  # drop the background's lighting
    out = []
    for k in range(4):
        r = np.rot90(g, k)
        for f in (r, r[:, ::-1]):
            v = f.ravel() - f.mean()
            out.append(v / (np.linalg.norm(v) + 1e-6))
    return np.array(out)


def find(parent, i):
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


def group_images(items):
    """Union images that share a source name or look like the same photo."""
    parent = list(range(len(items)))

    def union(a, b):
        parent[find(parent, a)] = find(parent, b)

    by_stem = {}
    for i, it in enumerate(items):
        key = (it["ds"], it["stem"])
        if key in by_stem:
            union(i, by_stem[key])
        by_stem[key] = i

    T = np.stack([it["thumbs"] for it in items])
    ds = np.array([it["ds"] for it in items])
    for i in range(len(items)):
        js = np.nonzero(ds == ds[i])[0]
        js = js[js > i]
        for j in js[(T[js] @ T[i, 0]).max(axis=1) >= SIMILAR]:
            union(i, j)
    return [find(parent, i) for i in range(len(items))]


def collect():
    items, dropped = [], Counter()
    for ds in REMAP:
        d = RAW / ds
        names = read_names(d)
        for split in ("train", "valid", "test"):
            for img_path in sorted((d / split / "images").glob("*")):
                polys, boxes = read_labels(d / split / "labels" / (img_path.stem + ".txt"), names, REMAP[ds])
                if boxes:
                    dropped[ds] += 1
                    continue
                stem = re.sub(r"_aug_\d+", "", img_path.name.split(".rf.")[0])
                items.append({"ds": ds, "split": split, "path": img_path, "polys": polys,
                              "stem": stem, "thumbs": thumbs(cv2.imread(str(img_path)))})
    return items, dropped


def assign_splits(items, groups, rng):
    by_ds = defaultdict(list)
    for g in sorted(set(groups)):
        by_ds[items[groups.index(g)]["ds"]].append(g)
    split_of = {}
    for ds, gs in by_ds.items():
        gs = list(rng.permutation(gs))
        n_test = max(1, round(len(gs) * SPLITS["test"]))
        n_val = max(1, round(len(gs) * SPLITS["val"]))
        for g in gs[:n_test]:
            split_of[g] = "test"
        for g in gs[n_test:n_test + n_val]:
            split_of[g] = "val"
        for g in gs[n_test + n_val:]:
            split_of[g] = "train"
    return split_of


def poly_mask(xy, w, h):
    m = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m, [np.round(xy * [w, h]).astype(np.int32)], 255)
    return m


def local_background(img, objects):
    """Background colour at every pixel, filled in smoothly under the parts."""
    keep = (objects == 0).astype(np.float32)
    s = max(img.shape[:2]) / 30
    num = cv2.GaussianBlur(img.astype(np.float32) * keep[..., None], (0, 0), s)
    den = cv2.GaussianBlur(keep, (0, 0), s)[..., None]
    return num / np.maximum(den, 1e-3)


def find_holes(img, polys):
    """Mask of background showing through washer and nut holes.

    The label polygons are solid, so the hole has to come from the pixels: a
    blob inside the part, close to the local background colour, near the
    part's centre and not touching its outline. Returns (mask, holes found,
    washers and nuts seen).
    """
    h, w = img.shape[:2]
    masks = [(c, poly_mask(xy, w, h)) for c, xy in polys]
    objects = np.zeros((h, w), np.uint8)
    for _, m in masks:
        objects |= m
    bg = local_background(img, cv2.dilate(objects, np.ones((7, 7), np.uint8)))
    diff = np.linalg.norm(img.astype(np.float32) - bg, axis=2)
    like_bg = (diff < max(20.0, 3 * float(np.median(diff[objects == 0])))).astype(np.uint8)

    out = np.zeros((h, w), np.uint8)
    found = wanted = 0
    for c, m in masks:
        if CLASSES[c] == "bolt":
            continue
        wanted += 1
        hole = _hole(m, like_bg)
        if hole is not None:
            cv2.ellipse(out, hole, 255, cv2.FILLED)
            found += 1
    return out, found, wanted


def _disk(d):
    d = max(3, int(d) | 1)
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d, d))


def _hole(m, like_bg):
    """Ellipse of the hole in one washer or nut mask, or None."""
    ys, xs = np.nonzero(m)
    if len(xs) < 80:
        return None
    centre, r = np.array([xs.mean(), ys.mean()]), np.sqrt(len(xs) / np.pi)
    # Scale the morphology to the part: a 20 px nut and a 400 px close-up
    # need very different kernels.
    inner = cv2.erode(m, _disk(0.08 * r))
    rim = (m > 0) & (inner == 0)
    blobs = cv2.morphologyEx(like_bg & (inner > 0), cv2.MORPH_CLOSE, _disk(0.06 * r))
    n, lab, stats, cent = cv2.connectedComponentsWithStats(blobs, connectivity=8)
    best, best_area = 0, 0
    for k in range(1, n):
        a = stats[k, cv2.CC_STAT_AREA]
        if not 0.03 * len(xs) <= a <= 0.6 * len(xs) or np.linalg.norm(cent[k] - centre) > 0.3 * r:
            continue
        if (cv2.dilate((lab == k).astype(np.uint8), _disk(3)).astype(bool) & rim).any():
            continue
        if a > best_area:
            best, best_area = k, a
    if not best:
        return None

    cnts, _ = cv2.findContours((lab == best).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cnt = max(cnts, key=cv2.contourArea)
    if len(cnt) < 5:
        return None
    (cx, cy), (a, b), angle = cv2.fitEllipse(cnt)
    # A ragged blob is noise or glare, not a hole.
    if best_area < 0.75 * np.pi * a * b / 4 or max(a, b) > 1.6 * min(a, b):
        return None
    # Grow a little so the dark fringe at the hole's edge goes too.
    grow = 1 + max(0.04, 2 / min(a, b))
    return (cx, cy), (a * grow, b * grow), angle


def paper_background(img, polys, rng, holes=None):
    """Replace everything outside the labelled parts, and their holes, with plain light paper."""
    h, w = img.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    for _, xy in polys:
        mask |= poly_mask(xy, w, h)
    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8))
    if holes is not None:
        mask[cv2.dilate(holes, np.ones((3, 3), np.uint8)) > 0] = 0
    alpha = cv2.GaussianBlur(mask, (0, 0), 1.0).astype(np.float32)[..., None] / 255

    y, x = np.mgrid[-1:1:h * 1j, -1:1:w * 1j]
    light = 1 + rng.uniform(-0.1, 0.1) * x + rng.uniform(-0.1, 0.1) * y
    paper = rng.uniform(185, 250) * light[..., None] * rng.uniform(0.94, 1.04, 3)
    off = (rng.uniform(-0.01, 0.01, 2) * [h, w]).astype(int)
    shadow = cv2.GaussianBlur(np.roll(mask, tuple(off), axis=(0, 1)), (0, 0), max(h, w) / 300)
    paper *= 1 - rng.uniform(0.15, 0.35) * shadow[..., None].astype(np.float32) / 255
    paper += rng.normal(0, 2.5, paper.shape)
    return np.clip(alpha * img + (1 - alpha) * paper, 0, 255).astype(np.uint8)


def write(item, split, name, img=None, max_side=1024):
    """Write image and labels. Training runs at 640 px, so big photos are shrunk."""
    d = OUT / split
    if img is None:
        img = cv2.imread(str(item["path"]))
    k = max_side / max(img.shape[:2])
    if k < 1:
        img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(d / "images" / (name + ".jpg")), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    lines = [f"{c} " + " ".join(f"{v:.6f}" for v in xy.ravel()) for c, xy in item["polys"]]
    (d / "labels" / (name + ".txt")).write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper", type=float, default=0.5, help="share of train groups that get a paper copy")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--zip", action="store_true")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    items, dropped = collect()
    groups = group_images(items)

    report = {"images_in": len(items) + sum(dropped.values()), "dropped_box_only": dict(dropped),
              "four_point_polygons": sum(len(xy) == 4 for it in items for _, xy in it["polys"]),
              "groups": len(set(groups)), "groups_across_roboflow_splits": {}}
    spans, names = defaultdict(set), defaultdict(set)
    for it, g in zip(items, groups):
        spans[g].add(it["split"])
        names[g].add(it["stem"])
    for ds in REMAP:
        gs = {g for it, g in zip(items, groups) if it["ds"] == ds}
        report["groups_across_roboflow_splits"][ds] = sum(len(spans[g]) > 1 for g in gs)
    report["largest_group_source_names"] = max(len(v) for v in names.values())

    split_of = assign_splits(items, groups, rng)
    if OUT.exists():
        shutil.rmtree(OUT)
    for s in SPLITS:
        (OUT / s / "images").mkdir(parents=True)
        (OUT / s / "labels").mkdir(parents=True)

    members = defaultdict(list)
    for i, g in enumerate(groups):
        members[g].append(i)

    counts = {s: Counter() for s in SPLITS}
    images, group_count, paper = Counter(), Counter(), Counter()
    for g, idx in members.items():
        split = split_of[g]
        group_count[split] += 1
        # Roboflow only augments train, so a valid/test member is an original.
        idx = sorted(idx, key=lambda i: (items[i]["split"] == "train", items[i]["path"].name))
        keep = idx if split == "train" else idx[:1]
        for i in keep:
            it = items[i]
            write(it, split, f"{it['ds']}__{it['path'].stem}")
            images[split] += 1
            counts[split].update(CLASSES[c] for c, _ in it["polys"])
        if split != "train" or rng.random() >= args.paper:
            continue
        it = items[idx[0]]
        img = cv2.imread(str(it["path"]))
        holes, found, wanted = find_holes(img, it["polys"])
        paper["holes_found"] += found
        paper["washers_and_nuts"] += wanted
        if found < wanted:
            # A dark hole on white paper would teach the model the wrong thing.
            paper["skipped_missing_hole"] += 1
            continue
        write(it, split, f"{it['ds']}__{it['path'].stem}__paper", paper_background(img, it["polys"], rng, holes))
        paper["copies"] += 1
        images["train"] += 1
        counts["train"].update(CLASSES[c] for c, _ in it["polys"])

    with open(OUT / "data.yaml", "w") as f:
        yaml.safe_dump({"train": "train/images", "val": "val/images", "test": "test/images",
                        "names": dict(enumerate(CLASSES))}, f, sort_keys=False)

    report["groups_per_split"] = dict(group_count)
    report["paper"] = dict(paper)
    report["images_out"] = dict(images)
    report["instances"] = {s: dict(c) for s, c in counts.items()}
    (OUT / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))

    print("\n| split | groups | images | " + " | ".join(CLASSES) + " |")
    print("|---|---|---|" + "---|" * len(CLASSES))
    for s in SPLITS:
        print(f"| {s} | {group_count[s]} | {images[s]} | " + " | ".join(str(counts[s][c]) for c in CLASSES) + " |")

    if args.zip:
        print(shutil.make_archive(str(ROOT / "data" / "visiongauge_yolo"), "zip", OUT))


if __name__ == "__main__":
    main()
