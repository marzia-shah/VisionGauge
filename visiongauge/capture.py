"""Check a phone photo as soon as it is taken: lens, markers, distance, tilt, sharpness.

Works before the phone is calibrated. The focal length comes from the
photo's EXIF, whose 35 mm equivalent is a whole number, so heights are good
to about 5%. That is enough to guide shooting, not to measure parts.
"""

import re
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from .calibrate import PATTERN, board_points, find_corners
from .rectify import detect_markers, rectify, tray_homography
from .tray import marker_corners_mm, tray_area

try:
    from pi_heif import register_heif_opener
    register_heif_opener()  # lets Pillow open the HEIC files an iPhone saves
except ImportError:
    pass

HEIF_TYPES = (".heic", ".heif")
PHONES = {"SM-S918": "s23u", "Galaxy S23 Ultra": "s23u", "Pixel 7 Pro": "pixel7p"}  # model prefix: short name
ONE_X = 23             # 35 mm equivalent of the S23 Ultra's 1x view; other phones are within 1 or 2 mm
MAIN_LENS = (20, 30)   # 35 mm equivalent of a phone's 1x camera; ultra-wide is about 13
MIN_LONG_SIDE = 3900   # px, so 12 MP or more
MAX_LONG_SIDE = 5800   # an iPhone's usual 24 MP is 5712; above this it is the 48, 50 or 200 MP mode
MAX_BLUR_MM = 0.20     # blur sigma on the tray
SAME_LAYOUT = 0.005    # share of the tray that must change between two photos

# Pillow refuses images over 179 MP by default; a 200 MP phone photo should get
# a clear message from camera_problems() instead.
Image.MAX_IMAGE_PIXELS = 250_000_000


def read_camera(path):
    """Model, 35 mm equivalent focal length and digital zoom from a photo's EXIF; 0 where it has none."""
    with Image.open(path) as im:
        exif = im.getexif()
        sub = exif.get_ifd(0x8769)
    model = str(exif.get(272, "")).strip("\0 ")
    return {"model": model, "f35": float(sub.get(41989) or 0), "zoom": float(sub.get(41988) or 1)}


def read(path):
    """(BGR image in sensor orientation, camera details from EXIF)."""
    info = read_camera(path)
    # Unreadable files come back as None from cv2, not as an error.
    if Path(path).suffix.lower() in HEIF_TYPES:
        img = load_image(path)  # Pillow hands these out already turned
    else:
        img = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if img is None:
        raise ValueError("can't read the image")
    return img, info


def load_image(path):
    """A photo as a BGR image turned the way it was taken, iPhone HEIC files included; None if it can't be read."""
    if Path(path).suffix.lower() not in HEIF_TYPES:
        return cv2.imread(str(path))
    try:
        with Image.open(path) as im:
            return cv2.cvtColor(np.array(ImageOps.exif_transpose(im).convert("RGB")), cv2.COLOR_RGB2BGR)
    except (OSError, ImportError):
        return None


def as_1x(f35):
    """The focal length to use when the user says an ultrawide photo is one the phone cropped to its 1x view."""
    return ONE_X if 0 < f35 < MAIN_LENS[0] else f35


def phone_name(model):
    for prefix, name in PHONES.items():
        if model.startswith(prefix):
            return name
    return re.sub(r"[^a-z0-9]", "", model.lower()) or "unknown"


def focal_px(f35, shape):
    """Focal length in px from the 35 mm equivalent, which is defined on the frame's diagonal."""
    return f35 * np.hypot(*shape[:2]) / np.hypot(36, 24)


def uncropped(shape):
    """(height, width) of the photo this one was cut from, or its own if it doesn't look cropped.

    The 35 mm equivalent describes the whole picture, so on a cropped photo it
    gives too short a focal length and too low a camera. Phones save 4:3, 3:2,
    16:9 or square; any other shape was cropped by hand. The file doesn't say
    from what: 12 MP is assumed when it fits, since that is what we shoot.
    """
    h, w = shape[:2]
    ratio = max(h, w) / min(h, w)
    if min(abs(ratio - r) for r in (4 / 3, 3 / 2, 16 / 9, 1)) < 0.012 * ratio:
        return h, w
    long, short = 4000, 3000
    if not (0.5 * long < max(h, w) <= 4032 and 0.5 * short < min(h, w) <= 3024):
        return h, w
    return (short, long) if w >= h else (long, short)


def lens_problem(f35, shape, cal=None):
    """Why a photo from this lens can't be measured, or "". f35 is 0 when the file has no lens data.

    Close up, a phone can switch to the ultrawide lens and crop its picture to
    look like 1x while the file still says 13 mm. The camera height worked out
    from that is about half the true one, so the height correction goes too far
    and a bolt can read a whole size small. The file doesn't show the crop.
    A calibration only helps the lens it was made with.
    """
    if not f35:
        return ""
    if cal is None:
        if f35 < MAIN_LENS[0]:
            return (f"taken with the ultrawide lens ({f35:g} mm), so the camera height can't be trusted:"
                    " use 1x and turn Macro Control (iPhone), Focus enhancer or Macro Focus off, or add --as-1x if the phone showed 1x")
    elif not 0.8 < focal_px(f35, shape) / cal["K"][0][0] < 1.25:
        return f"taken with a different lens ({f35:g} mm) from the calibration's"
    return ""


def pose(obj, img_pts, f, shape):
    """(height above the plane in mm, tilt in degrees) of a camera with focal length f px."""
    h, w = shape[:2]
    K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]])
    ok, r, t = cv2.solvePnP(np.asarray(obj, np.float64), np.asarray(img_pts, np.float64), K, None)
    if not ok:
        raise ValueError("can't work out the camera position")
    R = cv2.Rodrigues(r)[0]
    return abs((R.T @ t).ravel()[2]), float(np.degrees(np.arccos(min(1, abs(R[2, 2])))))


def edge_blur(gray, corners):
    """Median blur sigma in px across a marker's four outer edges.

    For a step blurred by a Gaussian, the steepest slope is
    step / (sigma sqrt(2 pi)).
    """
    side = np.linalg.norm(corners[1] - corners[0])
    reach = 0.12 * side  # stays inside the marker's black border and its white margin
    x = np.arange(-reach, reach, 0.25)
    centre, out = corners.mean(axis=0), []
    for a, b in zip(corners, np.roll(corners, -1, axis=0)):
        n = np.array([-(b - a)[1], (b - a)[0]]) / np.linalg.norm(b - a)
        n *= np.sign(n @ ((a + b) / 2 - centre))
        for u in np.linspace(0.2, 0.8, 9):
            q = (a + u * (b - a) + x[:, None] * n).astype(np.float32)
            v = cv2.remap(gray, q[None, :, 0], q[None, :, 1], cv2.INTER_LINEAR).ravel().astype(float)
            step = np.median(v[-8:]) - np.median(v[:8])
            slope = np.gradient(np.convolve(v, np.ones(3) / 3, "valid"), 0.25).max()
            if step > 30 and slope > 0:
                out.append(step / (slope * np.sqrt(2 * np.pi)))
    return float(np.median(out)) if out else np.inf


def camera_problems(img, info):
    """What is wrong with the camera settings, as a list of sentences."""
    h, w = img.shape[:2]
    out = []
    if abs(max(h, w) / min(h, w) - 4 / 3) > 0.02:
        out.append("not 4:3: set the camera's aspect ratio to 4:3")
    elif max(h, w) < MIN_LONG_SIDE:
        out.append(f"only {w} x {h} px: copy the original by cable, not through a messaging app")
    elif max(h, w) > MAX_LONG_SIDE:
        out.append(f"{w} x {h} px: over 24 MP: switch the camera to 12 MP")
    if not info["f35"]:
        out.append("no lens data in the file: copy the original photo, not a screenshot or a shared copy")
    elif not MAIN_LENS[0] <= info["f35"] <= MAIN_LENS[1]:
        out.append(f"wrong lens ({info['f35']:g} mm): use 1x and turn Macro Control, Focus enhancer or Macro Focus off")
    elif info["zoom"] > 1.02:
        out.append(f"zoomed in {info['zoom']:g}x: use exactly 1x")
    return out


def check_tray(img, info, tray, max_tilt=20):
    """(problems, facts) for a tray photo. facts["thumb"] is a small top-down view, for same_layout()."""
    problems, facts = camera_problems(img, info), {}
    if max(img.shape) > MAX_LONG_SIDE:
        return problems, facts  # marker detection is unreliable at 50 and 200 MP
    found = detect_markers(img, tray)
    if len(found) < len(tray["markers"]):
        missing = sorted(set(tray["markers"]) - set(found))
        problems.append(f"marker {', '.join(map(str, missing))} not visible: get the whole tray in the frame")
    if len(found) < 3:
        return problems, facts
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ids = sorted(found)
    src = np.vstack([found[i] for i in ids])
    dst = np.vstack([marker_corners_mm(tray, i) for i in ids])
    if info["f35"]:
        obj = np.column_stack([dst, np.zeros(len(dst))])
        facts["height_mm"], facts["tilt_deg"] = pose(obj, src, focal_px(info["f35"], img.shape), img.shape)
        if facts["tilt_deg"] > max_tilt:
            problems.append(f"tilted {facts['tilt_deg']:.0f} degrees: hold the phone flatter")
    px_per_mm = np.mean([np.linalg.norm(found[i][1] - found[i][0]) for i in ids]) / tray["marker_size"][0]
    facts["blur_mm"] = max(edge_blur(gray, found[i]) for i in ids) / px_per_mm
    if facts["blur_mm"] > MAX_BLUR_MM:
        problems.append(f"blurred ({facts['blur_mm']:.2f} mm): hold still and tap the tray to focus")

    H, _, _ = tray_homography(img, tray)
    small = {**tray, "px_per_mm": 2}
    top = cv2.GaussianBlur(rectify(gray, H, small), (0, 0), 1)
    on = tray_area(small) > 0
    paper = np.percentile(top[on], 80)
    if paper > 252:
        problems.append("too bright: the paper is burnt out, lower the exposure")
    elif paper < 90:
        problems.append("too dark: raise the exposure or add light")
    facts["thumb"] = np.where(on, np.clip(top / max(paper, 1), 0, 1.2), 0).astype(np.float32)
    return problems, facts


def same_layout(a, b):
    """True if two tray thumbnails show parts lying in the same places."""
    changed = cv2.morphologyEx((np.abs(a - b) > 0.25).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return changed.mean() < SAME_LAYOUT


def check_board(img, info, pattern=PATTERN):
    """(problems, facts) for a checkerboard photo. facts["cells"] are the parts of a 3 x 3 frame grid it reaches."""
    problems = camera_problems(img, info)
    if max(img.shape) > MAX_LONG_SIDE:
        return problems, {}
    pts = find_corners(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), pattern)
    if pts is None:
        return problems + ["checkerboard not found: get the whole board in the frame, sharp and without glare"], {}
    h, w = img.shape[:2]
    facts = {"cells": {(int(3 * y / h), int(3 * x / w)) for x, y in pts}}
    if info["f35"]:
        facts["height_mm"], facts["tilt_deg"] = pose(board_points(pattern), pts, focal_px(info["f35"], img.shape),
                                                     img.shape)
    return problems, facts


def next_number(folder, prefix):
    """The next free layout number for files named <prefix>_l<number>..."""
    used = [int(m[1]) for p in Path(folder).glob(f"{prefix}_l*") if (m := re.match(rf"{re.escape(prefix)}_l(\d+)", p.name))]
    return max(used, default=0) + 1
