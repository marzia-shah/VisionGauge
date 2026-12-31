"""Checkerboard camera calibration (Zhang 2000) and undistortion."""

import cv2
import numpy as np

PATTERN = (9, 6)  # inner corners along the long and short side
SQUARE = 25.0     # mm


def board_origin(pattern=PATTERN, square=SQUARE, page=(297, 210)):
    """Top-left corner in mm of a board centred on the page."""
    cols, rows = pattern
    return (page[0] - (cols + 1) * square) / 2, (page[1] - (rows + 1) * square) / 2


def render_board(s, pattern=PATTERN, square=SQUARE, page=(297, 210), paper=255, ink=0):
    """Draw the checkerboard page at s px per mm."""
    cols, rows = pattern
    x0, y0 = board_origin(pattern, square, page)
    img = np.full((int(round(page[1] * s)), int(round(page[0] * s))), paper, np.uint8)
    for r in range(rows + 1):
        for c in range(cols + 1):
            if (r + c) % 2 == 0:
                x, y = x0 + c * square, y0 + r * square
                img[int(round(y * s)):int(round((y + square) * s)),
                    int(round(x * s)):int(round((x + square) * s))] = ink
    return img


def board_points(pattern=PATTERN, square=SQUARE):
    cols, rows = pattern
    g = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square
    return np.hstack([g, np.zeros((len(g), 1))]).astype(np.float32)


def find_corners(gray, pattern=PATTERN):
    ok, corners = cv2.findChessboardCornersSB(gray, pattern, flags=cv2.CALIB_CB_ACCURACY)
    return corners.reshape(-1, 2) if ok else None


def calibrate(images, pattern=PATTERN, square=SQUARE):
    """Calibrate from (name, BGR image) pairs taken with one camera setting."""
    obj, pts, used, size = [], [], [], None
    for name, img in images:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if size is None:
            size = gray.shape[::-1]
        elif gray.shape[::-1] != size:
            raise ValueError(f"{name}: image size {gray.shape[::-1]} differs from {size}")
        c = find_corners(gray, pattern)
        if c is None:
            continue
        obj.append(board_points(pattern, square))
        pts.append(c.astype(np.float32))
        used.append(name)
    if len(used) < 5:
        raise ValueError(f"checkerboard found in {len(used)} images, need at least 5")

    # k3 is fixed at zero: with 10 to 20 phone shots it mostly fits noise.
    rms, K, dist, _, _ = cv2.calibrateCamera(obj, pts, size, None, None, flags=cv2.CALIB_FIX_K3)
    return {"K": K, "dist": dist.ravel(), "size": np.array(size), "rms": rms, "used": used}


def save(path, cal):
    np.savez(path, K=cal["K"], dist=cal["dist"], size=cal["size"], rms=cal["rms"])


def load(path):
    with np.load(path) as d:
        return {k: d[k] for k in d.files}


def undistort(img, cal):
    if tuple(img.shape[1::-1]) != tuple(cal["size"]):
        raise ValueError(f"image is {img.shape[1::-1]}, calibration was done at {tuple(cal['size'])}")
    return cv2.undistort(img, cal["K"], cal["dist"])
