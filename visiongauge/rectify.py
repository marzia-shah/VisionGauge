"""Find the tray markers in a photo and warp the tray to a top-down view."""

import cv2
import numpy as np

from .geometry import fit_similarity, ransac_homography
from .tray import dictionary, marker_corners_mm

# Marker corners are found to a fraction of a pixel, so anything over 1 mm
# off the fitted homography is a bad detection, not noise.
INLIER_MM = 1.0


class TrayNotFound(Exception):
    pass


def detect_markers(img, tray):
    """Return {marker id: 4x2 corner array in image px} for the tray's markers."""
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    corners, ids, _ = cv2.aruco.ArucoDetector(dictionary(tray), params).detectMarkers(img)
    if ids is None:
        return {}
    return {int(i): c.reshape(4, 2) for i, c in zip(ids.ravel(), corners) if int(i) in tray["markers"]}


def correspondences(found, tray):
    ids = sorted(found)
    src = np.vstack([found[i] for i in ids])
    dst = np.vstack([marker_corners_mm(tray, i) for i in ids])
    return src, dst


def tray_homography(img, tray, method="ours", min_markers=3, found=None):
    """Return (H, inlier mask, marker ids). H maps image px to tray mm.

    method is "ours" (normalised DLT inside our RANSAC), "opencv"
    (cv2.findHomography with RANSAC, kept as a cross-check) or "similarity":
    one rotation and one pixels-per-mm scale for the whole tray, with no
    perspective correction. That last one is the ablation. found is what
    detect_markers() gave for img, if that is known already.
    """
    found = detect_markers(img, tray) if found is None else found
    if len(found) < min_markers:
        raise TrayNotFound(f"found {len(found)} of {len(tray['markers'])} tray markers")
    src, dst = correspondences(found, tray)
    if method == "similarity":
        return fit_similarity(src, dst), np.ones(len(src), bool), sorted(found)
    if method == "opencv":
        H, mask = cv2.findHomography(src, dst, cv2.RANSAC, INLIER_MM)
        return H, mask.ravel().astype(bool), sorted(found)
    H, inliers = ransac_homography(src, dst, INLIER_MM)
    return H, inliers, sorted(found)


def warp_matrix(H, tray):
    s = tray["px_per_mm"]
    return np.diag([s, s, 1.0]) @ H


def rectify(img, H, tray):
    """Warp img so pixel (u, v) shows tray point (u, v) / px_per_mm in mm."""
    s = tray["px_per_mm"]
    size = tuple(int(round(v * s)) for v in tray["page"])
    return cv2.warpPerspective(img, warp_matrix(H, tray), size, flags=cv2.INTER_LINEAR)
