"""One photo in: undistort, rectify, segment, then measure and sort every part."""

import time

import cv2
import numpy as np

from . import calibrate, shadow
from .baseline import segment as otsu
from .height import camera_centre, correct_bolt, correct_washer, fit_nut
from .measure import SHARP, measure
from .rectify import rectify, tray_homography
from .sort import EDGE_FLAG, classify, outline_gap
from .thread import pitch_size
from .tray import AT_EDGE, cell_of, tray_area

SOFT = 0.8  # share of sharp that is still good enough for a bolt in a video whose thread confirms its size
SURE = 0.7  # confidence from which a nut against a dark part is taken for a nut and not for a shadow


class Pipeline:
    """Call with a BGR photo to get (rectified image, parts, seconds per stage).

    cal is a calibration dict, or None to skip undistortion. segmenter is a
    Segmenter, or None for the Otsu baseline. homography is "ours",
    "opencv" or "similarity" (see rectify.tray_homography). corrections maps
    "bolt_d", "bolt_L", "washer_d1", "washer_d2" to an offset in mm that is
    subtracted from the measurement before sorting.

    height turns on the correction for parts lying above the paper. It needs
    the camera's focal length, from cal or passed to the call in px; without
    one the sizes stay uncorrected. Leave it off for synthetic photos, whose
    parts are flat. shadows turns on the removal of shadows from dark parts.
    sharp is the least edge sharpness that counts (see measure.py); video needs
    less than photos. video turns on what blurred pictures need: bolts are
    measured on softer edges too if there are no sharp ones, and the thread's
    pitch has a say on every bolt's size (see sort.py).

    After a call, H holds the matrix that mapped the (undistorted) photo to
    tray mm.
    """

    def __init__(self, tray, sizes, cal=None, segmenter=None, homography="ours", corrections=None,
                 height=False, shadows=True, sharp=SHARP, video=False):
        self.tray = tray
        self.sizes = sizes
        self.cal = cal
        self.segmenter = segmenter
        self.homography = homography
        self.corrections = corrections or {}
        self.height = height
        self.shadows = shadows
        self.sharp = sharp
        self.video = video
        self.H = None
        self.on_tray = tray_area(tray) > 0
        self.seen = None  # what examine() needs of the last picture
        self.markers = {}  # set by live.py
        self.took = {}  # seconds per step of the last look()

    def __call__(self, img, focal=None):
        t0 = time.perf_counter()
        top, spots, t1, t2 = self.look(img, focal)
        parts = [p for q in spots if (p := self.examine(q)) is not None]
        return top, parts, {"rectify": t1 - t0, "segment": t2 - t1, "measure": time.perf_counter() - t2}

    def look(self, img, focal=None, markers=None):
        """Rectify and segment: (rectified image, [what lies there], time after the first, after the second).

        Everything found comes with its kind, mask and place, to be given to
        examine() in any order; the live view measures only some of it in each
        frame. markers is detect_markers(img), if that is known already.
        """
        s, t0 = self.tray["px_per_mm"], time.perf_counter()
        if self.cal is not None:
            img, markers = calibrate.undistort(img, self.cal), None
        self.H, _, _ = tray_homography(img, self.tray, self.homography, found=markers)
        top = rectify(img, self.H, self.tray)
        t1 = time.perf_counter()
        found = self.segmenter(top) if self.segmenter else otsu(top, self.tray)
        t2 = time.perf_counter()

        gray = cv2.cvtColor(top, cv2.COLOR_BGR2GRAY)
        lev = shadow.level(gray, s) if self.shadows else None
        found = shadow.separate(found, lev, s) if self.shadows else [(k, m, c, None, False) for k, m, c in found]
        camera = None
        if self.height and (self.cal is not None or focal):
            h, w = img.shape[:2]
            K = self.cal["K"] if self.cal is not None else np.array([[focal, 0, w / 2], [0, focal, h / 2], [0, 0, 1]])
            camera = camera_centre(self.H, K)
        self.seen = gray, lev, camera
        spots = []
        for kind, mask, conf, limit, suspect in found:
            x, y, w, h = shadow.bounds(mask)
            box = np.s_[y:y + h, x:x + w]
            at_edge = self.on_tray[box][mask[box] > 0].mean() < AT_EDGE
            if at_edge and shadow.blank(gray, mask, s):
                continue  # a mark on the paper; the margin is where people write and hold the page
            ys, xs = np.nonzero(mask[box])
            centre = np.array([x + xs.mean(), y + ys.mean()]) / s
            spots.append({"kind": kind, "mask": mask, "confidence": conf, "centre_mm": centre,
                          "cell": cell_of(self.tray, centre), "limit": limit, "suspect": suspect, "at_edge": at_edge})
        self.took = {"tray": t1 - t0, "network": t2 - t1, "masks": time.perf_counter() - t2}
        return top, spots, t1, t2

    def examine(self, spot):
        """Measure and sort one of the things that look() found last: a part, or None if it was only a shadow."""
        s, (gray, lev, camera) = self.tray["px_per_mm"], self.seen
        kind, mask, limit = spot["kind"], spot["mask"], spot["limit"]
        dark = None if limit is None else (lev, limit)
        m = measure(gray, mask, kind, s, dark, self.sharp)
        if m is None and self.video and kind == "bolt" and (m := measure(gray, mask, kind, s, dark, SOFT * self.sharp)):
            m["soft"] = True
        gap = m is not None and outline_gap(kind, m, self.sizes.get("outline", {}))
        if kind not in ("bolt", "washer"):
            shadow_only = spot["suspect"] and spot["confidence"] < SURE  # a nut's outline has no check of its own
        else:
            shadow_only = spot["suspect"] and (m is None or gap)
        if shadow_only:
            return None  # a real part there would have a complete outline
        if kind == "bolt" and m is not None and (gap or self.video):
            m["pitch_size"], m["pitch_clear"] = pitch_size(gray, m, self.sizes, s, None if camera is None else camera[2])
        if m is not None and kind == "bolt" and camera is not None:
            m = correct_bolt(m, camera, s, self.sizes)
        if m is not None and kind == "washer" and camera is not None:
            m = correct_washer(m, camera, self.sizes)
        if m is not None and kind == "nut":
            m = fit_nut(m, camera, s)
        for key, off in self.corrections.items():
            k, q = key.split("_")
            if m is not None and k == kind and m.get(q) is not None:
                m[q] -= off
        size, length, flag = classify(kind, m, self.sizes, self.video)
        if spot["at_edge"]:
            size, length, flag = None, None, EDGE_FLAG
        return {"kind": kind, "mask": mask, "measure": m, "size": size, "length": length, "flag": flag,
                "confidence": spot["confidence"], "centre_mm": spot["centre_mm"], "cell": spot["cell"]}
