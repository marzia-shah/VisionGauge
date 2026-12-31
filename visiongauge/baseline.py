"""Classical baseline and fallback: Otsu threshold and contours on the rectified tray.

Meant for a backlit tray, where parts are dark silhouettes, but it also runs
on front-lit white paper or a dark card when parts and background differ in
brightness. It can't separate touching parts, and shadows on white paper get
counted as part of the part.
"""

import cv2
import numpy as np

from .tray import tray_area


def segment(top, tray, min_area_mm2=15):
    """Find parts as [(kind, mask, None)], kind being bolt, washer or unknown.

    None stands where the network has a detection confidence.
    """
    s = tray["px_per_mm"]
    area = tray_area(tray)
    gray = cv2.GaussianBlur(cv2.cvtColor(top, cv2.COLOR_BGR2GRAY), (0, 0), max(0.1 * s, 0.7))
    t, _ = cv2.threshold(gray[area > 0].reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    fg = gray < t
    # Parts cover far less than half the tray; if "dark" is the majority, the background is dark.
    if fg[area > 0].mean() > 0.5:
        fg = ~fg
    fg = (fg & (area > 0)).astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, round(0.3 * s)),) * 2)
    fg = cv2.morphologyEx(cv2.morphologyEx(fg, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)

    cnts, hier = cv2.findContours(fg, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    parts = []
    for i, c in enumerate(cnts):
        if hier[0][i][3] != -1:
            continue
        a = cv2.contourArea(c)
        if a < min_area_mm2 * s * s:
            continue
        mask = np.zeros(fg.shape, np.uint8)
        cv2.drawContours(mask, [c], -1, 255, cv2.FILLED)
        holes = [cv2.contourArea(cnts[j]) for j in range(len(cnts)) if hier[0][j][3] == i]
        (_, _), (w, h), _ = cv2.minAreaRect(c)
        aspect = max(w, h) / max(min(w, h), 1)
        if holes and max(holes) > 0.03 * a and aspect < 1.3:
            kind = "washer"
        elif aspect > 1.5:  # an M8 x 20 lying flat is about 1.7
            kind = "bolt"
        else:
            kind = "unknown"
        parts.append((kind, mask, None))
    return parts
