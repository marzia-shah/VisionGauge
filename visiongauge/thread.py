"""Tell a bolt's size from its thread pitch: a second opinion on the diameter.

The thread's crests catch the light, so brightness along the shank repeats
once per pitch. Coarse pitches (0.7, 0.8, 1.0 and 1.25 mm for M4 to M8) are
at least 13% apart, and the pitch doesn't depend on where the shank's edges
were found, so a shadow or an unclear head can't spoil it.
"""

import cv2
import numpy as np

SPREAD = 0.05  # how far a pitch may read from its nominal value, as a share
CLEAR = 1.5    # how much stronger the best size must be than the next


def pitch_size(gray, m, sizes, s, Z=None):
    """(size or None, how clearly it beats the next size) for measure_bolt's result m.

    Z is the camera's height in mm. The lit crests lie near the top of the
    bolt, closer to the camera, and look that much further apart.
    """
    x0, y0, x1, y1 = m["lines"][2]
    a, d = np.array([x0, y0]), np.array([x1 - x0, y1 - y0])
    length = np.linalg.norm(d)
    if length < 6 * s:
        return None, 0.0
    u = d / length
    n = np.array([-u[1], u[0]])
    t = np.arange(0.2 * length, 0.92 * length, 0.5)
    near = 1 if not Z else Z / (Z - 0.9 * m["d"])
    names = list(sizes["bolts"])
    total, strips = np.zeros(len(names)), 0
    for off in np.linspace(-0.25, 0.25, 7) * m["d"] * s:
        v = off + np.array([-0.2, 0.0, 0.2]) * s
        x = (a[0] + t[:, None] * u[0] + v * n[0]).astype(np.float32)
        y = (a[1] + t[:, None] * u[1] + v * n[1]).astype(np.float32)
        z = cv2.remap(gray, x, y, cv2.INTER_LINEAR).astype(float).mean(axis=1)
        z = (z - np.polyval(np.polyfit(t, z, 3), t)) * np.hanning(len(t))
        if z.std() < 0.5:
            continue
        z /= z.std()

        def strength(pitch):
            # The second harmonic too: a crest lit on both flanks gives two lines per turn.
            p = pitch * near * s * np.linspace(1 - SPREAD, 1 + SPREAD, 15)
            w = [np.abs(np.exp(-2j * np.pi * np.outer(k / p, t)) @ z) for k in (1, 2)]
            return (w[0] + w[1]).max()
        total += [strength(sizes["bolts"][k]["pitch"]) for k in names]
        strips += 1
    if not strips or len(names) < 2:
        return None, 0.0
    order = np.argsort(-total)
    clear = float(total[order[0]] / total[order[1]])
    return (names[order[0]] if clear >= CLEAR else None), clear
