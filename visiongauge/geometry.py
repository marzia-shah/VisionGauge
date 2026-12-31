"""Normalised DLT homography, line and circle fits, and a generic RANSAC.

References: Hartley and Zisserman, Multiple View Geometry, 2nd ed., algorithm
4.2 (normalised DLT) and 4.6 (RANSAC); Fischler and Bolles 1981; Kasa 1976
for the algebraic circle fit.
"""

import numpy as np


def to_h(pts):
    return np.hstack([pts, np.ones((len(pts), 1))])


def apply_homography(H, pts):
    p = to_h(np.asarray(pts, float)) @ H.T
    return p[:, :2] / p[:, 2:]


def normalise(pts):
    """Return a similarity T moving pts to zero mean, mean distance sqrt(2)."""
    c = pts.mean(axis=0)
    d = np.linalg.norm(pts - c, axis=1).mean()
    s = np.sqrt(2) / d
    return np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1]])


def dlt_homography(src, dst):
    """Estimate H with dst ~ H @ src from four or more point pairs."""
    src = np.asarray(src, float)
    dst = np.asarray(dst, float)
    if len(src) < 4 or len(src) != len(dst):
        raise ValueError(f"need >= 4 matching points, got {len(src)} and {len(dst)}")

    Ts, Td = normalise(src), normalise(dst)
    a = apply_homography(Ts, src)
    b = apply_homography(Td, dst)

    A = np.zeros((2 * len(a), 9))
    u, v = b[:, 0], b[:, 1]
    A[0::2, 0:3] = -to_h(a)
    A[0::2, 6:9] = to_h(a) * u[:, None]
    A[1::2, 3:6] = -to_h(a)
    A[1::2, 6:9] = to_h(a) * v[:, None]

    # h is the right singular vector of the smallest singular value.
    _, _, vt = np.linalg.svd(A)
    Hn = vt[-1].reshape(3, 3)
    H = np.linalg.inv(Td) @ Hn @ Ts
    return H / H[2, 2]


def transfer_error(H, src, dst):
    return np.linalg.norm(apply_homography(H, src) - dst, axis=1)


def iterations_needed(inlier_ratio, n, p=0.999):
    w = inlier_ratio ** n
    if w >= 1:
        return 0
    if w <= 0:
        return np.inf
    return np.log(1 - p) / np.log(1 - w)


def ransac(data, fit, residuals, n, threshold, p=0.999, max_iter=2000, seed=None):
    """Fit a model to the rows of data while ignoring outliers.

    fit(rows) returns a model or None; residuals(model, data) returns one error
    per row. Returns (model refit on all inliers, inlier mask). The number of
    iterations adapts to the best inlier ratio seen so far.
    """
    rng = np.random.default_rng(seed)
    best = np.zeros(len(data), bool)
    need, i = max_iter, 0
    while i < min(need, max_iter):
        i += 1
        model = fit(data[rng.choice(len(data), n, replace=False)])
        if model is None:
            continue
        inliers = residuals(model, data) < threshold
        if inliers.sum() > best.sum():
            best = inliers
            need = iterations_needed(best.mean(), n, p)
    if best.sum() < n:
        return None, best
    return fit(data[best]), best


def _fit_h(rows):
    H = dlt_homography(rows[:, :2], rows[:, 2:])
    return H if np.isfinite(H).all() else None


def _h_residuals(H, rows):
    # A degenerate sample can send points to infinity; they just fail the threshold.
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.nan_to_num(transfer_error(H, rows[:, :2], rows[:, 2:]), nan=np.inf)


def ransac_homography(src, dst, threshold, seed=0):
    """Robust H with dst ~ H @ src. threshold is in dst units."""
    rows = np.hstack([np.asarray(src, float), np.asarray(dst, float)])
    return ransac(rows, _fit_h, _h_residuals, 4, threshold, seed=seed)


def fit_similarity(src, dst):
    """Least-squares rotation, uniform scale and shift taking src to dst, as a 3x3 matrix.

    With points as complex numbers z, dst = a z + b; a carries the scale and
    the rotation.
    """
    zs = src[:, 0] + 1j * src[:, 1]
    zd = dst[:, 0] + 1j * dst[:, 1]
    a = np.sum((zd - zd.mean()) * np.conj(zs - zs.mean())) / np.sum(np.abs(zs - zs.mean()) ** 2)
    b = zd.mean() - a * zs.mean()
    return np.array([[a.real, -a.imag, b.real], [a.imag, a.real, b.imag], [0, 0, 1]])


def fit_line(pts):
    """Total least squares line: (a point on it, unit direction)."""
    c = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - c)
    return c, vt[0]


def line_distances(line, pts):
    c, d = line
    return np.abs((pts - c) @ np.array([-d[1], d[0]]))


def ransac_line(pts, threshold, seed=0):
    return ransac(np.asarray(pts, float), fit_line, line_distances, 2, threshold, seed=seed)


def fit_circle(pts):
    """Algebraic circle fit, x^2 + y^2 + Dx + Ey + F = 0: (centre, radius) or None."""
    x, y = pts[:, 0], pts[:, 1]
    A = np.column_stack([x, y, np.ones_like(x)])
    (D, E, F), *_ = np.linalg.lstsq(A, -(x * x + y * y), rcond=None)
    c = np.array([-D / 2, -E / 2])
    r2 = c @ c - F
    return (c, np.sqrt(r2)) if r2 > 0 else None


def circle_distances(circle, pts):
    c, r = circle
    return np.abs(np.linalg.norm(pts - c, axis=1) - r)


def circles_through(a, b, c):
    """The circle through each row's three points: (centres, radii); not finite where they lie on a line."""
    b, c = b - a, c - a
    with np.errstate(divide="ignore", invalid="ignore"):
        d = 2 * (b[:, 0] * c[:, 1] - b[:, 1] * c[:, 0])
        bb, cc = (b * b).sum(axis=1), (c * c).sum(axis=1)
        u = np.column_stack([c[:, 1] * bb - b[:, 1] * cc, b[:, 0] * cc - c[:, 0] * bb]) / d[:, None]
    return a + u, np.linalg.norm(u, axis=1)


def ransac_circle(pts, threshold, accept=None, seed=0, p=0.999, max_iter=2000, batch=100):
    """Robust circle: (circle refit on its inliers, inlier mask), as ransac() returns it.

    accept(centres, radii) can veto implausible circles, e.g. by size; it gets
    arrays and returns one bool per circle. This is ransac() with batch samples
    tried at once, which is what makes the live view fast enough.
    """
    pts, rng = np.asarray(pts, float), np.random.default_rng(seed)
    best, need, i = np.zeros(len(pts), bool), max_iter, 0

    def fit(rows):
        m = fit_circle(rows)
        return m if m is not None and (accept is None or accept(m[0][None], np.array([m[1]]))[0]) else None
    if len(pts) < 3:
        return None, best
    while i < min(need, max_iter):
        i += batch
        k = rng.integers(len(pts), size=(batch, 3))
        centres, radii = circles_through(*(pts[k[:, j]] for j in range(3)))
        ok = np.isfinite(radii)
        ok[ok] = accept(centres[ok], radii[ok]) if accept is not None else True
        if not ok.any():
            continue
        off = np.hypot(pts[:, 0] - centres[ok, 0, None], pts[:, 1] - centres[ok, 1, None]) - radii[ok, None]
        inliers = np.abs(off) < threshold
        n = inliers.sum(axis=1)
        if n.max() > best.sum():
            best = inliers[n.argmax()]
            need = iterations_needed(best.mean(), 3, p)
    if best.sum() < 3:
        return None, best
    return fit(pts[best]), best
