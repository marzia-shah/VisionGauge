"""Height correction against a brute-force 3-D bolt, not against its own formulas."""

import numpy as np
import pytest

from visiongauge.height import camera_centre, correct_bolt, head_radius
from visiongauge.sort import load_sizes
from visiongauge.synth import look_at, plane_homography

SIZES = load_sizes()
S = 10


def seen(C, d, L, at, angle):
    """What measure_bolt would give for a bolt on the tray, from the outline its surface casts on the paper."""
    r, R = d / 2, head_radius(d, SIZES)
    t = np.linspace(0, 2 * np.pi, 20001)

    def cast(u, radius, height):
        # A ring of the surface around the axis at u, in the bolt's own frame.
        p = np.column_stack([np.full_like(t, u), radius * np.cos(t), height + radius * np.sin(t)])
        c, s = np.cos(angle), np.sin(angle)
        xy = p[:, :2] @ np.array([[c, s], [-s, c]]) + at
        q = C[:2] + (xy - C[:2]) * (C[2] / (C[2] - p[:, 2:]))
        return (q - at) @ np.array([[c, -s], [s, c]])

    mid = cast(L / 2, r, (r + R) / 2)
    lo, hi = mid[:, 1].min(), mid[:, 1].max()

    def end(u, radius, v):
        # The body lies behind its end face, so the outline ends at the rim point that is cast furthest along.
        q = cast(u, radius, radius)
        return q[np.abs(np.abs(radius * np.cos(t)) - v) < 0.05, 0].max()

    a, b = end(0, R, 0.75 * R), end(L, r, 0.6 * r)
    c, s = np.cos(angle), np.sin(angle)

    def px(u, v):
        return ((np.array([u * c - v * s, u * s + v * c]) + at) * S).tolist()

    lines = [px(a, lo) + px(b, lo), px(a, hi) + px(b, hi), px(a, (lo + hi) / 2) + px(b, (lo + hi) / 2)]
    return {"d": hi - lo, "L": b - a, "lines": lines}


@pytest.mark.parametrize("d, L", [(4, 16), (5, 20), (6, 30), (8, 50)])
@pytest.mark.parametrize("Z", [250, 350])
@pytest.mark.parametrize("at, angle", [((148, 105), 0.3), ((60, 60), 0.0), ((230, 150), 1.2), ((60, 150), 2.5)])
def test_bolt_above_the_paper(d, L, Z, at, angle):
    C = np.array([148.0, 105.0, Z])
    m = seen(C, d, L, np.array(at, float), angle)
    got = correct_bolt(m, C, S, SIZES)
    assert got["d"] == pytest.approx(d, abs=0.04)
    assert got["L"] == pytest.approx(L, abs=0.35)
    assert (got["d_raw"], got["L_raw"]) == (m["d"], m["L"])


def test_the_error_being_corrected_is_large():
    C = np.array([148.0, 105.0, 250])
    assert seen(C, 8, 50, np.array([148.0, 195.0]), 0.0)["d"] > 8.5


@pytest.mark.parametrize("tilt", [0, 20])
def test_camera_centre(tilt):
    K = np.array([[2600.0, 0, 2040], [0, 2600, 1530], [0, 0, 1]])
    R, t = look_at(np.array([148.0, 105.0]), 320, tilt, 40, 15)
    C = -R.T @ t
    got = camera_centre(np.linalg.inv(plane_homography(K, R, t)), K)
    assert got == pytest.approx([C[0], C[1], abs(C[2])], abs=0.01)
