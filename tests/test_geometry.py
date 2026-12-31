import cv2
import numpy as np
import pytest

from visiongauge.geometry import (apply_homography, dlt_homography, ransac_circle, ransac_homography,
                                  ransac_line)

H = np.array([[1.2, 0.1, 30], [-0.05, 0.9, 12], [1e-4, -2e-4, 1]])


def points(n, seed=0):
    return np.random.default_rng(seed).uniform(0, 1000, (n, 2))


def test_four_exact_points_give_exact_homography():
    src = points(4)
    assert np.allclose(dlt_homography(src, apply_homography(H, src)), H, atol=1e-9)


def test_noisy_points_stay_close():
    src = points(50)
    dst = apply_homography(H, src) + np.random.default_rng(1).normal(0, 0.5, (50, 2))
    err = apply_homography(dlt_homography(src, dst), src) - apply_homography(H, src)
    assert np.abs(err).max() < 1.0


def test_ransac_rejects_outliers():
    src = points(40)
    dst = apply_homography(H, src)
    dst[::5] += 200
    _, inliers = ransac_homography(src, dst, threshold=1.0)
    assert (inliers == (np.arange(40) % 5 != 0)).all()


def test_ransac_model_ignores_outliers():
    src = points(40)
    dst = apply_homography(H, src)
    dst[::5] += 200
    est, _ = ransac_homography(src, dst, threshold=1.0)
    assert np.allclose(est, H, atol=1e-6)


def test_agrees_with_opencv_least_squares():
    src = points(30)
    dst = apply_homography(H, src) + np.random.default_rng(2).normal(0, 0.3, (30, 2))
    ours = apply_homography(dlt_homography(src, dst), src)
    theirs = apply_homography(cv2.findHomography(src, dst, 0)[0], src)
    assert np.abs(ours - theirs).max() < 0.05


def test_three_points_are_rejected():
    with pytest.raises(ValueError):
        dlt_homography(points(3), points(3))


def test_line_through_outliers():
    rng = np.random.default_rng(5)
    x = rng.uniform(0, 100, 60)
    pts = np.column_stack([x, 0.3 * x + 7 + rng.normal(0, 0.1, 60)])
    pts[:12, 1] += 15
    (c, d), _ = ransac_line(pts, threshold=0.5)
    assert abs(d[1] / d[0] - 0.3) < 0.005


def test_circle_through_outliers():
    rng = np.random.default_rng(6)
    t = rng.uniform(0, 2 * np.pi, 80)
    pts = np.column_stack([40 + 12 * np.cos(t), 25 + 12 * np.sin(t)]) + rng.normal(0, 0.05, (80, 2))
    pts[:20] = rng.uniform(20, 60, (20, 2))
    (c, r), _ = ransac_circle(pts, threshold=0.3)
    assert abs(r - 12) < 0.05 and np.linalg.norm(c - [40, 25]) < 0.05


def test_circle_veto_rejects_everything():
    pts = np.column_stack([np.cos(np.arange(10)), np.sin(np.arange(10))])
    model, _ = ransac_circle(pts, threshold=0.1, accept=lambda c, r: r > 5)
    assert model is None
