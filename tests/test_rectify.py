import cv2
import numpy as np
import pytest

from visiongauge.geometry import apply_homography
from visiongauge.rectify import TrayNotFound, rectify, tray_homography
from visiongauge.synth import load_sizes, plane_homography, tray_photo
from visiongauge.tray import as_printed, load_tray, marker_box

TRAY = load_tray()


@pytest.fixture(scope="module")
def distortion_free_photo():
    rng = np.random.default_rng(3)
    K = np.array([[1600.0, 0, 1000], [0, 1600, 750], [0, 0, 1]])
    return tray_photo(rng, TRAY, load_sizes(), cam=(K, np.zeros(5)))


def grid_mm(step=10):
    x0, y0, x1, y1 = marker_box(TRAY)
    xs, ys = np.meshgrid(np.arange(x0, x1, step), np.arange(y0, y1, step))
    return np.stack([xs.ravel(), ys.ravel()], 1)


def test_finds_all_four_markers(distortion_free_photo):
    img, _ = distortion_free_photo
    _, _, ids = tray_homography(img, TRAY)
    assert ids == [0, 1, 2, 3]


def test_homography_error_under_tenth_of_mm(distortion_free_photo):
    img, truth = distortion_free_photo
    H, _, _ = tray_homography(img, TRAY)
    p = grid_mm()
    K, R, t = (np.array(truth[k]) for k in ("K", "R", "t"))
    back = apply_homography(H, apply_homography(plane_homography(K, R, t), p))
    assert np.linalg.norm(back - p, axis=1).max() < 0.1


def test_rectified_image_has_tray_size(distortion_free_photo):
    img, _ = distortion_free_photo
    H, _, _ = tray_homography(img, TRAY)
    s = TRAY["px_per_mm"]
    assert rectify(img, H, TRAY).shape[:2] == (210 * s, 297 * s)


def test_blank_image_raises():
    with pytest.raises(TrayNotFound):
        tray_homography(np.full((600, 800, 3), 200, np.uint8), TRAY)


def test_printed_layout_has_the_measured_spans():
    tray = as_printed(load_tray(design=True), (270, 183))
    x0, y0, x1, y1 = marker_box(tray)
    assert (x1 - x0, y1 - y0) == pytest.approx((270, 183))
    assert tray["marker_size"] == pytest.approx([30 * 270 / 273, 30 * 183 / 186])


def test_shrunk_print_is_only_right_with_its_measured_size():
    printed = as_printed(load_tray(design=True), (270, 183))
    rng = np.random.default_rng(3)
    K = np.array([[1600.0, 0, 1000], [0, 1600, 750], [0, 0, 1]])
    img, truth = tray_photo(rng, printed, load_sizes(), cam=(K, np.zeros(5)))
    to_img = plane_homography(*(np.array(truth[k]) for k in ("K", "R", "t")))
    p = grid_mm()

    def worst(tray):
        H, _, _ = tray_homography(img, tray)
        return np.linalg.norm(apply_homography(H, apply_homography(to_img, p)) - p, axis=1).max()

    assert worst(printed) < 0.1
    assert worst(load_tray(design=True)) > 1.0
