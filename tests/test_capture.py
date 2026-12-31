import cv2
import numpy as np
import pytest
from PIL import Image

from visiongauge.capture import camera_problems, check_board, check_tray, edge_blur, next_number, phone_name, read, same_layout
from visiongauge.sort import load_sizes
from visiongauge.synth import board_photo, random_camera, tray_photo
from visiongauge.tray import load_tray

SIZE = (2000, 1500)


def info(K, size=SIZE):
    return {"model": "SM-S918B", "f35": K[0, 0] * np.hypot(36, 24) / np.hypot(*size), "zoom": 1.0}


@pytest.fixture(scope="module")
def shot():
    rng = np.random.default_rng(5)
    cam = random_camera(rng, SIZE)
    tray, sizes = load_tray(), load_sizes()
    photos = [tray_photo(rng, tray, sizes, cam, SIZE, max_tilt=12, shadows=False) for _ in range(2)]
    return cam, tray, photos


def test_height_and_tilt_match_the_true_camera(shot):
    (K, _), tray, photos = shot
    for img, truth in photos:
        _, facts = check_tray(img, info(K), tray)
        R, t = np.array(truth["R"]), np.array(truth["t"])
        assert facts["height_mm"] == pytest.approx(abs((R.T @ t)[2]), rel=0.04)
        assert facts["tilt_deg"] == pytest.approx(np.degrees(np.arccos(abs(R[2, 2]))), abs=2)


def test_only_a_moved_layout_counts_as_new(shot):
    (K, _), tray, ((a, _), (b, _)) = shot
    thumb = [check_tray(i, info(K), tray)[1]["thumb"] for i in (a, b)]
    shifted = cv2.warpAffine(a, np.float32([[1, 0, 12], [0, 1, -9]]), SIZE, borderMode=cv2.BORDER_REPLICATE)
    again = check_tray(np.clip(shifted * 0.9, 0, 255).astype(np.uint8), info(K), tray)[1]["thumb"]
    assert same_layout(thumb[0], again)
    assert not same_layout(thumb[0], thumb[1])


def test_edge_blur_recovers_sigma():
    img = np.full((400, 400), 230, np.uint8)
    img[100:300, 100:300] = 20
    corners = np.array([[100, 100], [300, 100], [300, 300], [100, 300]], float) - 0.5
    for sigma in (1.5, 3.0):
        assert edge_blur(cv2.GaussianBlur(img, (0, 0), sigma), corners) == pytest.approx(sigma, rel=0.15)


def test_hidden_marker_is_reported(shot):
    (K, _), tray, ((img, truth), _) = shot
    H = np.array(truth["H_img_from_mm"])
    x, y, w = H @ [*(np.array(tray["markers"][2]) + 15), 1]
    img = cv2.circle(img.copy(), (int(x / w), int(y / w)), 60, (128, 128, 128), -1)
    assert any(p.startswith("marker 2 not visible") for p in check_tray(img, info(K), tray)[0])


@pytest.mark.parametrize("shape, change, word", [
    ((3000, 4000), {}, None), ((4000, 3000), {}, None), ((2250, 4000), {}, "4:3"), ((1500, 2000), {}, "only"),
    ((6120, 8160), {}, "12 MP"), ((3000, 4000), {"f35": 13.0}, "wrong lens"), ((3000, 4000), {"f35": 0.0}, "no lens"),
    ((3000, 4000), {"zoom": 2.0}, "zoomed")])
def test_camera_settings(shape, change, word):
    got = camera_problems(np.zeros((*shape, 3), np.uint8), {"model": "", "f35": 23.0, "zoom": 1.0, **change})
    assert (got == []) if word is None else (len(got) == 1 and word in got[0])


def test_board(shot):
    (K, dist), _, _ = shot
    img, (R, t) = board_photo(np.random.default_rng(2), (K, dist), SIZE)
    _, facts = check_board(img, info(K))
    assert facts["height_mm"] == pytest.approx(abs((R.T @ t)[2]), rel=0.04)
    assert facts["cells"]


def test_exif_and_names(tmp_path):
    ex = Image.Exif()
    ex[272] = "SM-S918B"
    ex[274] = 6  # a rotation, which must be ignored
    ex.get_ifd(0x8769)[41989] = 23
    Image.new("RGB", (40, 30)).save(tmp_path / "a.jpg", exif=ex)
    img, got = read(tmp_path / "a.jpg")
    assert img.shape == (30, 40, 3)
    assert (phone_name(got["model"]), got["f35"]) == ("s23u", 23)
    assert phone_name("Galaxy S23 Ultra") == "s23u"
    assert phone_name("Pixel 7 Pro") == "pixel7p"
    (tmp_path / "s23u_s01_l07_h35_white.jpg").touch()
    assert next_number(tmp_path, "s23u_s01") == 8
    assert next_number(tmp_path, "s23u_s02") == 1


def test_200_mp_photo_can_be_opened():
    assert Image.MAX_IMAGE_PIXELS >= 16320 * 12240


def test_oversized_photo_gets_one_clear_message():
    img = np.zeros((6120, 8160, 3), np.uint8)
    problems, facts = check_tray(img, {"model": "", "f35": 23.0, "zoom": 1.0}, load_tray())
    assert len(problems) == 1 and "12 MP" in problems[0] and facts == {}
