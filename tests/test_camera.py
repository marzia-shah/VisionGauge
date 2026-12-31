"""Choosing the camera, live calibration, iPhone photos and cropped photos."""

import cv2
import numpy as np
import pytest
from PIL import Image

from visiongauge import calibrate, camera, cli, live
from visiongauge.camera import choose, is_iphone
from visiongauge.capture import load_image, read, uncropped
from visiongauge.pipeline import Pipeline
from visiongauge.sort import load_sizes
from visiongauge.synth import board_photo, tray_photo
from visiongauge.tray import load_tray

FOUND = [(0, "FaceTime HD Camera"), (1, "Sam's iPhone Desk View Camera"), (2, "Sam's iPhone Camera")]
SIZE = (1280, 720)
K = np.array([[1000.0, 0, 645], [0, 1000, 355], [0, 0, 1]])
DIST = np.array([-0.08, 0.02, 0, 0, 0])


@pytest.mark.parametrize("wanted, found, source", [
    ("auto", FOUND, 2), ("auto", FOUND[:1], 0), ("auto", [], 0), ("1", FOUND, 1), ("facetime", FOUND, 0), ("5", [], 5)])
def test_choose(wanted, found, source):
    assert choose(wanted, found)[0] == source


def test_unknown_camera_is_refused_and_a_file_is_used(tmp_path):
    with pytest.raises(SystemExit, match="FaceTime"):
        choose("gopro", FOUND)
    (tmp_path / "v.mov").touch()
    assert choose(str(tmp_path / "v.mov"), FOUND) == (str(tmp_path / "v.mov"), "v.mov")


def test_desk_view_is_not_the_iphone_camera():
    assert [is_iphone(n) for _, n in FOUND] == [False, False, True]


class Device:
    def __init__(self, name, kind="BuiltInWideAngleCamera", phone=False):
        self.name, self.kind, self.phone = name, kind, phone

    localizedName = lambda self: self.name  # noqa: E731
    deviceType = lambda self: self.kind  # noqa: E731
    modelID = lambda self: "x"  # noqa: E731
    isContinuityCamera = lambda self: self.phone  # noqa: E731


def test_a_renamed_iphone_is_still_found():
    names = [camera._label(d) for d in (Device("FaceTime HD Camera"), Device("Bob Camera", phone=True),
                                        Device("Bob Camera", "AVCaptureDeviceTypeDeskViewCamera", True))]
    assert [is_iphone(n) for n in names] == [False, True, False]


def test_waits_for_an_iphone_that_turns_up_late(monkeypatch):
    seen = iter([FOUND[:1], FOUND[:1], FOUND])
    monkeypatch.setattr(camera, "_show_iphone_screens", lambda: True)
    monkeypatch.setattr(camera, "cameras", lambda: next(seen))
    monkeypatch.setattr(camera.sys, "platform", "darwin")
    monkeypatch.setattr(camera.time, "sleep", lambda s: None)
    assert camera.find_iphone() == FOUND


@pytest.mark.parametrize("names, best", [
    (["FaceTime HD Camera", "Camo Camera"], 1), (["Iriun Webcam", "FaceTime HD Camera"], 0),
    (["Camo Camera", "FaceTime HD Camera", "iPhone screen: Bob"], 2), (["iPhone screen: Bob", "Bob's iPhone Camera"], 1)])
def test_the_best_way_to_the_phone_is_taken(names, best):
    assert choose("auto", list(enumerate(names)))[0] == best


def phone_screen(picture, top=300):
    screen = np.zeros((2868, 1320, 3), np.uint8)
    screen[top:top + len(picture)] = picture
    screen[100:160, 100:300] = screen[2700:2830, 580:740] = 255  # the clock and the shutter button
    return screen


@pytest.mark.parametrize("ratio", [4 / 3, 16 / 9])
def test_the_camera_picture_is_cut_out_of_the_screen(ratio):
    n, read = round(1320 * ratio), camera.PhoneScreen()
    home = np.full((2868, 1320, 3), 90, np.uint8)
    assert read.buttons() is None and read(home).shape == home.shape
    assert read.buttons()[:, 1].max() < 340  # an app that uses the whole screen, such as Camo: only the top is covered
    cut = read(phone_screen(np.full((n, 1320, 3), 180, np.uint8)))
    assert cut.shape == (n, 1320, 3) and cut.min() == 180
    assert read(np.zeros_like(home)).shape == cut.shape  # the lens is covered, but the place is known


def test_an_app_that_fills_the_screen_is_not_cut():
    """Part of a dark scene can have the shape of the Camera app's picture; light above or below shows that it isn't."""
    read = camera.PhoneScreen()
    dark = np.zeros((2868, 1320, 3), np.uint8)
    dark[521:] = 150
    dark[:300] = 90
    assert read(dark).shape == dark.shape
    read(phone_screen(np.full((1760, 1320, 3), 180, np.uint8)))
    assert read.place is not None
    assert read(np.full((2868, 1320, 3), 120, np.uint8)).shape == dark.shape and read.place is None


def test_grid_lines_are_painted_over_and_real_edges_are_not():
    img = np.full((1760, 1320, 3), 170, np.uint8)
    img[300:1500, 380:520] = 30  # a dark part under the line
    with_grid = img.copy()
    for a in (440, 880):
        with_grid[:, a - 1:a + 2] = 0.6 * with_grid[:, a - 1:a + 2] + 100
    assert np.abs(camera.without_grid(with_grid).astype(int) - img).max() <= 1
    assert camera.without_grid(img) is img


def test_zoom_buttons_are_no_parts_and_may_cover_a_marker():
    tray = load_tray()
    img = tray_photo(np.random.default_rng(3), tray, load_sizes(), (K, DIST), SIZE, max_tilt=5, shadows=False)[0]
    pipe = Pipeline(tray, load_sizes(), None, None, height=True)
    whole = np.float32([[0, 0], [1280, 0], [1280, 720], [0, 720]])
    votes = live.Votes()
    for _ in range(3):
        parts = live.examine(img, pipe, votes)[1]
    assert parts and not live.under(parts, pipe.H, whole, tray, np.zeros((2100, 2970, 3), np.uint8))
    found = live.detect_markers(img, tray)
    three = {i: found[i] for i in list(found)[:3]}
    assert live.whole_sheet(three, img.shape, tray) and not live.whole_sheet(dict(list(found.items())[:2]), img.shape, tray)
    out = [i for i in found if i not in three][0]
    cut = max(found[out][:, 0].min(), 641) if found[out][:, 0].mean() > 640 else None
    if cut:
        assert not live.whole_sheet(three, (720, int(cut), 3), tray)


def test_live_calibration_recovers_the_lens(tmp_path):
    rng, board = np.random.default_rng(6), live.Board(tmp_path / "calib" / "live_x.npz")
    assert "show the whole" in board.add(np.full((720, 1280, 3), 120, np.uint8))
    for i in range(80):
        view = board_photo(rng, (K, DIST), size=SIZE)[0]
        board.add(view)
        if i == 0:
            n = len(board.views)
            assert "new angle" in board.add(view) and len(board.views) == n  # the same view teaches nothing
        if board.cal is not None:
            break
    saved = calibrate.load(tmp_path / "calib" / "live_x.npz")
    assert saved["K"][0, 0] == pytest.approx(1000, rel=0.015) and saved["rms"] < live.MAX_RMS


def test_calibration_is_only_used_at_its_own_size():
    tray, sizes = load_tray(), load_sizes()
    img = tray_photo(np.random.default_rng(3), tray, sizes, (K, DIST), SIZE, max_tilt=5, shadows=False)[0]
    cal = {"K": K, "dist": DIST, "size": np.array(SIZE)}
    pipe = Pipeline(tray, sizes, None, None, height=True)
    assert live.examine(img, pipe, live.Votes(), cal)[0] is not None and pipe.cal is cal
    smaller = cv2.resize(img, None, fx=0.9, fy=0.9, interpolation=cv2.INTER_AREA)
    assert live.examine(smaller, pipe, live.Votes(), cal)[0] is not None and pipe.cal is None


def test_each_camera_has_its_own_calibration():
    assert live.calibration_file("Sam's iPhone Camera").name == "live_sam_s_iphone_camera.npz"


def test_taking_a_picture_keeps_the_raw_photo(tmp_path):
    img = np.full((72, 128, 3), 90, np.uint8)
    out = live.save(tmp_path, img, [], load_sizes(), img)
    assert out.exists() and (tmp_path / "details" / f"{out.stem}_photo.jpg").exists()


@pytest.mark.parametrize("shape, whole", [
    ((3000, 4000), None), ((4032, 3024), None), ((2250, 4000), None), ((1080, 1920), None), ((4284, 5712), None),
    ((3592, 2518), (4000, 3000)), ((2165, 3062), (3000, 4000)), ((506, 720), None)])
def test_cropped_photos_are_noticed(shape, whole):
    assert uncropped((*shape, 3)) == (whole or shape)


def test_iphone_photo_is_read_and_turned_upright(tmp_path):
    heif = pytest.importorskip("pillow_heif")
    exif = Image.Exif()
    exif[272] = "iPhone 15"
    exif.get_ifd(0x8769)[41989] = 26
    picture = np.zeros((300, 400, 3), np.uint8)
    picture[:, :200] = (200, 30, 30)
    heif.from_pillow(Image.fromarray(picture)).save(tmp_path / "a.heic", exif=exif.tobytes(), quality=95)
    img = load_image(tmp_path / "a.heic")
    assert img.shape == (300, 400, 3) and img[150, 50, 2] > 150 and img[150, 350, 2] < 60
    assert read(tmp_path / "a.heic")[1] == {"model": "iPhone 15", "f35": 26, "zoom": 1}
    assert cli.photos(tmp_path) == [tmp_path / "a.heic"]
    (tmp_path / "broken.heic").write_bytes(b"no")
    assert load_image(tmp_path / "broken.heic") is None


def test_a_mirrored_picture_is_noticed():
    tray = load_tray()
    img = tray_photo(np.random.default_rng(3), tray, load_sizes(), (K, DIST), SIZE, max_tilt=5, shadows=False)[0]
    work = live.Examiner.__new__(live.Examiner)
    work.pipe = Pipeline(tray, load_sizes(), None, None)
    assert work.seen_mirrored(cv2.flip(img, 1)) and not work.seen_mirrored(img)


@pytest.mark.parametrize("out, seen, said", [("+-o iPhone@01100000", True, "Trust"), ("+-o Keyboard", False, "another cable")])
def test_says_whether_the_cable_is_the_trouble(monkeypatch, out, seen, said):
    monkeypatch.setattr(camera.subprocess, "run", lambda *a, **k: camera.subprocess.CompletedProcess(a, 0, out, ""))
    assert camera.on_cable() is seen and said in camera.cable_help(seen)


def test_cable_check_never_stops_the_program(monkeypatch):
    def gone(*a, **k):
        raise FileNotFoundError
    monkeypatch.setattr(camera.subprocess, "run", gone)
    assert camera.on_cable() is None and "iPhone" in camera.cable_help(None)
