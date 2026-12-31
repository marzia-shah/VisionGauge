"""Find and open the camera: an iPhone on a Mac, a phone or webcam on Windows, or a video file.

A Mac can get an iPhone's picture in three ways, tried in this order:
Continuity Camera, which needs the same Apple Account on both; the iPhone's
screen over the USB cable, as QuickTime records it, with the phone's own
Camera app open; and an app such as Camo or Iriun, which shows up as a webcam.
"""

import ctypes
import subprocess
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

BACKEND = {"darwin": cv2.CAP_AVFOUNDATION, "win32": cv2.CAP_MSMF}.get(sys.platform, cv2.CAP_ANY)
SIZE = (1920, 1080)
SCREEN = "iPhone screen"  # how the names of phones read over the cable begin
APPS = ("camo", "iriun", "epoccam", "droidcam")
IPHONE_HELP = """No iPhone found. To use it as the camera, with any Apple Account:
  1. plug it into the Mac with the cable, unlock it and tap Trust if it asks
  2. open its own Camera app, on Photo and 1x, and leave it open
If it still isn't found, quit other programs that use the iPhone, such as
QuickTime, or replug the cable. Apps such as Camo and Iriun work too."""


def _av():
    try:
        import AVFoundation
        return AVFoundation
    except ImportError:
        return None


def _show_iphone_screens():
    """Ask macOS to list the screens of iPhones on a cable as cameras; it hides them from programs that don't ask."""
    try:
        cmio = ctypes.CDLL("/System/Library/Frameworks/CoreMediaIO.framework/CoreMediaIO")
        # kCMIOHardwarePropertyAllowScreenCaptureDevices, global scope, main element, on the system object
        address = (ctypes.c_uint32 * 3)(int.from_bytes(b"yes ", "big"), int.from_bytes(b"glob", "big"), 0)
        yes = ctypes.c_uint32(1)
        return cmio.CMIOObjectSetPropertyData(ctypes.c_uint32(1), address, ctypes.c_uint32(0), None,
                                              ctypes.c_uint32(4), ctypes.byref(yes)) == 0
    except (OSError, AttributeError):
        return False


def on_cable():
    """True if an iPhone hangs on a cable of this Mac, whether or not its screen can be read; None if that can't be told."""
    try:
        r = subprocess.run(["ioreg", "-p", "IOUSB", "-w0"], capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return None
    return "iPhone" in r.stdout if r.returncode == 0 else None


def cable_help(seen):
    """What to do about an iPhone that doesn't turn up, for an answer of on_cable()."""
    if seen is None:
        return "Waiting for the iPhone: cable in, unlocked, its Camera app open"
    if seen:
        return "The iPhone is on the cable but its screen isn't shared: unlock it, tap Trust, quit QuickTime and Camo"
    return "The Mac sees no iPhone on the cable: unlock it, plug it straight into the Mac, or try another cable"


def _label(device, screen=False):
    """A camera's name, marked if it belongs to an iPhone: people rename their phones, so the name alone may not say so."""
    name = str(device.localizedName())
    if screen:
        return f"{SCREEN}: {name}"
    if "DeskView" in str(device.deviceType()) and "desk view" not in name.lower():
        name += " Desk View"
    phone = hasattr(device, "isContinuityCamera") and device.isContinuityCamera() or "iphone" in str(device.modelID()).lower()
    return f"iPhone: {name}" if phone and "iphone" not in name.lower() else name


def look_again():
    """cameras() while waiting for a phone: asks macOS for the phones' screens again too."""
    _show_iphone_screens()
    return cameras(0.05)


def cameras(listen=0.2):
    """[(number, name)] in the order OpenCV numbers them, or [] where the names can't be read.

    On a Mac this makes the same calls as OpenCV's own cap_avfoundation_mac.mm,
    which sorts by uniqueID, so the numbers agree.
    """
    av = _av() if sys.platform == "darwin" else None
    if av is None:
        return []
    # Cameras that were just connected are only announced while the run loop turns, for listen seconds here.
    av.NSRunLoop.currentRunLoop().runUntilDate_(av.NSDate.dateWithTimeIntervalSinceNow_(listen))
    found = [(d, kind == av.AVMediaTypeMuxed) for kind in (av.AVMediaTypeVideo, av.AVMediaTypeMuxed)
             for d in av.AVCaptureDevice.devicesWithMediaType_(kind)]
    return [(i, _label(*d)) for i, d in enumerate(sorted(found, key=lambda d: str(d[0].uniqueID())))]


def find_iphone(wait=12, app_wait=5):
    """cameras(), waiting for an iPhone to turn up. A Mac announces it some seconds after a program first asks.

    An app's camera is there at once, whether or not the phone is connected to it, so the phone itself gets some time first.
    """
    if sys.platform != "darwin":
        return cameras()
    _show_iphone_screens()
    begun = time.time()
    while True:
        found = cameras()
        best = min((r for _, n in found if (r := rank(n)) is not None), default=None)
        waited = time.time() - begun
        if waited > wait or best is not None and (best < 2 or waited > app_wait):
            return found
        time.sleep(0.3)


def rank(name):
    """Which way of getting the phone's picture a camera is, best first (0 to 2), or None if it is no phone."""
    n = name.lower()
    if "desk view" in n:  # the phone's ultrawide lens, bent to look like a view from above
        return None
    if is_screen(name):
        return 1
    return 0 if "iphone" in n else 2 if any(a in n for a in APPS) else None


def is_iphone(name):
    return rank(name) is not None


def is_screen(name):
    return name.startswith(SCREEN)


def viewfinder(screen, black=24):
    """(first, last) row of the camera's picture on an upright phone screen showing the Camera app, and how well
    its shape fits 4:3 or 16:9 (0 is exact); or None if there is no such picture between dark bars."""
    h, side = screen.shape[:2]
    lit = np.r_[0, (screen[::1, ::8].max(axis=2) > black).mean(axis=1) > 0.6, 0]
    edges = np.flatnonzero(np.diff(lit))
    if not len(edges):
        return None
    runs = edges.reshape(-1, 2)
    a, b = runs[np.argmax(runs[:, 1] - runs[:, 0])]
    for ratio in (4 / 3, 16 / 9):
        n = round(side * ratio)
        off = abs(b - a - n) / n
        if off < 0.05 and n <= h:
            a = int(np.clip((a + b - n) // 2, 0, h - n))
            return a, a + n, off
    return None


def lit_bars(screen, place):
    """Share of the screen above and below the camera's picture that isn't black. In the Camera app only its buttons are."""
    bars = np.r_[screen[:place[0]:8, ::16], screen[place[1]::8, ::16]]
    return (bars.max(axis=2) > 40).mean() if bars.size else 0.0


def without_grid(img, reach=0.012, clear=2.5):
    """Paint over the thin light lines of the Camera app's grid, which cut dark parts in two.

    They lie at a third and two thirds of the picture. A line counts if it is
    lighter than both its sides along most of its length.
    """
    out = img
    for flip in (False, True):
        a = out.transpose(1, 0, 2) if flip else out
        n = a.shape[1]
        for third in (n // 3, 2 * n // 3):
            r, w = round(reach * n), 5
            strip = cv2.cvtColor(np.ascontiguousarray(a[:, third - r - w:third + r + w + 1]), cv2.COLOR_BGR2GRAY).astype(np.float32)
            ridge = strip[:, w:-w] - np.maximum(strip[:, :-2 * w], strip[:, 2 * w:])
            share = (ridge > clear).mean(axis=0)
            k = int(share.argmax())
            if share[k] < 0.5:
                continue
            x = third - r + k
            if out is img:
                out = img.copy()
                a = out.transpose(1, 0, 2) if flip else out
            left, right = a[:, x - w].astype(np.float32), a[:, x + w].astype(np.float32)
            for i in range(1 - w, w):
                q = (i + w) / (2 * w)
                a[:, x + i] = (left * (1 - q) + right * q).round()
    return out


class PhoneScreen:
    """Turns pictures of an iPhone's screen into the camera's own picture.

    The Camera app's screen stays upright however the phone is held, so the
    picture is always in the same place; the best sighting of it is kept, for
    scenes too dark to show where it ends. Other apps, such as Camo, use the
    whole screen: there is light where the Camera app has its black bars.
    """

    # Camo shows the camera's picture on the whole screen, with the clock and its own buttons along the top.
    CAMO = np.float32([[0, 0], [1, 0], [1, 0.115], [0, 0.115]])
    ZOOM = np.float32([[0.33, 0.895], [0.85, 0.895], [0.85, 0.975], [0.33, 0.975]])  # where the zoom buttons lie, as shares

    def __init__(self):
        self.size, self.place, self.misses, self.rest = None, None, 0, 0
        self.whole = False  # set by live.py when the markers show that the app fills the screen

    def __call__(self, screen):
        """The camera's picture, or the whole screen if none has been seen."""
        if screen.shape != self.size:
            self.size, self.place, self.misses, self.rest = screen.shape, None, 0, 0
        if self.whole:
            return screen
        if self.rest:  # another app is open, which stays so for a while
            self.rest -= 1
            return screen
        now = viewfinder(screen)
        if self.place:
            if lit_bars(screen, self.place) > 0.4:
                self.place = None
        # A dark picture says nothing about the app: Camo lying on the table looks like the Camera app's black bars.
        if now and lit_bars(screen, now) < 0.4 and screen[now[0]:now[1]:16, ::16].mean() > 45 and (self.place is None or now[2] <= self.place[2]):
            self.place = now
        self.misses = 0 if self.place else self.misses + 1
        if self.misses > 20:
            self.rest = 5
        return without_grid(screen[self.place[0]:self.place[1]]) if self.place else screen

    def buttons(self):
        """The corners of the part of the camera's picture that the app's buttons cover, or None before the first picture."""
        if self.size is None:
            return None
        return self.ZOOM * [self.size[1], self.place[1] - self.place[0]] if self.place else self.CAMO * [self.size[1], self.size[0]]


def choose(wanted, found):
    """(source, name) for --camera: a number, part of a camera's name, a video file, or "auto" for the iPhone if there is one."""
    names = dict(found)
    if wanted == "auto":
        i = min(((rank(n), i) for i, n in found if is_iphone(n)), default=(0, found[0][0] if found else 0))[1]
        return i, names.get(i, f"camera {i}")
    if wanted.isdigit():
        return int(wanted), names.get(int(wanted), f"camera {wanted}")
    if Path(wanted).exists():
        return wanted, Path(wanted).name
    for i, n in found:
        if wanted.lower() in n.lower():
            return i, n
    raise SystemExit(f"no camera or video file called {wanted!r}; cameras: {', '.join(names.values()) or 'none'}")


def allow_camera(wait=60):
    """Ask macOS for camera access and wait for the answer. True if access is given, or needs no asking."""
    av = _av() if sys.platform == "darwin" else None
    if av is None:
        return True
    status = lambda: av.AVCaptureDevice.authorizationStatusForMediaType_(av.AVMediaTypeVideo)  # noqa: E731
    if status() == 0:  # not asked yet
        print("macOS is asking for camera access: click Allow", flush=True)
        av.AVCaptureDevice.requestAccessForMediaType_completionHandler_(av.AVMediaTypeVideo, lambda ok: None)
        end = time.time() + wait
        while status() == 0 and time.time() < end:
            av.NSRunLoop.currentRunLoop().runUntilDate_(av.NSDate.dateWithTimeIntervalSinceNow_(0.2))
    return status() == 3


class Camera:
    """Always hands out the newest frame, so slow measuring never works through a queue of old ones."""

    def __init__(self, source, name=""):
        self.live, self.name = isinstance(source, int), name or str(source)
        self.cap = cv2.VideoCapture(source, BACKEND) if self.live else cv2.VideoCapture(source)
        if not self.cap.isOpened():
            raise SystemExit(f"can't open camera {self.name}: check that it is connected and that no other program uses it")
        self.screen, self.mirrored = PhoneScreen() if is_screen(self.name) else None, False
        # A phone's screen comes at its own size, which changes when the phone is turned.
        if self.live and not self.screen:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, SIZE[0])
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, SIZE[1])
        # A camera sets its own pace; a file has to be held to the speed it was filmed at.
        self.pause = 0 if self.live else 1 / (self.cap.get(cv2.CAP_PROP_FPS) or 30)
        self.raw, self.number, self.running, self.last = None, 0, True, time.time()
        self.ready, self.made, self.lock = None, 0, threading.Lock()
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()

    def _read(self):
        while self.running:
            ok, f = self.cap.read()
            if ok:
                if self.screen and self.number == 0 and max(f.shape) < 1000:
                    # OpenCV asked for its medium size; setting any size makes it take the phone's own.
                    self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, SIZE[0])
                    self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, SIZE[1])
                self.raw, self.number, self.last = f, self.number + 1, time.time()
                time.sleep(self.pause)
            else:
                time.sleep(0.05)

    @property
    def frame(self):
        """The newest picture, or None. It is only prepared when asked for: a phone sends more of them than are used."""
        with self.lock:
            if self.number != self.made:
                self.made, f = self.number, self.raw
                f = self.screen(f) if self.screen else f
                self.ready = cv2.flip(f, 1) if self.mirrored else f
            return self.ready

    @property
    def hidden(self):
        """The corners of a part of the picture that the phone's buttons cover, or None."""
        return self.screen.buttons() if self.screen else None

    @property
    def silent(self):
        """Seconds since the last picture: a phone that was unplugged or picked up stops sending."""
        return time.time() - self.last if self.live else 0

    def close(self):
        self.running = False
        self.thread.join(2)
        if not self.thread.is_alive():  # releasing under a read that still waits would crash
            self.cap.release()
