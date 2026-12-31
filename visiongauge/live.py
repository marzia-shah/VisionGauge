"""Examine the tray live, through an iPhone, another phone or a webcam.

    python -m visiongauge.live [--camera auto] [--out results/for_report/1_live_view]

On a Mac the iPhone is found by itself: plug it in with the cable and open its
Camera app (see camera.py for the other ways); --list shows the cameras. Lay the bolts and washers on the tray and hold the camera above it so
that all four markers show. Keys:

    space  save the result now; every new result is also saved by itself
    r      start the votes again, after moving the parts
    b      calibrate the lens with the printed checkerboard; b again stops
    c      next camera
    q      quit, also Esc

One video frame has about a quarter of a photo's resolution, so a part gets a
size only once several frames agree on it. Video carries no lens data: until
the camera is calibrated it is taken to be at 1x. For the most reliable result,
take a photo and use python -m visiongauge.
"""

import argparse
import csv
import re
import sys
import threading
import time
from collections import Counter, deque
from pathlib import Path

import cv2
import numpy as np

from . import ROOT, calibrate, counts, objects
from .annotate import FIELDS, annotate, rows
from .camera import IPHONE_HELP, Camera, allow_camera, cable_help, cameras, choose, find_iphone, is_iphone, look_again, on_cable
from .capture import ONE_X, edge_blur, focal_px
from .geometry import apply_homography, ransac_homography
from .pipeline import Pipeline
from .rectify import INLIER_MM, TrayNotFound, correspondences, detect_markers
from .sort import RESHOOT, UNKNOWN, load_sizes, needs_reshoot
from .tray import load_tray, marker_corners_mm

SAME_PART = 6      # mm between two frames' centres for it to be the same part
MEMORY = 30        # sightings of a part that vote
MIN_VOTES = 3      # sightings that must agree on a size
MIN_SHARE = 0.25   # and their share of the sightings that say anything: a size, or "fits no size"
MISFIT_VOTES = 6   # video reads diameters thin, so "fits no size" needs more
DOUBT = 5          # sightings after which something that can't be measured is no longer taken for a part
SHARP = 0.92       # least edge sharpness; the 1.15 for photos drops most bolt edges in a video
GONE = 5           # frames without a part before it is forgotten
BUDGET = 0.03      # seconds of measuring per frame; parts take turns, so more of them don't make the video slower
MAX_BLUR_MM = 0.6  # blur sigma on the tray; a still 720p frame is around 0.2
MAX_BEND = 6.0     # mm that a marker may be from its place; creased paper gives up to 4, a moving phone 20
MIN_PX_PER_MM = 2.5  # below this, M5 and M6 are hard to tell apart
DARK = 12          # mean brightness of a feed that shows nothing
STAY_ON_TOP = sys.platform == "win32"  # OpenCV can only keep its window on top there
IPHONE_X = 24      # 35 mm equivalent of an iPhone's 1x view, 24 to 26 by model
BOARD_VIEWS = 14   # checkerboard views to calibrate from
MAX_RMS = 1.0      # px; a calibration that fits worse than this is thrown away
WASHER_PX_PER_MM = 4.5  # below this most washers get no size
STEADY = 1.5       # seconds the counts must stay the same before they are printed
SETTLED = 2.5      # seconds a result must stay the same before it is saved by itself
MOVED = 10         # mm a part must have moved for the same parts to be a new result
SHIFTED = 25       # the same for other objects, whose outline and so whose middle is less steady
PATIENCE = 8       # seconds after which a result is saved although a part has no size yet, or a hand is in the picture
AWAY = 2           # seconds without the sheet after which whatever is shown next is a new result
LOOK_EVERY = 3     # frames between looks for other objects
RECONNECT = 5, 15  # seconds of silence from the phone before connecting again, and between tries
OLD = 1.5          # seconds after which the result on screen is marked as old
FRESH = 0.5        # seconds for which the markers found while measuring are shown on the camera's picture
AIM_EVERY = 0.05   # seconds between pictures on screen, which leaves more time for measuring
LIVE_SIZE = 990    # px that the network sees: a third of the tray's 2970, because shrinking by a whole number is several
                   # times faster. On the real photos 960 finds the same parts as 1280, in about half the time
SHRINK = 2         # how much smaller than the tray's full 10 px per mm the result is drawn on screen
WAITING = f"{RESHOOT}: not enough frames agree yet"


class Votes:
    """Follow parts from frame to frame by their place on the tray, and let their sightings vote on the size.

    Not every part is measured in every frame: order() says whose turn it is,
    and add() takes the measured parts and the places of those still waiting.
    """

    def __init__(self):
        self.tracks = []
        self.looked, self.turn = [], 0  # [(place, turn when it was last measured)]

    def order(self, spots):
        """What look() found, new things first and then those measured longest ago."""
        self.turn += 1
        self.looked = [q for q in self.looked if self.turn - q[1] < 200]

        def last(spot):
            return max((n for c, n in self.looked if np.linalg.norm(c - spot["centre_mm"]) < SAME_PART), default=-1)
        return sorted(spots, key=last)

    def note(self, spot):
        """The spot is being measured now. It may turn out to be a shadow, so this is kept apart from the tracks."""
        c = spot["centre_mm"]
        self.looked = [q for q in self.looked if np.linalg.norm(q[0] - c) >= SAME_PART] + [(c, self.turn)]

    def _track(self, free, thing):
        """Take the track nearest to thing out of free, or None if there is none near."""
        def away(t):
            return np.linalg.norm(t["part"]["centre_mm"] - thing["centre_mm"])
        t = min(free, key=away, default=None)
        if t is None or away(t) > SAME_PART:
            return None
        free[:] = [f for f in free if f is not t]
        t["here"].append(True)
        t["missed"] = 0
        return t

    def add(self, parts, waiting=()):
        free = list(self.tracks)
        for p in parts:
            t = self._track(free, p)
            if t is None:
                t = {"seen": deque(maxlen=MEMORY), "here": deque([True], maxlen=MEMORY), "missed": 0}
                self.tracks.append(t)
            t["part"] = p
            t["seen"].append((counts.group(p), p))
        for w in waiting:
            if (t := self._track(free, w)) is not None:
                t["part"] = {**t["part"], **{k: w[k] for k in ("mask", "centre_mm", "cell", "confidence")}}
        for t in free:
            t["missed"] += 1
            t["here"].append(False)
        self.tracks = [t for t in self.tracks if t["missed"] < GONE]
        return self.result()

    def result(self):
        """The parts as last seen, each with the size its sightings agree on. Parts seen in under half the frames are left out."""
        return [self._decide(t) for t in self.tracks if sum(t["here"]) >= max(2, 0.5 * len(t["here"]))]

    @staticmethod
    def _decide(t):
        n = Counter(g for g, _ in t["seen"])
        sized = [(g, k) for g, k in n.most_common() if g[0]]
        rivals = sum(k for _, k in sized[1:])
        misfits = n["", counts.MISFIT]
        # A sighting that is only unsure is no evidence against a size.
        said = sum(k for _, k in sized) + misfits
        blank = sum(g == ("", counts.UNCERTAIN) and p["measure"] is None for g, p in t["seen"])
        if sized and sized[0][1] >= max(MIN_VOTES, MIN_SHARE * said) and rivals <= 0.2 * sized[0][1]:
            win = sized[0][0]
        elif not sized and misfits >= MISFIT_VOTES:
            win = ("", counts.MISFIT)
        elif not sized and len(t["seen"]) >= DOUBT and blank > 0.6 * len(t["seen"]):
            return {**t["part"], "kind": "object", "measure": None, "size": None, "length": None, "flag": UNKNOWN}
        elif not sized and n["", counts.UNCERTAIN] >= MIN_VOTES:
            win = ("", counts.UNCERTAIN)
        else:
            return {**t["part"], "size": None, "length": None, "flag": WAITING}
        # Show the last sighting that voted for the winner, at the part's latest place, with the middle
        # value of what all of them measured.
        won = [p for g, p in t["seen"] if g == win]
        p, m = won[-1], won[-1]["measure"]
        if m is not None and win[0]:
            seen = {q: [v["measure"][q] for v in won if v["measure"] and v["measure"].get(q)] for q in ("d", "L", "d1", "d2", "s") if m.get(q)}
            m = {**m, **{q: float(np.median(v)) for q, v in seen.items()}}
        return {**p, "measure": m, **{k: t["part"][k] for k in ("mask", "centre_mm", "cell")}}


class Others:
    """The things on the sheet that are no parts, kept steady from look to look."""

    def __init__(self):
        self.seen, self.turn = [], 0  # [[object, looks it was seen in, looks missed in a row]]

    def update(self, top, spots, parts, tray):
        """Every few frames look again; returns the objects seen at least twice."""
        self.turn += 1
        if self.turn % LOOK_EVERY == 1:
            strange = [p["centre_mm"] for p in parts if p["flag"] == UNKNOWN]  # the network's own mistakes hide nothing
            masks = [q["mask"] for q in spots if not any(np.linalg.norm(q["centre_mm"] - c) < SAME_PART for c in strange)]
            new = objects.find(top, masks, tray)
            for t in self.seen:
                i = next((i for i, o in enumerate(new) if self.same(t[0], o)), None)
                t[:] = [t[0], t[1], t[2] + 1] if i is None else [new.pop(i), t[1] + 1, 0]
            self.seen = [t for t in self.seen if t[2] < 2] + [[o, 1, 0] for o in new]
        return [o for o, n, _ in self.seen if n > 1]

    @staticmethod
    def same(a, b):
        p, q = a["mask"][::8, ::8] > 0, b["mask"][::8, ::8] > 0
        return (p & q).sum() > 0.3 * min(p.sum(), q.sum())


def merge(parts, others):
    """Parts and other objects, without the network's sightings on one of the objects."""
    def on(p):
        q = p["mask"][::8, ::8] > 0
        return any((q & (o["mask"][::8, ::8] > 0)).sum() > 0.5 * q.sum() for o in others)
    return [p for p in parts if p["size"] or not on(p)] + others


def without_bars(frame, black=16):
    """The frame without the black bars a phone held upright gets at its sides.

    With the bars, the frame's size would say nothing about the lens's angle of view.
    """
    cols, rows = frame[::8].max(axis=2) > black, frame[:, ::8].max(axis=2) > black  # every 8th line is enough
    xs, ys = np.flatnonzero(cols.mean(axis=0) > 0.05), np.flatnonzero(rows.mean(axis=1) > 0.05)
    if not len(xs) or not len(ys):
        return frame
    return frame[ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1]


def video_focal(f35, shape):
    """Focal length in px of a video frame. f35 is meant for a 4:3 photo's diagonal; video is cut out of its middle,
    as long as the photo or, on a phone's screen, as wide as fits, so the frame's long side tells the scale."""
    long = max(shape[:2])
    return focal_px(f35, (0.75 * long, long))


def keep_clear(tray):
    """(x, y, w, h) of every marker in the tray's picture, and of its lowest 8 mm, where the page ends."""
    w, h = (round(v * tray["px_per_mm"]) for v in tray["page"])
    edge = round(8 * tray["px_per_mm"])
    return [(0, h - edge, w, edge)] + [cv2.boundingRect(np.round(marker_corners_mm(tray, i) * tray["px_per_mm"]).astype(np.int32)) for i in tray["markers"]]


def bend(H, found, tray):
    """How far in mm the worst corner of the found markers lies from its place on the sheet."""
    src, dst = correspondences(found, tray)
    return np.linalg.norm(apply_homography(H, src) - dst, axis=1).max()


def whole_sheet(found, shape, tray):
    """True if the frame shows all four markers, or three and the place of the fourth, which a button may cover."""
    if len(found) < len(tray["markers"]) - 1:
        return False
    H = np.linalg.inv(ransac_homography(*correspondences(found, tray), INLIER_MM)[0])
    for i in set(tray["markers"]) - set(found):
        c = apply_homography(H, marker_corners_mm(tray, i))
        if (c < 0).any() or (c > np.array(shape[1::-1]) - 1).any():
            return False
    return True


def under(parts, H, hidden, tray, top):
    """The parts, or what may be parts, that don't lie under hidden, a polygon in the frame; its place is outlined on the tray's picture top."""
    s = tray["px_per_mm"]
    q = np.round(apply_homography(H, np.asarray(hidden, float)) * s).astype(np.int32)
    area = cv2.fillConvexPoly(np.zeros(top.shape[:2], np.uint8), q, 255)
    kept = [p for p in parts if (area[::4, ::4][p["mask"][::4, ::4] > 0] > 0).mean() < 0.5]
    cv2.polylines(top, [q], True, (170, 170, 170), 3, cv2.LINE_AA)
    return kept


def examine(frame, pipe, votes, cal=None, f35=ONE_X, hidden=None, budget=None, others=None):
    """(top-down view or None, voted parts, message) for one frame.

    cal is used for frames of the size it was made for; for others the focal length comes from f35.
    hidden is a polygon in the frame where the phone's own buttons lie: what is found there is no part.
    budget is how many seconds to measure for, at least one part; None measures all of them.
    others is an Others, to look for things that are no parts too.
    pipe.markers holds the markers that were found.
    """
    frame = without_bars(frame) if hidden is None else frame
    pipe.cal = cal if cal is not None and tuple(cal["size"]) == frame.shape[1::-1] else None
    if frame.mean() < DARK:
        return None, [], "The picture is black: start the camera on the phone and uncover the lens"
    found = pipe.markers = detect_markers(frame, pipe.tray)
    if not whole_sheet(found, frame.shape, pipe.tray):
        return None, [], f"{len(found)} of {len(pipe.tray['markers'])} markers visible: get the whole tray in the picture"
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    side = np.mean([np.linalg.norm(c[1] - c[0]) for c in found.values()]) / pipe.tray["marker_size"][0]
    if max(edge_blur(gray, c) for c in found.values()) / side > MAX_BLUR_MM:
        return None, [], "Blurred: hold the camera still"
    try:
        if bend(ransac_homography(*correspondences(found, pipe.tray), INLIER_MM)[0], found, pipe.tray) > MAX_BEND:
            return None, [], "Hold still, with the sheet flat and all four markers fully in the picture"
        top, spots, *_ = pipe.look(frame, video_focal(f35, frame.shape), found)
    except (TrayNotFound, ValueError) as e:
        return None, [], str(e)
    if hidden is not None:
        spots = under(spots, pipe.H, hidden, pipe.tray, top)
    begun = time.perf_counter()
    parts, waiting, end = [], [], begun + (budget or 0)
    for i, spot in enumerate(votes.order(spots)):
        if budget is not None and i and time.perf_counter() > end and spot["kind"] != "nut":
            waiting.append(spot)
            continue
        votes.note(spot)
        if (part := pipe.examine(spot)) is not None:
            parts.append(part)
    pipe.took["measure"] = time.perf_counter() - begun
    hint = ("Turn the phone sideways and fill the picture with the tray for better sizes" if side < MIN_PX_PER_MM else
            "Too coarse for most washers: move closer, or take a photo of them" if side < WASHER_PX_PER_MM else "")
    shown = votes.add(parts, waiting)
    if others is not None:
        begun, things = time.perf_counter(), others.update(top, spots, shown, pipe.tray)
        if hidden is not None:
            things = under(things, pipe.H, hidden, pipe.tray, top)
        shown = merge(shown, things)
        pipe.took["objects"] = time.perf_counter() - begun
    return top, shown, hint


class Saver:
    """Says when there is a new result to save.

    That is once everything on the sheet is decided and has stayed the same
    for a moment, or after PATIENCE if something can't be decided. The same
    arrangement is saved again only after the sheet was out of the picture.
    """

    def __init__(self):
        self.now, self.since, self.saved, self.number = None, 0.0, None, 0

    @staticmethod
    def key(p):
        if p["flag"] == UNKNOWN:
            return "object"
        return "undecided" if not p["size"] and needs_reshoot(p["flag"]) else (p["kind"], p["size"])

    def result(self, parts):
        return [(self.key(p), p["centre_mm"]) for p in parts]

    @staticmethod
    def same(a, b):
        """True if both results hold the same things, at about the same places."""
        if a is None or b is None or len(a) != len(b):
            return False
        left = list(b)
        for key, place in a:
            far = SHIFTED if key == "object" else MOVED
            i = next((i for i, (g, c) in enumerate(left) if g == key and np.linalg.norm(c - place) < far), None)
            if i is None:
                return False
            del left[i]
        return True

    def due(self, parts, t):
        """Call it often with what is on screen and the time."""
        result = self.result(parts)
        if not result:
            self.away()  # a cleared sheet: whatever is laid on it next is new
            return False
        if not self.same(self.now, result):
            self.now, self.since = result, t
        unsure = any(k == "undecided" for k, _ in result) or any(p.get("edge") for p in parts)
        return t - self.since >= (PATIENCE if unsure else SETTLED) and not self.same(self.saved, result)

    def done(self, parts):
        self.saved, self.number = self.result(parts), self.number + 1

    def away(self):
        """The sheet has left the picture: what comes next is new, even if it looks the same."""
        self.now = self.saved = None


def slant(corners, pattern=calibrate.PATTERN):
    """How unequal opposite sides of the board look: 0 from straight above, more the further it is tilted."""
    c = corners.reshape(pattern[1], pattern[0], 2)
    a, b, d, e = c[0, 0], c[0, -1], c[-1, -1], c[-1, 0]
    top, right, bottom, left = (np.linalg.norm(p - q) for p, q in ((a, b), (b, d), (d, e), (e, a)))
    return max(abs(np.log(top / bottom)), abs(np.log(left / right)))


class Board:
    """Collects different views of the checkerboard from the video, then calibrates (Zhang 2000)."""

    def __init__(self, path):
        self.path, self.views, self.last, self.flat, self.cal = Path(path), [], [], 0, None

    def add(self, frame):
        """Look at one frame; returns what to tell the user."""
        ask = f"Calibrating {len(self.views)} of {BOARD_VIEWS}: "
        frame = without_bars(frame)
        small = cv2.cvtColor(cv2.resize(frame, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        # Looking for a board that isn't there takes long at full size.
        if not cv2.findChessboardCornersSB(small, calibrate.PATTERN)[0]:
            return ask + "show the whole checkerboard"
        c = calibrate.find_corners(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        if c is None:
            return ask + "hold still"
        # The board looks the same turned by 180 degrees, so compare in a fixed order.
        c = c if c[0].sum() < c[-1].sum() else c[::-1]
        if any(np.linalg.norm(c - k, axis=1).mean() < 0.025 * frame.shape[1] for k in self.last):
            return ask + "tilt or move the phone to a new angle, reach the corners of the picture too"
        # Views from straight above say almost nothing about the focal length.
        if slant(c) < 0.04:
            if self.flat >= BOARD_VIEWS // 3:
                return ask + "tilt the phone more, so that one side of the board looks smaller"
            self.flat += 1
        self.last.append(c)
        self.views.append(frame.copy())
        if len(self.views) < BOARD_VIEWS:
            return f"Calibrating {len(self.views)} of {BOARD_VIEWS}: got it, now another angle"
        cal = calibrate.calibrate((str(i), v) for i, v in enumerate(self.views))
        self.views, self.last, self.flat = [], [], 0
        if cal["rms"] > MAX_RMS:
            return f"Calibration was too rough ({cal['rms']:.2f} px off): lay the board flat, hold still, starting again"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        calibrate.save(self.path, cal)
        self.cal = cal
        return f"Calibrated, {cal['rms']:.2f} px off. Saved for this camera"


def calibration_file(name):
    """Every camera keeps its own calibration."""
    return ROOT / "calib" / f"live_{re.sub(r'[^a-z0-9]+', '_', name.lower()).strip('_')}.npz"


class Examiner:
    """Measures the newest frame over and over in the background, so the picture on screen stays smooth."""

    def __init__(self, camera, pipe, f35=ONE_X):
        self.camera, self.pipe, self.votes, self.others, self.f35 = camera, pipe, Votes(), Others(), f35
        self.view, self.parts, self.message, self.seconds, self.done, self.frames = None, [], "Starting", 0.0, 0, 0
        self.shot = None  # (tray, parts, frame) that view was made from
        self.viewed = 0.0  # when view was made
        self.markers, self.found_at = {}, 0.0  # the markers in the last frame, and when they were found
        self.running, self.error, self.board = True, None, None
        path = calibration_file(camera.name)
        self.cal = calibrate.load(path) if path.exists() else None
        self.thread = threading.Thread(target=self._work, daemon=True)
        self.thread.start()

    def _work(self):
        last = 0
        try:
            while self.running:
                if self.camera.number == last:
                    time.sleep(0.005)
                    continue
                last, t0, votes, others, frame = self.camera.number, time.perf_counter(), self.votes, self.others, self.camera.frame
                if (board := self.board) is not None:
                    self.message = board.add(frame)
                    if board.cal is not None:
                        self.cal, self.board = board.cal, None
                        self.restart()
                        time.sleep(3)  # leaves the result on screen
                    continue
                self.frames += 1
                if self.frames % 10 == 0 and self.seen_mirrored(frame):
                    self.camera.mirrored = not self.camera.mirrored
                    continue
                top, parts, message = examine(frame, self.pipe, votes, self.cal, self.f35, self.camera.hidden, BUDGET, others)
                self.markers, self.found_at = self.pipe.markers, time.time()
                if votes is not self.votes:
                    continue  # started again meanwhile
                if top is None and self.viewed and time.time() - self.viewed > AWAY and votes.tracks:
                    self.votes, self.others = Votes(), Others()  # the next thing shown starts afresh; the last result stays on screen
                if len(self.markers) < 3 and self.frames % 5 == 0:
                    self.whole_screen()
                if top is not None:
                    view = annotate(top, parts, counts.count(parts, self.pipe.sizes), brief=True, shrink=SHRINK, avoid=keep_clear(self.pipe.tray))
                    self.view, self.parts, self.shot, self.viewed = view, parts, (top, parts, frame), time.time()
                    took = time.perf_counter() - t0
                    self.seconds = 0.8 * self.seconds + 0.2 * took if self.seconds else took  # a steady number to read
                    self.done += 1
                self.message = message
        except Exception as e:
            self.error = e

    def seen_mirrored(self, frame):
        """True if the markers can only be read the other way round: webcam apps can mirror their picture."""
        def count(img):
            return len(detect_markers(img, self.pipe.tray))
        return count(frame) == 0 and count(cv2.flip(frame, 1)) >= 3

    def whole_screen(self):
        """Stop cutting the camera's picture out of the phone's screen if that is what hides the markers."""
        s = self.camera.screen
        if s is not None and s.place and len(detect_markers(self.camera.raw, self.pipe.tray)) >= 3:
            s.whole, s.place = True, None

    def calibrate(self):
        """Start calibrating, or stop if it is running."""
        self.board = Board(calibration_file(self.camera.name)) if self.board is None else None

    def restart(self):
        self.votes, self.others, self.view, self.parts, self.shot = Votes(), Others(), None, [], None

    def speed(self):
        steps = ", ".join(f"{k} {1000 * v:.0f}" for k, v in self.pipe.took.items())
        return f"Speed: {1 / self.seconds:.1f} FPS; last frame in ms: {steps}; of the network on the chip {1000 * getattr(self.pipe.segmenter, 'chip', 0):.0f}"

    def save(self, out):
        """Save what is on screen, at full size; returns the result's path."""
        top, parts, frame = self.shot
        return save(out, annotate(top, parts, counts.count(parts, self.pipe.sizes), brief=True, avoid=keep_clear(self.pipe.tray)), parts, self.pipe.sizes, frame)

    def close(self):
        self.running = False
        self.thread.join(10)


def aim(frame, tray, bars=True, found=None):
    """The camera's picture with help for aiming: found markers outlined, and how much detail the tray gets.

    bars=False keeps black edges: a phone's screen that shows no camera picture is easier to recognise whole.
    found is the markers' corners, if they are known already.
    """
    pic = (without_bars(frame) if bars else frame).copy()
    found = detect_markers(pic, tray) if found is None else found
    for c in found.values():
        cv2.polylines(pic, [np.round(c).astype(np.int32)], True, (0, 220, 0), 4, cv2.LINE_AA)
    detail = np.mean([np.linalg.norm(c[1] - c[0]) for c in found.values()]) / tray["marker_size"][0] if found else 0
    return pic, len(found), detail


def screen(pic, markers, detail, view, message, height=640, right="", old=False, stamp="Last result, not live"):
    """The camera's picture on the left, the result on the right, aiming help and the message on a bar above."""
    def fit(img, w):
        k = min(w / img.shape[1], height / img.shape[0])
        img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
        out = np.full((height, w, 3), 40, np.uint8)
        y, x = (height - img.shape[0]) // 2, (w - img.shape[1]) // 2
        out[y:y + img.shape[0], x:x + img.shape[1]] = img
        return out
    if old and view is not None:  # stamp says what the dimmed result is
        view = cv2.addWeighted(view, 0.45, np.full_like(view, 40), 0.55, 0)
        cv2.putText(view, stamp, (40, 90), cv2.FONT_HERSHEY_SIMPLEX, 2.4, (0, 0, 0), 14, cv2.LINE_AA)
        cv2.putText(view, stamp, (40, 90), cv2.FONT_HERSHEY_SIMPLEX, 2.4, (90, 200, 255), 5, cv2.LINE_AA)
    # Until there is a result the camera's picture gets the whole width, which helps with aiming.
    body = np.hstack([fit(pic, 640), fit(view, 840)]) if view is not None else fit(pic, 1480)
    bar = np.full((84, body.shape[1], 3), 40, np.uint8)
    good, bad = (90, 230, 90), (60, 160, 255)
    enough = detail >= MIN_PX_PER_MM

    def put(text, x, y, colour):
        cv2.putText(bar, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, colour, 2, cv2.LINE_AA)
    put(f"Markers {markers} of 4", 12, 32, good if markers == 4 else bad)
    put(f"Detail {detail / MIN_PX_PER_MM:.0%}" + ("" if enough else ": move closer or turn the phone sideways"), 230, 32,
        good if enough else bad)
    put(right, body.shape[1] - 12 - cv2.getTextSize(right, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0][0], 32, (190, 190, 190))
    put(message, 12, 68, (255, 255, 255))
    return np.vstack([bar, body])


def save(out, view, parts, sizes, photo=None):
    """Write the result and, in the folder details, its tables and the camera's own picture; returns the result's path."""
    out = Path(out)
    more = out / "details"
    more.mkdir(parents=True, exist_ok=True)
    name = time.strftime("%Y%m%d_%H%M%S")
    cv2.imwrite(str(out / f"{name}.jpg"), view, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if photo is not None:
        cv2.imwrite(str(more / f"{name}_photo.jpg"), photo, [cv2.IMWRITE_JPEG_QUALITY, 97])
    for end, fields, data in (("measurements", FIELDS, rows(name, parts)),
                              ("counts", counts.FIELDS, counts.rows(name, counts.count(parts, sizes)))):
        with open(more / f"{name}_{end}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(data)
    return out / f"{name}.jpg"


def start(wanted):
    """Open the camera asked for: (Camera, its number or file)."""
    if wanted == "auto" and sys.platform == "darwin":
        print("Looking for the iPhone", flush=True)
    found = find_iphone() if wanted == "auto" else cameras()
    print("Cameras: " + (", ".join(f"{i} {n}" for i, n in found) or "names can't be read here"), flush=True)
    source, name = choose(wanted, found)
    if wanted == "auto" and found and not is_iphone(name):
        print(f"{IPHONE_HELP}\nUsing {name} until the iPhone turns up.\n", flush=True)
    print(f"Camera: {name}", flush=True)
    return Camera(source, name), source


def main(argv=None):
    ap = argparse.ArgumentParser(prog="visiongauge.live", description=__doc__.split("\n\n")[0])
    ap.add_argument("--camera", default="auto", help="auto (the iPhone if there is one), a number, part of a name, or a video file")
    ap.add_argument("--list", action="store_true", help="look for cameras for a while, list them and quit")
    ap.add_argument("--out", default=str(ROOT / "results" / "for_report" / "1_live_view"))
    ap.add_argument("--model", default=str(ROOT / "models" / "best.pt"))
    ap.add_argument("--f35", type=float, help="35 mm equivalent focal length of an uncalibrated camera")
    ap.add_argument("--seconds", type=float, help="stop, save and quit after this long, without a window")
    args = ap.parse_args(argv)

    if not allow_camera():
        raise SystemExit("No camera access. Open System Settings > Privacy & Security > Camera, switch on the program"
                         " you started this from (usually Terminal), and start it again")
    if args.list:
        print("\n".join(f"{i}  {n}" for i, n in find_iphone()) or "the names can't be read here: try --camera 0, 1, 2")
        return

    from .segment import Segmenter
    tray, sizes = load_tray(), load_sizes()
    pipe = Pipeline(tray, sizes, None, Segmenter(args.model, tray, imgsz=LIVE_SIZE, fast=True), height=True, sharp=SHARP, video=True)

    def begin(wanted):
        camera, source = start(wanted)
        return camera, source, Examiner(camera, pipe, args.f35 or (IPHONE_X if is_iphone(camera.name) else ONE_X))
    camera, source, work = begin(args.camera)
    sys.setswitchinterval(0.0005)  # the window's thread must not hold up the measuring one
    saver, shown = Saver(), None  # shown is what the window holds, to draw it only when something changes
    title, begun, said, note = "VisionGauge live", time.time(), None, ("", 0)
    heard, since = "", 0.0  # the counts now, and since when
    aimed, seen, aimed_at = None, None, 0.0  # the last help for aiming, the frame it was made from, and when
    timed = False  # whether the speed has been printed
    frame = None
    tried = 0.0  # when the phone was last connected again
    told = None  # the camera whose picture size is printed
    waiting, looked = args.camera == "auto" and sys.platform == "darwin", time.time()  # for the iPhone
    asked, trouble = 0.0, cable_help(None)  # when the cable was last checked, and what to do about it
    print(f"Network: {pipe.segmenter.runs_on}", flush=True)
    print("every new arrangement is saved by itself, no restart needed; space saves now, r starts again, b calibrates, c changes camera, q quits", flush=True)
    if args.seconds is None:
        cv2.namedWindow(title, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(title, 1332, 652)
        if STAY_ON_TOP:
            cv2.setWindowProperty(title, cv2.WND_PROP_TOPMOST, 1)
    try:
        while args.seconds is None or time.time() - begun < args.seconds:
            if work.error:
                raise work.error
            line = ", ".join(f"{counts.name(k, s)} {c}" for k, s, c in counts.count(work.parts, sizes) if c)
            if line != heard:
                heard, since = line, time.time()
            if line and line != said and time.time() - since > STEADY:
                said = line
                print(line, flush=True)
            if args.seconds is not None:
                time.sleep(0.03)
                continue
            waiting = waiting and not is_iphone(camera.name)
            if waiting and time.time() - looked > 2:
                looked = time.time()
                if any(is_iphone(n) for _, n in look_again()):
                    print("The iPhone is here, switching to it", flush=True)
                    work.close()
                    camera.close()
                    before = source
                    try:
                        camera, source, work = begin("auto")
                    except SystemExit as e:
                        print(e, flush=True)
                        waiting = False
                        camera, source, work = begin(str(before))
                elif time.time() - asked > 6:
                    asked, cable = time.time(), on_cable()
                    if cable_help(cable) != trouble:
                        trouble = cable_help(cable)
                        print(trouble, flush=True)
            if time.time() - aimed_at > AIM_EVERY:
                frame, aimed_at = camera.frame, time.time()
            if work.done >= 30 and not timed:
                timed = True
                print(work.speed(), flush=True)
            if isinstance(source, int) and camera.silent > RECONNECT[0] and time.time() - tried > RECONNECT[1]:
                # A phone that was locked or unplugged can stop sending for good; a fresh connection brings it back.
                print("The phone stopped sending its picture, connecting again", flush=True)
                work.close()
                camera.close()
                try:
                    camera, source, work = begin(args.camera)
                    waiting = args.camera == "auto" and sys.platform == "darwin"
                except SystemExit as e:
                    print(e, flush=True)
                tried = time.time()
            if frame is None or camera.silent > 3:
                note = ("No picture from the phone: unlock it, open its Camera app or replug it; c: next camera", time.time() + 1)
            message = work.message or "Every new arrangement is saved by itself   space: save now   r: start again   b: calibrate   q: quit"
            if camera.screen and ("0 of 4" in message or "black" in message):
                message = ("Ready for the next one: change the parts and hold the phone above the sheet again" if saver.number else
                           "No markers in the picture: open Camo or Camera on the iPhone at 1x and hold it above the sheet")
            if frame is not None and camera.name != told:
                told = camera.name
                print(f"Picture: {frame.shape[1]} x {frame.shape[0]}", flush=True)
            if waiting:
                message = trouble
            message = note[0] if time.time() < note[1] else message
            speed = f"{1 / work.seconds:.1f} FPS  " if work.seconds else ""
            right = f"{saver.number} saved   " * bool(saver.number) + speed + ("calibrated" if work.cal is not None else "not calibrated")
            blank = np.full((360, 640, 3), 40, np.uint8)
            if frame is None:
                aimed = blank, 0, 0
            elif aimed is None or frame is not seen:
                fresh = time.time() - work.found_at < FRESH
                aimed, seen = aim(frame, tray, bars=camera.screen is None, found=work.markers if fresh else None), frame
            old = work.view is not None and time.time() - work.viewed > OLD
            if work.viewed and time.time() - work.viewed > AWAY:
                saver.away()
            shot = work.shot
            if shot is not None and not old and saver.due(shot[1], time.time()):
                saver.done(shot[1])
                name = work.save(args.out).name
                print(f"Saved picture {saver.number}: {name}", flush=True)
                note = (f"Saved picture {saver.number}. Change the parts for the next one, no restart needed", time.time() + 4)
            now = aimed, work.view, (message, right, old)
            if shown is None or now[0] is not shown[0] or now[1] is not shown[1] or now[2] != shown[2]:
                shown = now
                cv2.imshow(title, screen(*aimed, now[1], message, right=right, old=old,
                                         stamp="Ready for the next one" if saver.number else "Last result, not live"))
            key = cv2.waitKey(15) & 0xFF
            if key in (ord("q"), 27) or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord("r"):
                work.restart()
                saver.away()
            if key == ord("b"):
                work.calibrate()
            if key == ord("c") and isinstance(source, int):
                waiting = False  # chosen by hand
                numbers = [i for i, _ in cameras()] or [0, 1, 2]
                following = numbers[(numbers.index(source) + 1) % len(numbers)] if source in numbers else numbers[0]
                work.close()
                camera.close()
                try:
                    camera, source, work = begin(str(following))
                except SystemExit as e:
                    print(e, flush=True)
                    camera, source, work = begin(str(source))
            if key in (ord(" "), ord("s")):
                if work.shot is not None:
                    saver.done(work.shot[1])
                    print(f"Saved picture {saver.number}: {work.save(args.out).name}", flush=True)
                    note = (f"Saved picture {saver.number}", time.time() + 3)
                else:
                    note = ("Nothing measured yet: get all four markers in the picture first", time.time() + 3)
        if args.seconds is not None:
            print(f"{work.done} frames measured, the last in {work.seconds:.2f} s; {work.message}")
            if work.shot is not None:
                print(f"Saved {work.save(args.out)}")
    finally:
        work.close()
        if work.seconds:
            print(work.speed(), flush=True)
        camera.close()
        if args.seconds is None:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
