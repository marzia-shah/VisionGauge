import time

import cv2
import numpy as np
import pytest

from visiongauge import live
from visiongauge.annotate import name
from visiongauge.pipeline import Pipeline
from visiongauge.sort import RESHOOT, load_sizes
from visiongauge.synth import random_camera, tray_photo
from visiongauge.tray import load_tray


def part(size, x=50.0, y=60.0, flag=""):
    return {"kind": "bolt", "size": size, "length": 20 if size else None, "flag": flag, "mask": None, "measure": None,
            "confidence": 0.9, "centre_mm": np.array([x, y]), "cell": 1}


UNSURE = f"{RESHOOT}: not measured"


def run(*frames):
    votes = live.Votes()
    for f in frames:
        out = votes.add(f)
    return [(p["size"], p["flag"]) for p in out]


def test_one_frame_is_not_enough():
    assert run([part("M5")]) == []
    assert run([part("M5")], [part("M5")]) == [(None, live.WAITING)]


def test_size_needs_three_votes_and_survives_unsure_frames():
    assert run(*[[part("M5")]] * 3, [part(None, flag=UNSURE)]) == [("M5", "")]


def test_frames_that_disagree_give_no_size():
    assert run(*[[part("M5")], [part("M6")]] * 4) == [(None, live.WAITING)]


def test_unsure_frames_are_no_evidence_against_a_size():
    assert run(*[[part("M5")]] * 3, *[[part(None, flag=UNSURE)]] * 20) == [("M5", "")]


def test_misfit_needs_more_votes_and_can_outweigh_a_size():
    odd = part(None, flag="diameter 4.40 mm fits no size")
    assert run(*[[odd]] * 5)[0][1] == live.WAITING
    assert run(*[[odd]] * 6)[0][1] == odd["flag"]
    assert run(*[[part("M5")]] * 3, *[[odd]] * 12) == [(None, live.WAITING)]


def test_parts_are_followed_by_place():
    frames = [[part("M8", 50 + i), part("M5", 80 - i)] for i in range(4)]
    assert sorted(s for s, _ in run(*frames)) == ["M5", "M8"]


def test_removed_part_is_forgotten_and_a_flicker_never_counts():
    assert run(*[[part("M5")]] * 5, *[[]] * live.GONE) == []
    assert run([part("M5"), part("M8", 100)], *[[part("M5")]] * 3) == [("M5", "")]


def test_black_bars_are_cut_off():
    f = np.zeros((720, 1280, 3), np.uint8)
    f[:, 387:893] = 120
    assert live.without_bars(f).shape == (720, 506, 3)
    assert live.without_bars(f[:, 400:800]).shape == (720, 400, 3)


@pytest.mark.parametrize("value, said", [(0, "black"), (120, "0 of 4 markers")])
def test_says_what_is_wrong(value, said):
    pipe = Pipeline(load_tray(), load_sizes(), None, None, height=True)
    top, parts, message = live.examine(np.full((720, 1280, 3), value, np.uint8), pipe, live.Votes())
    assert top is None and parts == [] and said in message


def test_examiner_measures_a_video_and_saves(tmp_path):
    """The whole background loop with the Otsu baseline in place of the network, on a synthetic tray."""
    photo = tray_photo(np.random.default_rng(3), load_tray(), load_sizes(), random_camera(np.random.default_rng(3)))[0]
    frame = cv2.resize(photo, (960, 720), interpolation=cv2.INTER_AREA)
    w = cv2.VideoWriter(str(tmp_path / "v.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 10, (960, 720))
    for _ in range(300):
        w.write(frame)
    w.release()
    camera = live.Camera(str(tmp_path / "v.avi"))
    work = live.Examiner(camera, Pipeline(load_tray(), load_sizes()))
    end = time.time() + 25
    while work.done < 4 and time.time() < end and not work.error:
        time.sleep(0.05)
    work.close()
    camera.close()
    assert work.error is None and work.done >= 4 and work.parts
    pic, markers, detail = live.aim(frame, load_tray())
    assert markers == 4 and detail > 1
    assert live.screen(pic, markers, detail, work.view, "ok").shape == live.screen(pic, 0, 0, None, "ok").shape == (724, 1480, 3)
    saved = live.save(tmp_path / "out", work.view, work.parts, load_sizes())
    assert saved.exists() and len(list((tmp_path / "out" / "details").glob("*.csv"))) == 2


def spot(x, kind="bolt"):
    return {**part(None, x), "kind": kind}


def test_parts_take_turns_and_waiting_ones_keep_their_size():
    votes, spots = live.Votes(), [spot(50), spot(80), spot(110)]
    for _ in range(12):
        first, *rest = votes.order(spots)
        votes.note(first)
        out = votes.add([part("M5", first["centre_mm"][0])], rest)
    assert [p["size"] for p in out] == ["M5"] * 3
    assert [len(t["seen"]) for t in votes.tracks] == [4, 4, 4]
    assert votes.order([spot(140), *spots])[0]["centre_mm"][0] == 140  # something new comes first


def test_a_part_that_only_waits_is_not_shown_and_one_taken_away_goes():
    votes = live.Votes()
    assert votes.add([], [spot(50)]) == []
    for _ in range(3):
        votes.add([part("M5")])
    assert len(votes.add([], [part(None)])) == 1
    for _ in range(live.GONE):
        out = votes.add([], [])
    assert out == []


def test_the_size_shown_is_the_middle_of_what_was_measured():
    seen = [{**part("M5"), "measure": {"d": d, "L": 20.0}} for d in (4.8, 4.9, 5.3)]
    votes = live.Votes()
    for p in seen:
        out = votes.add([p])
    assert out[0]["measure"]["d"] == 4.9


def test_a_budget_measures_fewer_parts_a_frame_but_all_in_the_end():
    rng = np.random.default_rng(5)
    photo = tray_photo(rng, load_tray(), load_sizes(), random_camera(rng), shadows=False)[0]
    pipe, votes, full = Pipeline(load_tray(), load_sizes()), live.Votes(), live.Votes()
    for _ in range(3):
        want = live.examine(photo, pipe, full)[1]
    assert len(want) > 3
    assert len(live.examine(photo, pipe, votes, budget=0)[1]) == 0 and len(votes.tracks) == 1
    for _ in range(3 * len(want)):
        got = live.examine(photo, pipe, votes, budget=0)[1]
    assert sorted(str(p["size"]) for p in got) == sorted(str(p["size"]) for p in want)


def test_one_run_saves_every_new_arrangement_once():
    s, bolt = live.Saver(), part("M8")
    assert not s.due([bolt], 0) and not s.due([bolt], 1) and s.due([bolt], 3)
    s.done([bolt])
    assert not s.due([bolt], 9) and not s.due([part("M8", x=53)], 13)           # the same part, a little off
    assert not s.due([part("M8", x=90)], 40) and s.due([part("M8", x=90)], 43)  # moved
    s.done([part("M8", x=90)])
    assert not s.due([part("M6")], 50) and s.due([part("M6")], 53)
    s.done([part("M6")])
    s.away()  # the phone was put down and comes back over the same parts
    assert not s.due([part("M6")], 60) and s.due([part("M6")], 63)
    s.done([part("M6")])
    assert not s.due([], 70) and not s.due([part("M6")], 71) and s.due([part("M6")], 74)  # the sheet was cleared
    assert s.number == 4


def test_a_part_without_a_size_only_delays_saving():
    s, both = live.Saver(), [part("M8"), part(None, x=90, flag=live.WAITING)]
    assert not s.due(both, 0) and not s.due(both, 5) and s.due(both, live.PATIENCE + 1)
    hand = {**part(None, x=200, flag=live.UNKNOWN), "kind": "object", "edge": True}
    assert not s.due([part("M8"), hand], 20) and not s.due([part("M8"), hand], 25)
    pen = {**hand, "edge": False}
    s = live.Saver()
    assert not s.due([part("M8"), pen], 0) and s.due([part("M8"), pen], 3)


def test_what_can_never_be_measured_is_not_called_a_part():
    votes, pen = live.Votes(), part(None, flag=UNSURE)
    for _ in range(3):
        shown = votes.add([pen])
    assert shown[0]["flag"] != live.UNKNOWN  # too early
    for _ in range(5):
        shown = votes.add([pen])
    assert name(shown[0]) == "object not identified" and live.counts.total(live.counts.count(shown, load_sizes())) == 0
    for _ in range(3):  # a bolt that was hard to see at first
        shown = votes.add([{**part("M8"), "measure": {"d": 7.8, "L": 20.0}}])
    assert shown[0]["size"] == "M8"
