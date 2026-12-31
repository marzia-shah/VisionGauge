import pytest

from visiongauge.sort import classify, load_sizes, needs_reshoot

SIZES = load_sizes()


@pytest.mark.parametrize("d, L, expected", [
    (5.85, 30.2, ("M6", 30, "")),
    (3.80, 16.2, ("M4", 16, "")),
    (4.70, 20.0, ("M5", 20, "")),
    (7.80, 49.6, ("M8", 50, "")),
])
def test_bolt_sizes(d, L, expected):
    assert classify("bolt", {"d": d, "L": L}, SIZES) == expected


def test_bolt_between_sizes_is_flagged():
    size, _, flag = classify("bolt", {"d": 6.9, "L": 30}, SIZES)
    assert size is None and "fits no size" in flag


def test_odd_length_is_flagged():
    size, length, flag = classify("bolt", {"d": 5.9, "L": 27.5}, SIZES)
    assert (size, length) == ("M6", None) and "standard length" in flag


def test_washer_sizes():
    assert classify("washer", {"d1": 6.45, "d2": 11.9}, SIZES)[0] == "M6"


def test_m4_and_m5_do_not_overlap():
    assert classify("washer", {"d1": 4.35, "d2": 8.9}, SIZES)[0] == "M4"
    assert classify("washer", {"d1": 5.35, "d2": 9.9}, SIZES)[0] == "M5"
    assert classify("washer", {"d1": 4.9, "d2": 9.3}, SIZES)[0] in (None, "M5")
    assert classify("washer", {"d1": 4.89, "d2": 8.9}, SIZES)[0] is None
    assert classify("bolt", {"d": 4.4, "L": 20}, SIZES)[0] is None


def test_washer_with_wrong_hole_is_flagged():
    assert classify("washer", {"d1": 6.3, "d2": 10.0}, SIZES)[0] is None


def test_unmeasured_part_is_reshot():
    size, _, flag = classify("bolt", None, SIZES)
    assert size is None and needs_reshoot(flag)


def test_outline_gap_means_reshoot():
    sizes = {**SIZES, "outline": {"bolt_edges": 0.5, "bolt_head": 0.5, "bolt_tip": 0.5}}
    full = {"d": 5.85, "L": 30.0, "outline": {"edges": 1.0, "head": 1.0, "tip": 1.0}}
    assert classify("bolt", full, sizes)[0] == "M6"
    cut = {**full, "outline": {**full["outline"], "tip": 0.2}}
    size, _, flag = classify("bolt", cut, sizes)
    assert size is None and needs_reshoot(flag) and "tip" in flag


def test_washer_without_hole_is_reshot():
    assert needs_reshoot(classify("washer", {"d1": None, "d2": 12.0}, SIZES)[2])
