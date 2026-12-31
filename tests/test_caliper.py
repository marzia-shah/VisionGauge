import numpy as np

from visiongauge.caliper import errors, leave_one_part_out, match, offsets, outcome
from visiongauge.sort import load_sizes


def test_leave_one_part_out_never_uses_the_part_itself():
    e = np.array([0.1, 0.3, -0.2, 0.0])
    p = np.array(["A", "A", "B", "C"])
    got = leave_one_part_out(e, p)
    # A is corrected by the median of B and C (-0.1), B by that of A and C (0.1), C by that of A and B (0.1).
    assert np.allclose(got, [0.2, 0.4, -0.3, -0.1])


def test_one_bad_photo_does_not_set_the_offset():
    e = np.array([-0.12, -0.11, -0.13, -6.2, -0.12, -0.10])
    p = np.array(list("AABBCC"))
    assert np.abs(leave_one_part_out(e, p)[[0, 1, 2, 4, 5]]).max() < 0.03


def test_constant_bias_is_removed():
    e = np.full(6, -0.12) + np.array([0.01, -0.01, 0.02, -0.02, 0.0, 0.0])
    p = np.array(list("AABBCC"))
    assert np.abs(leave_one_part_out(e, p)).mean() < 0.03 < np.abs(e).mean()


def _rows():
    calipers = [{"part_id": "B1", "kind": "bolt", "nominal": "M6", "length_mm": "25.1", "d_mm": "5.90", "d1_mm": "", "d2_mm": ""},
                {"part_id": "B2", "kind": "bolt", "nominal": "M8", "length_mm": "30.0", "d_mm": "7.85", "d1_mm": "", "d2_mm": ""},
                {"part_id": "W1", "kind": "washer", "nominal": "misfit", "length_mm": "", "d_mm": "", "d1_mm": "10.5", "d2_mm": "20.0"}]
    layout = [{"photo": "a.jpg", "cell": "1", "part_id": "B1"}, {"photo": "a.jpg", "cell": "2", "part_id": "B2"},
              {"photo": "a.jpg", "cell": "3", "part_id": "W1"}, {"photo": "b.jpg", "cell": "1", "part_id": "B2"}]
    blank = {"d_mm": "", "L_mm": "", "d1_mm": "", "d2_mm": "", "flag": ""}
    measured = [{**blank, "photo": "a.jpg", "cell": "1", "kind": "bolt", "d_mm": "5.78", "L_mm": "25.0"},
                {**blank, "photo": "a.jpg", "cell": "2", "kind": "bolt", "d_mm": "7.74", "L_mm": "30.1"},
                {**blank, "photo": "a.jpg", "cell": "3", "kind": "washer", "d1_mm": "10.4", "d2_mm": "20.1"}]
    return measured, layout, calipers


def test_match_and_errors():
    records = match(*_rows())
    assert [r["status"] for r in records] == ["found", "found", "found", "photo failed"]
    errs = errors(records)
    e, p = errs["bolt", "d"]
    assert np.allclose(e, [-0.12, -0.11]) and list(p) == ["B1", "B2"]
    assert offsets(errs) == {"bolt_d": -0.115, "bolt_L": 0.0}


def test_sorting_against_the_bag():
    sizes = load_sizes()
    records = match(*_rows())
    assert outcome(records[0], sizes) == "correct"
    assert outcome(records[2], sizes) == "correct"  # a misfit washer rejected as one
    assert outcome(records[3], sizes) == "missed"


def test_reshoot_is_flagged_and_left_out_of_the_errors():
    measured, layout, calipers = _rows()
    measured[0]["flag"] = "separate and re-shoot: a shank edge has gaps"
    records = match(measured, layout, calipers)
    assert outcome(records[0], load_sizes()) == "flagged"
    assert list(errors(records)["bolt", "d"][1]) == ["B2"]
