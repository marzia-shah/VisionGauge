import numpy as np
import pytest

from visiongauge.calibrate import calibrate
from visiongauge.synth import board_photo

SIZE = (1000, 750)
K = np.array([[800.0, 0, 505], [0, 800, 372], [0, 0, 1]])
DIST = np.array([-0.12, 0.05, 0, 0, 0])


@pytest.fixture(scope="module")
def result():
    rng = np.random.default_rng(4)
    views = [board_photo(rng, (K, DIST), size=SIZE)[0] for _ in range(12)]
    return calibrate((str(i), v) for i, v in enumerate(views))


def test_focal_length_within_one_percent(result):
    assert abs(result["K"][0, 0] / K[0, 0] - 1) < 0.01


def test_k1_recovered(result):
    assert abs(result["dist"][0] - DIST[0]) < 0.02


def test_reprojection_error_below_half_pixel(result):
    assert result["rms"] < 0.5
