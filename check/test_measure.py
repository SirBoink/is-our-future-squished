"""
measure.width on curves with a known answer.

"""
import numpy as np

from squish import bank, measure


def test_width():
    assert measure.width([0, 1, 2, 3, 2, 1, 0]) == (3, 3.0)
    assert measure.width(np.array([0, 1, 2, 3, 2, 1, 0]) + 5, base=5) == (3, 3.0)
    assert np.isnan(measure.width([0, 1, 2, 3])[1])  # far flank never observed
    assert np.isnan(measure.width([3, 2, 1, 0])[1])  # near flank never observed
    lag = np.arange(60)
    assert abs(measure.width(np.exp(-(lag - 30) ** 2 / 32))[1] - 4 * bank.FWHM) < 0.05

def test_first_crossing():
    # half height 5: right side dips to 4, bounces to 6, then falls. The edge is the first dip (between 7 and 4).
    p, w = measure.width([0, 0, 0, 7, 10, 7, 4, 6, 3, 2])
    assert p == 4 and np.isclose(w, (6 - 1 / 3) - (2 + 5 / 7))


def test_given_peak():
    curve = [0, 2, 4, 2, 0, 0, 6, 0]
    assert measure.width(curve) == (6, 1.0)  # around the highest point
    assert measure.width(curve, peak=2) == (2, 2.0)  # around the peak found on the other half
    assert np.isnan(measure.width([1, 0, 3, 0], peak=1)[1])  # height at peak not above base


def test_missing_data():
    nan = np.nan
    assert np.isnan(measure.width([0, 1, 2, 3, nan, 1, 0])[1])  # data run out before half height
    assert measure.width([0, 1, 2, 3, 1, nan]) == (3, 2.25)  # gap beyond the edge doesn't matter