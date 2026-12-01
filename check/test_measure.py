"""
checks for measure.width, on curves where the answer is known.

"""
import numpy as np

from iofs import bank, measure


def test_width():
    assert measure.width([0, 1, 2, 3, 2, 1, 0]) == (3, 3.0)
    assert measure.width(np.array([0, 1, 2, 3, 2, 1, 0]) + 5, base=5) == (3, 3.0)
    # the far flank is never seen
    _, width = measure.width([0, 1, 2, 3])
    assert np.isnan(width)
    # the near flank is never seen
    _, width = measure.width([3, 2, 1, 0])
    assert np.isnan(width)
    lag = np.arange(60)
    # a gaussian with sigma 4
    gaussian = np.exp(-(lag - 30) ** 2 / 32)
    _, width = measure.width(gaussian)
    assert abs(width - 4 * bank.FWHM) < 0.05


def test_first_crossing():
    # half height is 5, and the right side dips to 4, bounces back to 6 and then falls, so the edge is the first dip
    # (between 7 and 4)
    peak, width = measure.width([0, 0, 0, 7, 10, 7, 4, 6, 3, 2])
    assert peak == 4 and np.isclose(width, (6 - 1 / 3) - (2 + 5 / 7))


def test_given_peak():
    curve = [0, 2, 4, 2, 0, 0, 6, 0]
    # the field is measured around the highest point
    assert measure.width(curve) == (6, 1.0)
    # the field is measured around the peak found on the other half
    assert measure.width(curve, peak=2) == (2, 2.0)
    # the height at the peak is not above base
    _, width = measure.width([1, 0, 3, 0], peak=1)
    assert np.isnan(width)


def test_missing_data():
    nan = np.nan
    # the data runs out before half height
    _, width = measure.width([0, 1, 2, 3, nan, 1, 0])
    assert np.isnan(width)
    # a gap beyond the edge doesn't matter
    assert measure.width([0, 1, 2, 3, 1, nan]) == (3, 2.25)