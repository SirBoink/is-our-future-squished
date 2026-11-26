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