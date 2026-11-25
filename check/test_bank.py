"""
Past bank + Post readout match the analytic kernel for one isolated reward.

"""
import numpy as np

from squish import bank


def test_isolated_reward():
    k = 4
    s = np.geomspace(k / 40, k / 0.5, 76)  # ~40 rates per decade
    f = np.zeros(120)
    f[0] = 1
    R, tau = bank.post(bank.past(f, s), s, k)
    lag = np.arange(120)[:, None]
    A = lag ** k * np.exp(-k * lag / tau)
    keep = (tau >= 2) & (tau <= 30)
    assert np.abs(R / R.max(0) - A / A.max(0)).max(0)[keep].max() < 0.05


def test_future_matches_definition():
    rng = np.random.default_rng(0)
    s = np.geomspace(0.05, 2, 9)
    f = rng.random((20, 3))
    G = bank.future(f, s)
    for t in range(20):
        brute = sum(np.exp(-s * tau) * f[t + tau, :, None] for tau in range(1, 20 - t))
        assert np.allclose(G[t], brute)