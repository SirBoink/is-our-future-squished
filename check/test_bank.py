"""
Banks and fixed-width controls: definitions, and the isolated-reward ground truth (for the width experiment).

"""
import numpy as np

from squish import bank, measure

KS = (1, 2, 4, 8)  # k values supported by bank.rates


def isolated(k, n=300):
    s = bank.rates(k)
    f = np.zeros(n)
    f[0] = 1
    return bank.post(bank.past(f, s), s, k)


def test_isolated_reward():
    lag = np.arange(300)[:, None]
    for k in KS:
        R, tau = isolated(k)
        A = lag ** k * np.exp(-k * lag / tau)
        assert np.abs(R / R.max(0) - A / A.max(0)).max() < 0.05, k
        assert np.allclose(tau, isolated(1)[1]), k  # same cells for every k
    assert np.isclose(tau.min(), 2) and np.isclose(tau.max(), 30)


def test_bank_width_scales_with_lag():
    for k in KS:
        R, tau = isolated(k)
        ratio = np.array([measure.width(r)[1] for r in R.T]) / tau
        far = tau >= 8  # below this, integer lags coarsen the width
        assert ratio[far].std() / ratio[far].mean() < 0.02, k


def test_future_matches_definition():
    rng = np.random.default_rng(0)
    s = np.geomspace(0.05, 2, 9)
    f = rng.random((20, 3))
    G = bank.future(f, s)
    for t in range(20):
        brute = sum(np.exp(-s * tau) * f[t + tau, :, None] for tau in range(1, 20 - t))
        assert np.allclose(G[t], brute)


def test_fixed_matches_definition():
    rng = np.random.default_rng(0)
    f = rng.random((40, 3))
    tau, sigma = np.array([2.0, 7.5, 12.0]), 1.5  # truncation at lag 27 < 40 is exercised
    P, F = bank.fixed_past(f, tau, sigma), bank.fixed_future(f, tau, sigma)
    for t in range(40):
        assert np.allclose(P[t], sum(f[t - j, :, None] * np.exp(-(j - tau) ** 2 / 4.5) for j in range(1, t + 1)))
        assert np.allclose(F[t], sum(f[t + j, :, None] * np.exp(-(j - tau) ** 2 / 4.5) for j in range(1, 40 - t)))


def test_control_isolated_reward():
    f = np.zeros(300)
    f[0] = 1
    for k in KS:
        R, tau = isolated(k)
        wb = np.array([measure.width(r)[1] for r in R.T])
        mid = np.argmin(np.abs(np.log(tau) - np.log(tau).mean()))
        for rule, target in [("mid", wb[mid]), ("mean", wb.mean())]:
            sigma = bank.control_sigma(k, bank.rates(k), rule)
            assert np.isclose(bank.FWHM * sigma, target), (k, rule)
            peak, wc = np.array([measure.width(c) for c in bank.fixed_past(f, tau, sigma).T]).T
            assert (peak == np.round(tau)).all(), (k, rule)
            intact = tau - bank.FWHM * sigma / 2 > 1  # near flank not cut by the silent lag 0
            assert np.allclose(wc[intact], bank.FWHM * sigma, rtol=0.02), (k, rule)
            assert (wc[~intact] < bank.FWHM * sigma).all(), (k, rule)