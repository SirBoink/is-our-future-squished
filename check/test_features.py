"""
the learner's input: observations from a hand-made route, the shared cells, and the readouts at lag 0 and at
exact lags.

"""
import numpy as np

from iofs import features

ROUTE = ["C2", "C3", "D3", "D4"]  # up the numbers, along the letters, up the numbers


def test_observation():
    obs = features.observation(ROUTE)
    assert obs.shape == (4, 54)
    towers = obs[:, :49].argmax(axis=1)
    assert [features.TOWERS[index] for index in towers] == ROUTE

    headings = obs[:, 49:53]
    assert headings[0].sum() == 0  # the trial starts here, no move yet
    assert features.HEADINGS[headings[1].argmax()] == (0, 1)
    assert features.HEADINGS[headings[2].argmax()] == (1, 0)
    assert features.HEADINGS[headings[3].argmax()] == (0, 1)

    assert list(obs[:, 53]) == [0, 0, 0, 1]  # reward on the last step only


def test_grid():
    grid = features.make_grid(4)
    tau = np.sort(grid["tau"])
    assert len(tau) == 10
    assert np.isclose(tau[0], 2) and np.isclose(tau[-1], 30)
    ratios = tau[1:] / tau[:-1]
    assert ratios.std() / ratios.mean() < 0.02  # log-spaced
    assert list(grid["exact_lags"]) == [2, 3, 4, 5, 7, 9, 12, 16, 22, 30]


def test_readouts_at_lag_zero():
    grid = features.make_grid(4)
    obs = features.observation(ROUTE)
    for kind in ("bank", "exact", "fixed"):
        past, future = features.readouts(obs, grid, kind)
        assert np.allclose(past[0], 0), kind  # nothing before the first step of the trial
        assert np.allclose(future[-1], 0), kind  # nothing after the reward step


def test_exact_lags():
    grid = features.make_grid(4)
    f = np.zeros((40, 1))
    f[5] = 1  # one event at step 5
    past, future = features.readouts(f, grid, "exact")
    for cell, lag in enumerate(grid["exact_lags"]):
        lag = int(lag)
        fires_past = np.flatnonzero(past[:, 0, cell] > 0.5)
        assert list(fires_past) == [5 + lag]
        fires_future = np.flatnonzero(future[:, 0, cell] > 0.5)
        if lag <= 5:
            assert list(fires_future) == [5 - lag]
        else:
            assert len(fires_future) == 0


def test_trial_input_shape():
    grid = features.make_grid(4)
    x = features.trial_input(features.observation(ROUTE), grid, "bank")
    assert x.shape == (4, 54 + 2 * 54 * 10)
