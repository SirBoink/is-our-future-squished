"""
experiment 1 helpers (iofs.recover) on small made-up inputs where the answer is known.

"""
import numpy as np
import pandas as pd

from iofs import bank, recover


def test_overrides():
    settings, used = recover.overrides(["k=2", "rule=mean", "peak_hz=5", "--f=/tmp/kernel.json", "junk"], recover.DEFAULTS)
    assert settings["k"] == 2 and isinstance(settings["k"], int)
    assert settings["rule"] == "mean" and settings["peak_hz"] == 5.0
    assert used == ["k=2", "rule=mean", "peak_hz=5"]
    assert recover.DEFAULTS["k"] == 4  # the defaults themselves are untouched


def test_label():
    assert recover.label(recover.DEFAULTS) == "main"
    assert recover.label({**recover.DEFAULTS, "splits": 3, "draws": 2}) == "main"  # precision is not in the name
    assert recover.label({**recover.DEFAULTS, "k": 2, "rule": "mean"}) == "k=2_rule=mean"
    assert recover.label({**recover.DEFAULTS, "baseline_hz": 0.5, "peak_hz": 2.0}) == "baseline_hz=0.5_peak_hz=2"


def test_one_trial():
    s = bank.rates(4)
    tau = (4 / s)[4:-4]
    start_bank, start_control = recover.one_trial(40, s, 4, tau, 3.0, "start")
    end_bank, end_control = recover.one_trial(40, s, 4, tau, 3.0, "end")
    assert np.allclose(start_bank, end_bank[::-1]) and np.allclose(start_control, end_control[::-1])  # the clamped past mirrors the future
    f = np.zeros(41)
    f[0] = 1
    assert np.allclose(start_bank, bank.post(bank.past(f, s), s, 4)[0])  # the same kernel as one isolated reward
    assert np.allclose(recover.one_trial(0, s, 4, tau, 3.0, "end")[0], 0)  # a zero-move trial gives no response


def made_up_cells(far_dur=1.0):
    """
    far_dur = how long the step-visits beyond lag 30 last, in seconds

    two noise-free gaussian cells (preferred lag 10 with sigma 3, and preferred lag 25 with sigma 5, background 1 Hz)
    seen on 20 step-visits per lag from 0 to 40, alternating between the halves.

    returns the inputs of recover.measure_cells.

    """
    lag = np.repeat(np.arange(41), 20)
    dur = np.where(lag > 30, far_dur, 1.0)
    preferred, sigma = np.array([10, 25]), np.array([3, 5])
    rate = 1 + 10 * np.exp(-(lag[:, None] - preferred) ** 2 / (2 * sigma ** 2))  # shape (step-visits, 2 cells)
    half_a = np.tile([True, False], len(lag) // 2)
    return lag, dur, rate * dur[:, None], half_a


def test_measure_cells():
    pref, width, _ = recover.measure_cells(*made_up_cells(), n_lags=81, min_seconds=2.0)
    assert list(pref) == [10, 25]
    assert np.allclose(width, bank.FWHM * np.array([3, 5]), atol=0.1)


def test_measure_cells_missing_data():
    # lags > 30 get 1 s per half (< 2 s), so the lag-25 cell's far edge (at ~30.9) is missing and it is unmeasurable
    pref, width, _ = recover.measure_cells(*made_up_cells(far_dur=0.1), n_lags=81, min_seconds=2.0)
    assert np.isclose(width[0], bank.FWHM * 3, atol=0.1) and np.isnan(width[1])
    pref, width, _ = recover.measure_cells(*made_up_cells(), n_lags=81, min_seconds=100.0)  # nothing is usable
    assert list(pref) == [-1, -1] and np.isnan(width).all()


def test_widening():
    pref = [1, 3, 5, 10, 20, 40]  # lags 1 and 40 are outside the 2-30 range and must be ignored
    cells = pd.DataFrame({"mouse": "m", "direction": "future", "split": 0, "draw": 0,
                          "population": ["bank"] * 6 + ["control"] * 6, "pref": pref * 2,
                          "width": [99, 3, 5, 10, 20, 99] + [99, 9, 9, 9, np.nan, 99]})
    widen = recover.widening(cells, 2, 7.75, 30).iloc[0]
    assert widen.bank == 15 - 4 and widen.control == 0 and widen.difference == 11  # the bank's far median is 15 and its near median is 4


def test_pick_cells():
    rows = []  # 3 sessions x 95 cells x 2 populations x 2 splits
    for session in "abc":
        for cell in range(95):
            for population in ("bank", "control"):
                for split in range(2):
                    rows.append((session, cell, population, split))
    cells = pd.DataFrame(rows, columns=["session", "cell", "population", "split"])
    keep = cells[recover.pick_cells(cells.session, cells.cell, 5, np.random.default_rng(0))]
    assert (keep.groupby("session").cell.nunique() == 5).all()
    assert (keep.groupby("session").size() == 5 * 2 * 2).all()  # the same cells in every population and split
    assert recover.pick_cells(cells.session, cells.cell, 500, np.random.default_rng(0)).all()
