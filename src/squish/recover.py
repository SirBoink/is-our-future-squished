"""
Helpers for Experiment 1: recovering field widths from simulated spikes on the real mouse paths.

experiments/exp1_recover.py and experiments/exp1_summary.py use these. check/test_recover.py tests each one
on small made-up inputs where the right answer is known.

"""
import numpy as np
import pandas as pd

from squish import bank, measure

# Settings of the pre-registered main run (LOG.md 2026-11-26). Any of them can be changed from the command line.
DEFAULTS = {
    "k": 4,  # bank sharpness
    "rule": "mid",  # control width matched to the middle bank cell ("mid") or to the average bank width ("mean")
    "lag_min": 2, "lag_max": 30, "per_decade": 80,  # 95 cells, preferred lags 2-30 moves
    "baseline_hz": 1.0,  # background rate of every cell
    "peak_hz": 10.0,  # bank cell fires baseline + peak_hz at its preferred lag after one isolated reward
    "min_trials_per_mouse": 50,  # N: comparison range = lags every mouse reaches in >= N trials, both directions
    "min_seconds_per_half": 2.0,  # X: lags with less navigation time in a half are missing (rule 6)
    "max_lag": 80,
    "splits": 5,  # random halvings of each session's trials
    "draws": 3,  # random spike sets per halving
    "seed": 0,
    "past": "continuous",  # "continuous": every earlier reward counts; "clamped": one pulse at the trial's start
}


def overrides(argv, defaults):
    """
    Settings from the command line, for example `k=2 rule=mean`.

    Starts from a copy of defaults and applies every key=value whose key is known, converting the value to the
    type of its default. Anything else (for example the arguments Jupyter adds) is ignored.
    Returns (settings, list of the key=value strings that were applied).

    """
    out, used = dict(defaults), []
    for a in argv:
        key, _, value = a.partition("=")
        if value and key in defaults:
            out[key] = type(defaults[key])(value)
            used.append(f"{key}={value}")
    return out, used


def one_trial(n_moves, s, k, tau, sigma, at):
    """
    Responses during one trial that has a single pulse, for the bank and the fixed-width control.

    n_moves: moves in the trial (it has n_moves + 1 steps). at="end": the pulse is the reward on the last step and the
    responses are the hindsight future (cut at reward). at="start": the pulse is on the first step and the responses
    are the past clamped to the trial start. s, k: bank rates and sharpness; tau, sigma: control cells.
    Returns (bank, control), each an (n_moves + 1, cells) array; row i is the trial's i-th step.

    """
    f = np.zeros(n_moves + 1)
    if at == "start":
        f[0] = 1
        return bank.post(bank.past(f, s), s, k)[0], bank.fixed_past(f, tau, sigma)
    assert at == "end"
    f[-1] = 1
    return bank.post(bank.future(f, s), s, k)[0], bank.fixed_future(f, tau, sigma)


def measure_cells(lag, dur, counts, half_a, n_lags, min_seconds):
    """
    Measure every cell the way a real neuron would be measured (LOG.md 2026-11-26, rules 1-6).

    lag, dur: lag (whole moves) and time spent (s) of each step-visit. counts: spikes per step-visit (rows) and cell
    (columns). half_a: True for step-visits in trial half A. For each half, the tuning curve is spikes / time at each
    lag 0..n_lags-1, with lags under min_seconds marked missing (NaN). Each cell's preferred lag comes from half A,
    and its width from half B (background = 10th percentile of the half-B curve).
    Returns (preferred lag, width, half-B curves). If a half has no usable lag at all, every preferred lag is -1 and
    every width NaN.

    """
    lags = np.arange(n_lags)
    curves = []
    for h in (half_a, ~half_a):
        occ = np.bincount(lag[h], dur[h], minlength=n_lags)[:n_lags]
        onehot = (lag[h][None, :] == lags[:, None]).astype(float)
        cur = (onehot @ counts[h]) / np.where(occ > 0, occ, 1)[:, None]
        cur[occ < min_seconds] = np.nan
        curves.append(cur)
    a, b = curves
    if np.isnan(a).all() or np.isnan(b).all():
        return np.full(b.shape[1], -1), np.full(b.shape[1], np.nan), b
    pref = np.nanargmax(a, axis=0)
    base = np.nanpercentile(b, 10, axis=0)
    width = np.array([measure.width(b[:, j], base[j], pref[j])[1] for j in range(b.shape[1])])
    return pref, width, b


def group(pref, lag_min, mid, hi):
    """
    Label each preferred lag "near" (lag_min <= pref < mid), "far" (mid <= pref <= hi) or "out" (anything else).

    Returns an array of labels, one per entry of pref.

    """
    pref = np.asarray(pref)
    return np.select([(pref >= lag_min) & (pref < mid), (pref >= mid) & (pref <= hi)], ["near", "far"], "out")


def widening(cells, lag_min, mid, hi):
    """
    The main number (rule 8).

    cells: one row per measured cell, with columns mouse, direction, population, split, draw, pref, width.
    For every mouse, direction, split and draw: median width of far cells minus median width of near cells, for
    bank and for control, and the difference (bank minus control). Unmeasurable widths (NaN) are skipped.
    Returns a table indexed by (mouse, direction, draw, split) with columns bank, control, difference.

    """
    labels = group(cells.pref, lag_min, mid, hi)
    g = cells[labels != "out"].assign(group=labels[labels != "out"])
    med = g.groupby(["mouse", "direction", "draw", "split", "population", "group"]).width.median().unstack("group")
    out = (med.far - med.near).unstack("population")
    out["difference"] = out.bank - out.control
    return out


def pick_cells(session, cell, n, rng):
    """
    Pretend only n neurons were recorded per session.

    session, cell: one entry per row of a cells table. Chooses n random cell numbers per session (all of them if a
    session has fewer) and keeps the same ones in every row of that session (all directions, populations, splits
    and draws). Returns a True/False mask over the rows.

    """
    code = pd.factorize(np.asarray(session))[0]
    key = code * 100_000 + np.asarray(cell)
    ids = pd.DataFrame({"code": code, "key": key}).drop_duplicates("key")
    ids["r"] = rng.random(len(ids))
    keep = ids.key[ids.groupby("code").r.rank(method="first") <= n]
    return np.isin(key, keep)
