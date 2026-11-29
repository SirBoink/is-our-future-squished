"""
helpers for experiment 1, which recovers field widths from fake spikes on the real mouse paths.

experiments/exp1/recover.py and experiments/exp1/summary.py use these. check/test_recover.py tests each one on small made-up inputs where
the right answer is known.

"""
import numpy as np
import pandas as pd

from iofs import bank, measure

# settings of the pre-registered main run (experiments/exp1/README.md). any of them can be changed from the command line.
DEFAULTS = {
    "k": 4,  # the bank's sharpness
    "rule": "mid",  # the control width is matched to the middle bank cell ("mid") or to the average bank width ("mean")
    "lag_min": 2, "lag_max": 30, "per_decade": 80,  # 95 cells, with preferred lags from 2 to 30 moves
    "baseline_hz": 1.0,  # the background rate of every cell
    "peak_hz": 10.0,  # a bank cell fires baseline + peak_hz at its preferred lag after one isolated reward
    "min_trials_per_mouse": 50,  # N: only lags that every mouse reaches in >= N trials, in both directions, are compared
    "min_seconds_per_half": 2.0,  # X: lags with less navigation time than this in a half are missing (rule 6)
    "max_lag": 80,
    "splits": 5,  # random halvings of each session's trials
    "draws": 3,  # random spike sets per halving
    "seed": 0,
    "past": "continuous",  # "continuous": every earlier reward counts. "clamped": one pulse at the trial's start
}
PRECISION = ("splits", "draws", "seed")  # these change how precise a run is, not what it measures


def overrides(argv, defaults):
    """
    argv = the command line arguments
    defaults = the dict of settings

    anything that isn't a known key=value (like the arguments jupyter adds) is ignored.

    reads settings from the command line, for example `k=2 rule=mean`. every known key=value is applied, and the value
    is converted to the type of its default.

    returns (a copy of defaults with the changes, the list of key=value strings that were applied).

    """
    out = dict(defaults)
    used = []
    for argument in argv:
        key, _, value = argument.partition("=")
        if value and key in defaults:
            out[key] = type(defaults[key])(value)
            used.append(f"{key}={value}")
    return out, used


def label(params):
    """
    params = the run's settings

    the precision settings (splits, draws, seed) are left out of the name.

    a short name for a run, listing only the settings that differ from DEFAULTS, like "k=2_rule=mean".

    returns the name, which is "main" for the pre-registered setting.

    """
    changed = []
    for key, value in params.items():
        if key in PRECISION or value == DEFAULTS.get(key):
            continue
        if isinstance(value, float):
            changed.append(f"{key}={value:g}")  # 2.0 is written as 2
        else:
            changed.append(f"{key}={value}")
    if not changed:
        return "main"
    return "_".join(changed)


def one_trial(n_moves, s, k, tau, sigma, at):
    """
    n_moves = the number of moves in the trial, so it has n_moves + 1 steps
    s, k = the bank's rates and sharpness
    tau, sigma = the control cells
    at = "end" or "start"

    with at="end" the pulse is the reward on the last step, and the responses are the hindsight future (cut at reward).
    with at="start" the pulse is on the first step, and the responses are the past clamped to the trial start.

    the responses during one trial that has a single pulse, for the bank and for the fixed-width control.

    returns (bank, control), each an (n_moves + 1, cells) array where row i is the trial's i-th step.

    """
    f = np.zeros(n_moves + 1)  # one entry per step of the trial
    if at == "start":
        f[0] = 1
        bank_response = bank.post(bank.past(f, s), s, k)[0]
        control_response = bank.fixed_past(f, tau, sigma)
        return bank_response, control_response
    assert at == "end"
    f[-1] = 1
    bank_response = bank.post(bank.future(f, s), s, k)[0]
    control_response = bank.fixed_future(f, tau, sigma)
    return bank_response, control_response


def measure_cells(lag, dur, counts, half_a, n_lags, min_seconds):
    """
    lag = the lag (whole moves) of each step-visit
    dur = the time spent (s) on each step-visit
    counts = spikes per step-visit (rows) and cell (columns)
    half_a = True for step-visits in trial half A
    n_lags = the curves go from lag 0 to n_lags-1
    min_seconds = lags with less time than this in a half are missing (NaN)

    if a half has no usable lag at all, every preferred lag is -1 and every width is NaN.

    measures every cell the way a real neuron would be measured (experiments/exp1/README.md, rules 1-6). for each half, the
    tuning curve is spikes / time at each lag. each cell's preferred lag comes from half A, and its width comes from
    half B, with the background set to the 10th percentile of the half B curve.

    returns (preferred lag, width, half B curves).

    """
    lags = np.arange(n_lags)
    curves = []  # one per half, each of shape (lags, cells)
    for in_half in (half_a, ~half_a):
        half_lags = lag[in_half]  # shape (step-visits in this half,)
        time_at_lag = np.bincount(half_lags, dur[in_half], minlength=n_lags)[:n_lags]  # seconds, shape (lags,)
        # is_lag[i, v] is 1 if step-visit v has lag i. shape (lags, step-visits in this half)
        is_lag = (half_lags[None, :] == lags[:, None]).astype(float)
        spikes_at_lag = is_lag @ counts[in_half]  # shape (lags, cells)
        safe_time = np.where(time_at_lag > 0, time_at_lag, 1)  # avoids dividing by 0, those lags become NaN below
        curve = spikes_at_lag / safe_time[:, None]  # spikes per second
        curve[time_at_lag < min_seconds] = np.nan
        curves.append(curve)
    curve_a, curve_b = curves
    n_cells = curve_b.shape[1]
    if np.isnan(curve_a).all() or np.isnan(curve_b).all():
        return np.full(n_cells, -1), np.full(n_cells, np.nan), curve_b

    preferred_lag = np.nanargmax(curve_a, axis=0)  # shape (cells,)
    background = np.nanpercentile(curve_b, 10, axis=0)  # shape (cells,)
    widths = []
    for cell in range(n_cells):
        widths.append(measure.width(curve_b[:, cell], background[cell], preferred_lag[cell])[1])
    return preferred_lag, np.array(widths), curve_b


def group(pref, lag_min, mid, hi):
    """
    pref = the preferred lags
    lag_min, mid, hi = the edges of near and far

    labels each preferred lag. near is lag_min <= pref < mid, far is mid <= pref <= hi, and anything else is out.

    returns an array of "near", "far" or "out", one per entry of pref.

    """
    pref = np.asarray(pref)
    is_near = (pref >= lag_min) & (pref < mid)
    is_far = (pref >= mid) & (pref <= hi)
    return np.select([is_near, is_far], ["near", "far"], "out")


def widening(cells, lag_min, mid, hi):
    """
    cells = one row per measured cell, with the columns mouse, direction, population, split, draw, pref and width
    lag_min, mid, hi = the same as in group()

    unmeasurable widths (NaN) are skipped.

    the main number (rule 8). for every mouse, direction, split and draw it takes the median width of the far cells
    minus the median width of the near cells, for the bank and for the control, and then the difference (bank minus
    control).

    returns a table indexed by (mouse, direction, draw, split), with the columns bank, control and difference.

    """
    labels = group(cells.pref, lag_min, mid, hi)
    compared = labels != "out"
    grouped_cells = cells[compared].assign(group=labels[compared])

    # median width of the near and of the far cells. one row per (mouse, direction, draw, split, population)
    medians = grouped_cells.groupby(["mouse", "direction", "draw", "split", "population", "group"]).width.median()
    medians = medians.unstack("group")

    # far minus near, with the populations side by side as columns
    out = (medians.far - medians.near).unstack("population")
    out["difference"] = out.bank - out.control
    return out


def pick_cells(session, cell, n, rng):
    """
    session, cell = one entry per row of a cells table
    n = how many cells to keep per session
    rng = a numpy random generator

    a session with fewer than n cells keeps all of them.

    pretends that only n neurons were recorded per session. it picks n random cell numbers per session and keeps the
    same ones in every row of that session (all directions, populations, splits and draws).

    returns a True/False mask over the rows.

    """
    session_number = pd.factorize(np.asarray(session))[0]
    cell_id = session_number * 100_000 + np.asarray(cell)  # unique per (session, cell)
    unique_cells = pd.DataFrame({"session": session_number, "cell_id": cell_id}).drop_duplicates("cell_id")

    # give every cell a random number, and keep the n lowest per session
    unique_cells["random"] = rng.random(len(unique_cells))
    rank_in_session = unique_cells.groupby("session").random.rank(method="first")
    kept_ids = unique_cells.cell_id[rank_in_session <= n]
    return np.isin(cell_id, kept_ids)
