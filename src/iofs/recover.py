"""
helpers for experiment 1, which recovers field widths from fake spikes on the real mouse paths.

experiments/exp1/recover.py and experiments/exp1/summary.py use these helpers, and check/test_recover.py tests each
one on small made-up inputs where the right answer is known.

"""
import numpy as np
import pandas as pd

from iofs import bank, measure

# the settings of the pre-registered main run (experiments/exp1/README.md), and any of them can be changed from
# the command line
DEFAULTS = {
    # the bank's sharpness
    "k": 4,
    # the control width matches the middle bank cell ("mid") or the average bank width ("mean")
    "rule": "mid",
    # the bank's 95 cells have preferred lags from lag_min to lag_max steps
    "lag_min": 2,
    "lag_max": 30,
    "per_decade": 80,
    # the background rate of every cell
    "baseline_hz": 1.0,
    # a bank cell fires at baseline + peak_hz at its preferred lag after one isolated reward
    "peak_hz": 10.0,
    # only the lags that every mouse reaches in at least this many trials, in both directions, are compared
    "min_trials_per_mouse": 50,
    # lags with less navigation time than this in a half count as missing (rule 6)
    "min_seconds_per_half": 2.0,
    "max_lag": 80,
    # how many random halvings of each session's trials there are
    "splits": 5,
    # how many random spike sets there are per halving
    "draws": 3,
    "seed": 0,
    # "continuous" means every earlier reward counts, and "clamped" means one pulse at the trial's start
    "past": "continuous",
}
# these settings change how precise a run is, not what it measures
PRECISION = ("splits", "draws", "seed")


def overrides(argv, defaults):
    """
    argv = the command line arguments
    defaults = the dict of settings

    Anything that isn't a known key=value, like the arguments jupyter adds, is ignored.

    It reads settings from the command line, for example `k=2 rule=mean`, where every known key=value is applied
    and the value is converted to the type of its default.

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


def label(params, defaults=DEFAULTS, precision=PRECISION):
    """
    params = the run's settings
    defaults = the settings of the main run
    precision = settings that are left out of the name, because they change how precise a run is, not what it
        measures

    It makes a short name for a run, which lists only the settings that differ from defaults, like "k=2_rule=mean".

    returns the name, which is "main" for the default setting.

    """
    changed = []
    for key, value in params.items():
        if key in precision or value == defaults.get(key):
            continue
        if isinstance(value, float):
            # 2.0 is written as 2
            changed.append(f"{key}={value:g}")
        else:
            changed.append(f"{key}={value}")
    if not changed:
        return "main"
    return "_".join(changed)


def one_trial(n_steps, s, k, tau, sigma, at):
    """
    n_steps = the number of steps in the trial, so it visits n_steps + 1 towers
    s, k = the bank's rates and sharpness
    tau, sigma = the control cells
    at = "end" or "start"

    With at="end" the pulse is the reward on the last step and the responses are the hindsight future (cut at the
    reward), while with at="start" the pulse is on the first step and the responses are the past clamped to the
    trial start.

    It gives the responses during one trial that has a single pulse, for the bank and for the fixed-width control.

    returns (bank, control), each an (n_steps + 1, cells) array where row i is the trial's i-th tower.

    """
    f = np.zeros(n_steps + 1)  # one entry per tower of the trial
    if at == "start":
        f[0] = 1
        bank_response, _ = bank.post(bank.past(f, s), s, k)
        control_response = bank.fixed_past(f, tau, sigma)
        return bank_response, control_response
    assert at == "end"
    f[-1] = 1
    bank_response, _ = bank.post(bank.future(f, s), s, k)
    control_response = bank.fixed_future(f, tau, sigma)
    return bank_response, control_response


def tuning_curves(lag, dur, counts, n_lags, min_seconds):
    """
    lag, dur, counts = the step-visits of one half, the same as in measure_cells()
    n_lags, min_seconds = the same as in measure_cells()

    It makes the tuning curve of every cell, which is spikes / time at each lag, where lags with less time than
    min_seconds are NaN and step-visits at lag n_lags or beyond are left out.

    returns an array shaped (lags, cells), in spikes per second.

    """
    in_range = lag < n_lags
    lag, dur, counts = lag[in_range], dur[in_range], counts[in_range]
    time_at_lag = np.bincount(lag, dur, minlength=n_lags)  # seconds, shape (lags,)
    spikes_at_lag = np.zeros((n_lags, counts.shape[1]))  # shape (lags, cells)
    # this adds each step-visit's spikes to the row of its lag
    np.add.at(spikes_at_lag, lag, counts)
    # this avoids dividing by 0, and those lags become NaN below
    safe_time = np.where(time_at_lag > 0, time_at_lag, 1)
    curve = spikes_at_lag / safe_time[:, None]
    curve[time_at_lag < min_seconds] = np.nan
    return curve


def measure_cells(lag, dur, counts, half_a, n_lags, min_seconds):
    """
    lag = the lag (whole steps) of each step-visit
    dur = the time spent (s) on each step-visit
    counts = spikes per step-visit (rows) and cell (columns)
    half_a = True for step-visits in trial half A
    n_lags = the curves go from lag 0 to n_lags-1
    min_seconds = lags with less time than this in a half are missing (NaN)

    If a half has no usable lag at all, every preferred lag is -1 and every width is NaN.

    It measures every cell the way a real neuron would be measured (experiments/exp1/README.md, rules 1-6), where
    for each half the tuning curve is spikes / time at each lag, and each cell's preferred lag comes from half A
    while its width comes from half B, with the background set to the 10th percentile of the half B curve.

    returns (preferred lag, width, half B curves).

    """
    curve_a = tuning_curves(lag[half_a], dur[half_a], counts[half_a], n_lags, min_seconds)
    curve_b = tuning_curves(lag[~half_a], dur[~half_a], counts[~half_a], n_lags, min_seconds)
    n_cells = curve_b.shape[1]
    if np.isnan(curve_a).all() or np.isnan(curve_b).all():
        return np.full(n_cells, -1), np.full(n_cells, np.nan), curve_b

    preferred_lag = np.nanargmax(curve_a, axis=0)  # shape (cells,)
    background = np.nanpercentile(curve_b, 10, axis=0)  # shape (cells,)
    widths = []
    for cell in range(n_cells):
        _, cell_width = measure.width(curve_b[:, cell], background[cell], preferred_lag[cell])
        widths.append(cell_width)
    return preferred_lag, np.array(widths), curve_b


def group(pref, lag_min, mid, hi):
    """
    pref = the preferred lags
    lag_min, mid, hi = the edges of near and far

    It labels each preferred lag, where near is lag_min <= pref < mid, far is mid <= pref <= hi, and anything else
    is out.

    returns an array of "near", "far" or "out", with one entry per entry of pref.

    """
    pref = np.asarray(pref)
    is_near = (pref >= lag_min) & (pref < mid)
    is_far = (pref >= mid) & (pref <= hi)
    return np.select([is_near, is_far], ["near", "far"], "out")


def widening(cells, lag_min, mid, hi):
    """
    cells = one row per measured cell, with the columns mouse, direction, population, split, draw, pref and width
    lag_min, mid, hi = the same as in group()

    Unmeasurable widths (NaN) are skipped.

    It computes the main number (rule 8), where for every mouse, direction, split and draw it takes the median width
    of the far cells minus the median width of the near cells, for the bank and for the control, and then the
    difference between them (bank minus control).

    returns a table indexed by (mouse, direction, draw, split), with the columns bank, control and difference.

    """
    labels = group(cells.pref, lag_min, mid, hi)
    compared = labels != "out"
    grouped_cells = cells[compared].assign(group=labels[compared])

    # the median width of the near cells and of the far cells, with one row per (mouse, direction, draw, split,
    # population)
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

    A session with fewer than n cells keeps all of them.

    It pretends that only n neurons were recorded per session, by picking n random cells per session and keeping
    the same ones in every row of that session (all directions, populations, splits and draws).

    returns a True/False mask over the rows.

    """
    session = np.asarray(session)
    cell = np.asarray(cell)
    keep = np.zeros(len(session), bool)
    for one_session in pd.unique(session):
        in_session = session == one_session
        cells_here = np.unique(cell[in_session])
        chosen = rng.choice(cells_here, size=min(n, len(cells_here)), replace=False)
        keep[in_session] = np.isin(cell[in_session], chosen)
    return keep
