"""
script for experiment 1, checking whether the width measurement can recover what we built into fake cells.

It makes four groups of fake cells (bank and fixed-width control, each looking back to the last reward and ahead
to the next one), which fire along the paths that the six ephys mice actually ran on maze_1 and maze_2 in the dev
sessions, and it measures each cell exactly the way a real neuron would be measured (the pre-registered rules in
experiments/exp1/README.md).

It then compares the measured widening with what was built in, which comes from experiments/exp1/isolated.py, so
that script has to run first.

Run it with no arguments for the pre-registered main setting, or change the settings on the command line, like
`pixi run python experiments/exp1/recover.py k=2 rule=mean splits=3 draws=2` or `... past=clamped`, where all the
settings and their defaults are in iofs.recover.DEFAULTS. The run is named after the settings that differ from the
defaults (recover.label), so the main setting writes experiments/exp1/runs/main/ and `k=2` writes
experiments/exp1/runs/k=2/.

Each run folder has cells.pkl (every measured cell), primary.csv and truth.json (the main number, measured and
built in), measurable.csv, coverage_trials.csv and three figures.

"""
# %%
import json
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from iofs import bank, data, recover, run, steps

settings, _ = recover.overrides(sys.argv[1:], recover.DEFAULTS)
assert settings["past"] in ("continuous", "clamped")
TAG = recover.label(settings)
out = run.start("exp1", TAG, settings)
rng = np.random.default_rng(settings["seed"])

# the bank's sharpness
K = settings["k"]
# every lag that a tuning curve has a point for, which is 0, 1, ..., max_lag
LAGS = np.arange(settings["max_lag"] + 1)

# %% [markdown]
# ## the cells
# These are the bank's decay rates s and the control width sigma, and how high each bank cell peaks after one
# isolated reward, which is used to scale its firing rate.

# %%
s = bank.rates(K, settings["lag_min"], settings["lag_max"], settings["per_decade"])
sigma = bank.control_sigma(K, s, settings["rule"])

# one isolated reward at step 0, and then nothing for 299 steps
one_reward = np.zeros(300)
one_reward[0] = 1
# shape (300 steps, cells), where tau is each cell's tau*
one_reward_bank, tau = bank.post(bank.past(one_reward, s), s, K)
# each bank cell's response at its preferred lag, shape (cells,)
one_reward_peak = one_reward_bank.max(axis=0)


# %% [markdown]
# ## simulating the expected firing rate of every cell on every step-visit
# A step-visit is the frames that one trial spends on one step, and all the readouts are constant within a
# step-visit, so its spike count is poisson(rate x time spent), which is the same as summing per-frame poisson
# draws.

# %%
def step_visits_of(frames):
    """
    frames = from steps.session_steps()

    returns one row per navigation step-visit (one trial on one step), with trial, step, dur (the seconds spent
    there), past_lag and future_lag.

    """
    frame_times = frames.time.to_numpy()
    # dur is the time until the next frame
    frames = frames.assign(dur=np.diff(frame_times, append=frame_times[-1]))
    by_step_visit = frames[frames.nav].groupby(["trial", "step"])
    assert (by_step_visit.past_lag.nunique(dropna=False) == 1).all()
    assert (by_step_visit.future_lag.nunique() == 1).all()
    step_visits = by_step_visit.agg(dur=("dur", "sum"), past_lag=("past_lag", "first"),
                                    future_lag=("future_lag", "first"))
    step_visits = step_visits.reset_index()
    assert step_visits.step.min() >= 0
    return step_visits


def continuous_past(trials, n_steps, step_visits):
    """
    trials = the session's valid trials, from steps.session_steps()
    n_steps = how many steps the session has
    step_visits = from step_visits_of()

    Every reward over the whole session counts (see Decision 6).

    returns (bank, control), the past response at every step-visit, each shaped (step-visits, cells).

    """
    # the number of rewards on each step
    reward_pulses = np.bincount(trials.reward_step, minlength=n_steps).astype(float)
    past_bank, _ = bank.post(bank.past(reward_pulses, s), s, K)  # shape (session steps, cells)
    past_control = bank.fixed_past(reward_pulses, tau, sigma)
    return past_bank[step_visits.step], past_control[step_visits.step]


def per_trial(trials, step_visits, at):
    """
    trials, step_visits = the same as in continuous_past()
    at = "end" for the hindsight future, "start" for the past clamped to the trial start

    It goes one trial at a time, with one pulse in each trial (recover.one_trial).

    returns (bank, control), the response at every step-visit, each shaped (step-visits, cells).

    """
    bank_out = np.zeros((len(step_visits), len(tau)))
    control_out = np.zeros((len(step_visits), len(tau)))
    for trial in trials.itertuples():
        # True for this trial's step-visits
        in_trial = (step_visits.trial == trial.trial).to_numpy()
        if not in_trial.any():
            continue
        # 0 is the trial's first tower
        tower_in_trial = step_visits.step[in_trial].to_numpy() - trial.cue_step
        n_steps = trial.reward_step - trial.cue_step
        bank_response, control_response = recover.one_trial(n_steps, s, K, tau, sigma, at)
        bank_out[in_trial] = bank_response[tower_in_trial]
        control_out[in_trial] = control_response[tower_in_trial]
    return bank_out, control_out


def firing_rates(bank_response, control_response, durations):
    """
    bank_response, control_response = responses at every step-visit with a lag, each shaped (step-visits, cells)
    durations = the time spent on each of those step-visits (s)

    The bank is scaled so that each cell peaks at peak_hz after one isolated reward, and then each control cell is
    scaled so that its expected spike count over the session matches that of its bank partner (the one with the
    same tau*).

    returns (bank rates, control rates) in Hz, each shaped (step-visits, cells), with the baseline added.

    """
    bank_rates = bank_response / one_reward_peak * settings["peak_hz"]
    # the expected spikes of each cell over the session, shape (cells,)
    bank_total_spikes = durations @ bank_rates
    control_total_spikes = durations @ control_response
    control_rates = control_response * bank_total_spikes / control_total_spikes
    assert np.allclose(durations @ bank_rates, durations @ control_rates)
    return settings["baseline_hz"] + bank_rates, settings["baseline_hz"] + control_rates


def simulate(session_folder, info):
    """
    session_folder = the session folder
    info = its session_info

    It simulates every cell along one session's real path.

    returns two dicts, one per direction ("past" and "future"), where each one holds, for every navigation
    step-visit with a lag, its trial, its lag (the steps since the last reward, or since the trial start if
    past=clamped, and the steps until the reward for the future), the time spent there (s), and every cell's firing
    rate (Hz) for the bank and for the control.

    """
    frames, trials, _ = steps.session_steps(data.session(session_folder, files=data.PATH_FILES))
    step_visits = step_visits_of(frames)

    # direction -> (bank, control)
    responses = {"future": per_trial(trials, step_visits, "end")}
    if settings["past"] == "continuous":
        responses["past"] = continuous_past(trials, frames.step.max() + 1, step_visits)
    else:
        cue_step_of_trial = trials.set_index("trial").cue_step
        step_visits["past_lag"] = step_visits.step - step_visits.trial.map(cue_step_of_trial)
        responses["past"] = per_trial(trials, step_visits, "start")

    sims = []
    for direction in ("past", "future"):
        bank_response, control_response = responses[direction]
        lags = step_visits[f"{direction}_lag"]
        # the continuous past has no lag before the session's first reward
        has_lag = lags.notna().to_numpy()
        durations = step_visits.dur.to_numpy()[has_lag]
        bank_rates, control_rates = firing_rates(bank_response[has_lag], control_response[has_lag], durations)
        sims.append({
            "mouse": info["subject_ID"],
            "session": f"{session_folder.parent.name}/{session_folder.name}",
            "direction": direction,
            "trial": step_visits.trial.to_numpy()[has_lag],  # shape (step-visits,)
            "lag": lags.to_numpy()[has_lag].astype(int),
            "dur": durations,
            "rate": {"bank": bank_rates, "control": control_rates},  # each shaped (step-visits, cells)
        })
    return sims


# %%
# two entries per session (past and future), as described in simulate()
sims = []
for session_folder, info in data.dev_sessions("ephys"):
    sims += simulate(session_folder, info)
print(len(sims) // 2, "sessions")

# %% [markdown]
# ## the comparison range (rule 7), which comes from coverage only

# %%
# one row for every (mouse, direction, lag, trial) that occurs at least once
coverage_rows = []
for sim in sims:
    for lag, trial in set(zip(sim["lag"], sim["trial"])):
        coverage_rows.append({"mouse": sim["mouse"], "direction": sim["direction"], "lag": lag,
                              "trial": f'{sim["session"]}/{trial}'})
coverage = pd.DataFrame(coverage_rows)

# how many different trials reach each lag, per direction and mouse
trial_counts = coverage.groupby(["direction", "mouse", "lag"]).trial.nunique()
trial_counts.to_csv(out / "coverage_trials.csv")

# %%
# one row per (direction, mouse) and one column per lag, where lags that nobody reached get 0 trials
coverage_table = trial_counts.unstack("lag").reindex(columns=LAGS).fillna(0)
# for each lag, the worst mouse and direction
fewest_trials = coverage_table.min(axis=0)
lag_is_covered = fewest_trials >= settings["min_trials_per_mouse"]

# the comparison range runs from lag_min up to the last lag before the first gap in coverage
hi = settings["lag_min"]
while hi + 1 <= settings["lag_max"] and lag_is_covered[hi + 1]:
    hi += 1
assert lag_is_covered[settings["lag_min"]:hi + 1].all()

# near is lag_min <= preferred < MID, and far is MID <= preferred <= hi
MID = np.sqrt(settings["lag_min"] * hi)
print(f"comparison range {settings['lag_min']}-{hi}, near/far split at {MID:.2f}")


# %% [markdown]
# ## measuring (rules 1-6), which splits the trials, counts spikes, and takes the preferred lag from half A and the
# width from half B

# %%
def trials_of_session(sims):
    """
    sims = from simulate(), every session

    returns a dict, session -> its trials that have a step-visit in either direction, sorted.

    """
    # session -> list of trial arrays, one per direction
    trial_arrays = {}
    for sim in sims:
        trial_arrays.setdefault(sim["session"], []).append(sim["trial"])
    out = {}
    for session, arrays in trial_arrays.items():
        out[session] = np.unique(np.concatenate(arrays))
    return out


def random_half(trials, rng):
    """
    trials = one session's trials
    rng = a numpy random generator

    returns half of the trials, picked at random, which is half A.

    """
    return rng.permutation(trials)[:len(trials) // 2]


def measure_sim(sim, in_half_a, population, draw, rng):
    """
    sim = one entry of sims
    in_half_a = True for the step-visits in half A
    population = "bank" or "control"
    draw = -1 for the expected counts with no spike noise, or 0, 1, ... for poisson spike draws
    rng = a numpy random generator

    It measures every cell of one population in one session and direction (recover.measure_cells).

    returns (a table with one row per cell, the half B tuning curves shaped (lags, cells)).

    """
    expected_counts = sim["rate"][population] * sim["dur"][:, None]  # shape (step-visits, cells)
    if draw < 0:
        counts = expected_counts
    else:
        counts = rng.poisson(expected_counts).astype(float)
    preferred_lag, width, half_b_curves = recover.measure_cells(
        sim["lag"], sim["dur"], counts, in_half_a, len(LAGS), settings["min_seconds_per_half"])
    table = pd.DataFrame({
        "mouse": sim["mouse"], "session": sim["session"], "direction": sim["direction"], "population": population,
        "cell": np.arange(len(tau)), "tau_star": tau, "pref": preferred_lag, "width": width,
    })
    return table, half_b_curves


def measure_all_draws(sim, in_half_a, split, rng):
    """
    sim, in_half_a and rng are the same as in measure_sim().
    split = which split this is, written into the tables

    It measures both populations, noise-free (draw -1) and with every spike draw.

    returns a dict, (population, draw) -> (table of cells, half B tuning curves).

    """
    out = {}
    for population in ("bank", "control"):
        # draw -1 is the expected counts, with no spike noise
        for draw in range(-1, settings["draws"]):
            table, half_b_curves = measure_sim(sim, in_half_a, population, draw, rng)
            out[population, draw] = (table.assign(split=split, draw=draw), half_b_curves)
    return out


# %%
# one table of measured cells per (session, direction, population, split, draw)
tables = []
# (direction, population) -> list of (preferred lags, half B curves), for the tuning figure
tuning = {}

session_trials = trials_of_session(sims)
for split in range(settings["splits"]):
    # session -> its half A trials, where the same split is used for a session's past and future
    half_a = {}
    for sim in sims:
        if sim["session"] not in half_a:
            half_a[sim["session"]] = random_half(session_trials[sim["session"]], rng)
        in_half_a = np.isin(sim["trial"], half_a[sim["session"]])  # shape (step-visits,)
        measured = measure_all_draws(sim, in_half_a, split, rng)
        for table, _ in measured.values():
            tables.append(table)

        # the averaged tuning curves (like doohan's S8b) only use the first split and the first spike draw
        if split == 0 and settings["draws"] > 0:
            for population in ("bank", "control"):
                table, half_b_curves = measured[population, 0]
                tuning.setdefault((sim["direction"], population), []).append((table.pref, half_b_curves))
    print("split", split, "done")

# %%
# one row per measured cell
cells = pd.concat(tables, ignore_index=True)
cells = cells[["mouse", "session", "direction", "population", "split", "draw", "cell", "tau_star", "pref", "width"]]
cells.to_pickle(out / "cells.pkl")

n_dropped = (cells.pref < 0).sum() // len(tau)
n_measurements = len(cells) // len(tau)
print("measurements dropped, half without usable data (session x direction x population x split x draw):",
      n_dropped, "of", n_measurements)

# this is a wiring check that the noise-free near future cells peak where they were built
noise_free = cells.draw < 0
near_future_bank = cells[noise_free & (cells.direction == "future") & (cells.population == "bank")
                         & (cells.tau_star < 8)]
assert (near_future_bank.pref - near_future_bank.tau_star).abs().median() <= 1

# %% [markdown]
# ## the main result (rule 8), which is the far minus near median width, bank minus control, per mouse and
# direction

# %%
cells["group"] = recover.group(cells.pref, settings["lag_min"], MID, hi)
widen = recover.widening(cells, settings["lag_min"], MID, hi)

# the fraction of cells with a measurable width, per mouse, direction, population and group, using the spike draws
# only
compared = cells[(cells.group != "out") & (cells.draw >= 0)]
compared = compared.assign(ok=compared.width.notna())
measurable = compared.groupby(["mouse", "direction", "population", "group"]).ok.mean()
measurable = measurable.unstack(["population", "group"])

# %%
# the built-in widening, from the isolated reward (experiments/exp1/isolated.py)
reference = pd.read_csv(out.parent / "isolated" / "reference.csv")
this_setting = (reference.k == K) & (reference.rule == settings["rule"])
reference = reference[this_setting & reference.population.str.startswith("past")]
reference_groups = reference.assign(group=recover.group(reference.tau_star, settings["lag_min"], MID, hi))
reference_groups = reference_groups[reference_groups.group != "out"]
reference_medians = reference_groups.groupby(["population", "group"]).width.median().unstack("group")
# one value per population
built_in = reference_medians.far - reference_medians.near
truth = {
    "bank": built_in["past_bank"],
    "control": built_in["past_control"],
    "difference": built_in["past_bank"] - built_in["past_control"],
}
truth_file = {"lag_min": settings["lag_min"], "hi": int(hi), "mid": MID, "truth": truth}
(out / "truth.json").write_text(json.dumps(truth_file, indent=2))


# %%
def lower_95(values):
    return np.nanpercentile(values, 2.5)


def upper_95(values):
    return np.nanpercentile(values, 97.5)


# the mean and the 95% interval over splits and draws, per mouse, direction and noise
draw_of_row = widen.index.get_level_values("draw")
noise = np.where(draw_of_row < 0, "expected", "spikes")
mouse_of_row = widen.index.get_level_values("mouse")
direction_of_row = widen.index.get_level_values("direction")
summary = widen.groupby([mouse_of_row, direction_of_row, noise]).agg(["mean", lower_95, upper_95])

# the columns become bank_mean, bank_lo, bank_hi, control_mean, ..., difference_hi
short_stat = {"mean": "mean", "lower_95": "lo", "upper_95": "hi"}
summary.columns = [f"{name}_{short_stat[stat]}" for name, stat in summary.columns]
summary.index.names = ["mouse", "direction", "noise"]
summary.to_csv(out / "primary.csv")
measurable.to_csv(out / "measurable.csv")

print("built-in widening (isolated reward, far - near median width):", {name: round(value, 2)
                                                                         for name, value in truth.items()})
print(summary.round(2).to_string())
print(measurable.round(2).to_string())

# %% [markdown]
# ## figures

# %%
# the dataviz reference palette, validated for light mode
BLUE, ORANGE = "#257de0", "#f47230"
# population -> (colour, line style)
POPULATION_STYLE = {"bank": (BLUE, "-"), "control": (ORANGE, "--")}
mice = sorted(cells.mouse.unique())
if settings["past"] == "clamped":
    PAST_LABEL = "steps since trial start"
else:
    PAST_LABEL = "steps since last reward"
DIRECTION_LABEL = {"past": f"past: {PAST_LABEL}", "future": "future: steps until next reward"}


# %%
def width_vs_lag_panel(width_ax, measurable_ax, direction):
    """
    width_ax, measurable_ax = the two axes of one column
    direction = "past" or "future"

    It plots the recovered width against the preferred lag (the median and IQR over cells, sessions, splits and
    draws) next to what was built in, and below it the fraction of cells with a measurable width.

    """
    spike_cells = cells[cells.draw >= 0]
    in_range = spike_cells.pref.between(settings["lag_min"], settings["lag_max"])
    for population, (color, linestyle) in POPULATION_STYLE.items():
        these = spike_cells[(spike_cells.direction == direction) & (spike_cells.population == population)
                            & in_range]
        width_by_pref = these.groupby("pref").width
        # one row per preferred lag
        quartiles = width_by_pref.quantile([0.25, 0.5, 0.75]).unstack()
        width_ax.plot(quartiles.index, quartiles[0.5], color=color, lw=2, ls=linestyle,
                      label=f"{population}, recovered (median)")
        width_ax.fill_between(quartiles.index, quartiles[0.25], quartiles[0.75], color=color, alpha=0.15, lw=0)

        built = reference[reference.population == f"past_{population}"]
        width_ax.plot(built.tau_star, built.width, color=color, lw=1, ls=":", label=f"{population}, built in")

        measurable_fraction = width_by_pref.apply(lambda widths: widths.notna().mean())
        measurable_ax.plot(quartiles.index, measurable_fraction, color=color, lw=2, ls=linestyle)
    for ax in (width_ax, measurable_ax):
        ax.axvline(MID, color="0.6", lw=1, ls=":")
        ax.grid(color="0.92")
    width_ax.set(title=DIRECTION_LABEL[direction], ylabel="width, FWHM (steps)", ylim=(0, 45))
    measurable_ax.set(xlabel="preferred lag, estimated on the other half (steps)", ylabel="measurable",
                      ylim=(0, 1.05))


fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
for column, direction in enumerate(["past", "future"]):
    width_vs_lag_panel(axes[0, column], axes[1, column], direction)
axes[0, 0].legend(frameon=False, fontsize=8)
fig.suptitle(f"{TAG}: recovered width vs preferred lag, all mice (band: IQR over cells, sessions, splits, draws). "
             f"Dotted: near/far split at {MID:.1f}", fontsize=10)
fig.tight_layout()
fig.savefig(out / "fig_width_vs_lag.png", dpi=150)


# %%
def primary_panel(ax, direction):
    """
    ax = the axis
    direction = "past" or "future"

    It plots the main number per mouse, with spike noise and without it, next to what was built in.

    """
    noise_style = [("spikes", "o", "0.15", "spikes (95% over splits x draws)"),
                   ("expected", "s", "0.6", "expected (no spike noise)")]
    for offset, (noise_kind, marker, color, label) in zip([-0.1, 0.1], noise_style):
        per_mouse = summary.xs((direction, noise_kind), level=("direction", "noise")).reindex(mice)
        x = np.arange(len(mice)) + offset
        error_below = per_mouse.difference_mean - per_mouse.difference_lo
        error_above = per_mouse.difference_hi - per_mouse.difference_mean
        ax.errorbar(x, per_mouse.difference_mean, [error_below, error_above],
                    fmt=marker, color=color, ms=8, capsize=3, label=label)
    ax.axhline(truth["difference"], color=BLUE, lw=1.5, ls=":", label="built in (isolated reward)")
    ax.axhline(0, color="0.3", lw=1)
    ax.set(xticks=range(len(mice)), xticklabels=mice, title=direction, xlabel="mouse")
    ax.grid(color="0.92", axis="y")


fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for ax, direction in zip(axes, ["past", "future"]):
    primary_panel(ax, direction)
axes[0].set_ylabel("extra widening, bank minus control\n(far - near median width, steps)")
axes[0].legend(frameon=False, fontsize=8, loc="lower left")
fig.suptitle(f"{TAG}: does the bank widen more than its fixed-width control? "
             f"(near {settings['lag_min']}-{MID:.1f}, far {MID:.1f}-{hi})", fontsize=10)
fig.tight_layout()
fig.savefig(out / "fig_primary.png", dpi=150)


# %%
def tuning_panel(ax, per_session, bin_edges):
    """
    ax = the axis
    per_session = list of (preferred lags, half B curves), one per session
    bin_edges = edges of the preferred-lag groups

    It plots the average half B tuning curves, with each curve scaled to peak at 1 and the cells grouped by their
    half A preferred lag.

    """
    preferred_lags = np.concatenate([pref for pref, _ in per_session])  # shape (cells over all sessions,)
    curves = np.concatenate([curve for _, curve in per_session], axis=1)  # shape (lags, cells over all sessions)
    curves = curves / np.nanmax(curves, axis=0)
    n_groups = len(bin_edges) - 1
    for group, (low, high) in enumerate(zip(bin_edges[:-1], bin_edges[1:])):
        in_group = (preferred_lags >= low) & (preferred_lags < high)
        mean_curve = np.nanmean(curves[:45, in_group], axis=1)
        color = plt.cm.viridis(group / (n_groups - 1))
        ax.plot(LAGS[:45], mean_curve, color=color, lw=2, label=f"pref {low}-{high - 1} (n={in_group.sum()})")


fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True, sharey=True)
for (direction, population), per_session in tuning.items():
    ax = axes[["bank", "control"].index(population), ["past", "future"].index(direction)]
    tuning_panel(ax, per_session, bin_edges=[2, 4, 6, 9, 13, 19, 31])
    ax.set(title=f"{population}, {direction}", ylabel="rate / max (half B)")
    ax.grid(color="0.92")
    ax.legend(frameon=False, fontsize=7)
for ax in axes[1]:
    ax.set_xlabel("lag (steps)")
fig.suptitle(f"{TAG}: average tuning curves on half B, cells grouped by preferred lag from half A "
             f"(S8b-style; split 0, draw 0)", fontsize=10)
fig.tight_layout()
fig.savefig(out / "fig_tuning.png", dpi=150)
print(out)
