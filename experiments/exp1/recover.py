"""
experiment 1: can the width measurement recover what we built into fake cells?

four groups of fake cells (bank and fixed-width control, each looking back to the last reward and ahead to the
next) fire along the paths the six ephys mice actually ran on maze_1 and maze_2 (dev sessions). each cell is
measured exactly the way a real neuron would be (the pre-registered rules in experiments/exp1/README.md). then the measured
widening is compared with what was built in (experiments/exp1/isolated.py, which has to run first).

run it with no arguments for the pre-registered main setting. settings can be changed on the command line, like
`pixi run python experiments/exp1/recover.py k=2 rule=mean splits=3 draws=2` or `... past=clamped` (all settings and their
defaults are in iofs.recover.DEFAULTS). the run is named after the settings that differ from the defaults
(recover.label), so the main setting writes experiments/exp1/runs/main/ and `k=2` writes experiments/exp1/runs/k=2/. each folder has
cells.pkl (every measured cell), primary.csv and truth.json (the main number, measured and built in),
measurable.csv, coverage_trials.csv and three figures.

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

K = settings["k"]  # the bank's sharpness
LAGS = np.arange(settings["max_lag"] + 1)  # every lag a tuning curve has a point for: 0, 1, ..., max_lag

# the math names follow the plan (docs/pp_v2.typ). all three are 1d arrays.
s = bank.rates(K, settings["lag_min"], settings["lag_max"], settings["per_decade"])  # the bank's decay rates
sigma = bank.control_sigma(K, s, settings["rule"])  # the fixed width of the control cells

# one isolated reward at step 0, then nothing for 299 steps
one_reward = np.zeros(300)
one_reward[0] = 1
one_reward_bank, tau = bank.post(bank.past(one_reward, s), s, K)  # tau = each bank cell's preferred lag (tau*)
# shape of one_reward_bank: (300 steps, cells). there is one cell per entry of tau.
one_reward_peak = one_reward_bank.max(axis=0)  # each bank cell's response at its preferred lag after one isolated reward


# %% [markdown]
# ## simulate: the expected firing rate of every cell on every step-visit
# a step-visit is the frames one trial spends on one step. all readouts are constant within a step-visit,
# so its spike count is poisson(rate x time spent), which is the same as summing per-frame poisson draws.

# %%
def simulate(session_folder, info):
    """
    session_folder = the session folder
    info = its session_info

    control cells are scaled so their average rate equals their bank partner's.

    simulates every cell along one session's real path.

    returns two entries, one per direction ("past", "future"). each one holds, for every navigation step-visit, its
    trial, its lag (moves since the last reward, or since the trial start if past=clamped, and moves until reward
    for the future), the time spent (s), and every cell's firing rate (Hz) for the bank and the control.

    """
    session = data.session(session_folder, files=["trials.htsv", "frames.trajectories.htsv", "frames.trialInfo.htsv"])
    frames, trials, _ = steps.session_steps(session)
    frame_times = frames.time.to_numpy()
    frames["dur"] = np.diff(frame_times, append=frame_times[-1])  # the time until the next frame

    # one row per step-visit (one trial on one step)
    nav_frames = frames[frames.nav]
    by_step_visit = nav_frames.groupby(["trial", "step"])
    assert (by_step_visit.past_lag.nunique(dropna=False) == 1).all()
    assert (by_step_visit.future_lag.nunique() == 1).all()
    step_visits = by_step_visit.agg(dur=("dur", "sum"), past_lag=("past_lag", "first"), future_lag=("future_lag", "first"))
    step_visits = step_visits.reset_index()
    assert step_visits.step.min() >= 0

    # responses[direction][population] is an array of shape (step-visits, cells).
    # direction is "past" or "future", population is "bank" or "control".
    n_visits, n_cells = len(step_visits), len(tau)
    responses = {
        "past": {"bank": np.zeros((n_visits, n_cells)), "control": np.zeros((n_visits, n_cells))},
        "future": {"bank": np.zeros((n_visits, n_cells)), "control": np.zeros((n_visits, n_cells))},
    }

    if settings["past"] == "continuous":  # every reward over the whole session counts (D6)
        # reward_pulses has one entry per step of the session: how many rewards happened on that step
        reward_pulses = np.bincount(trials.reward_step, minlength=frames.step.max() + 1).astype(float)
        past_bank = bank.post(bank.past(reward_pulses, s), s, K)[0]  # shape (session steps, cells)
        past_control = bank.fixed_past(reward_pulses, tau, sigma)  # shape (session steps, cells)
        responses["past"]["bank"] = past_bank[step_visits.step]
        responses["past"]["control"] = past_control[step_visits.step]
    else:  # clamped: moves since this trial's start
        cue_step_of_trial = trials.set_index("trial").cue_step
        step_visits["past_lag"] = step_visits.step - step_visits.trial.map(cue_step_of_trial)

    # the future always comes from one trial at a time. so does the past when it is clamped.
    sides = [("future", "end")]
    if settings["past"] == "clamped":
        sides.append(("past", "start"))

    for trial in trials.itertuples():  # one trial at a time
        in_trial = (step_visits.trial == trial.trial).to_numpy()  # True for this trial's step-visits
        if not in_trial.any():
            continue
        step_in_trial = step_visits.step[in_trial].to_numpy() - trial.cue_step  # 0 is the trial's first step
        n_moves = trial.reward_step - trial.cue_step
        for direction, pulse_at in sides:
            bank_response, control_response = recover.one_trial(n_moves, s, K, tau, sigma, pulse_at)
            # both have shape (n_moves + 1 steps of this trial, cells)
            responses[direction]["bank"][in_trial] = bank_response[step_in_trial]
            responses[direction]["control"][in_trial] = control_response[step_in_trial]

    sims = []
    for direction, response in responses.items():
        lags = step_visits[f"{direction}_lag"]
        has_lag = lags.notna().to_numpy()  # the continuous past has no known previous reward before the session's first reward
        durations = step_visits.dur.to_numpy()[has_lag]  # shape (step-visits,)

        # scale the bank so each cell peaks at peak_hz after one isolated reward. shape (step-visits, cells).
        bank_rates = response["bank"][has_lag] / one_reward_peak * settings["peak_hz"]
        control_rates = response["control"][has_lag]

        # each control cell gets the same mean rate as its bank partner (same tau*)
        bank_total_spikes = durations @ bank_rates  # expected spikes of each cell over the session, shape (cells,)
        control_total_spikes = durations @ control_rates
        control_rates = control_rates * bank_total_spikes / control_total_spikes
        assert np.allclose(durations @ bank_rates, durations @ control_rates)

        sims.append({
            "mouse": info["subject_ID"],
            "session": f"{session_folder.parent.name}/{session_folder.name}",
            "direction": direction,
            "trial": step_visits.trial.to_numpy()[has_lag],  # shape (step-visits,)
            "lag": lags.to_numpy()[has_lag].astype(int),  # shape (step-visits,)
            "dur": durations,  # shape (step-visits,)
            "rate": {  # each of shape (step-visits, cells)
                "bank": settings["baseline_hz"] + bank_rates,
                "control": settings["baseline_hz"] + control_rates,
            },
        })
    return sims


# sims has two entries per session (past and future), each one as described in simulate()
sims = []
for session_folder in data.sessions("ephys"):
    info = data._load(session_folder / "session_info.json")
    if data.is_lockbox(info):
        continue
    if not (session_folder / "trials.htsv").exists():  # m3 maze_1 day 3 has no files
        continue
    sims += simulate(session_folder, info)
print(len(sims) // 2, "sessions")

# %% [markdown]
# ## comparison range (rule 7), from coverage only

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

# one row per (direction, mouse), one column per lag. lags nobody reached get 0 trials.
coverage_table = trial_counts.unstack("lag").reindex(columns=LAGS).fillna(0)
fewest_trials = coverage_table.min(axis=0)  # per lag, the worst mouse and direction
lag_is_covered = fewest_trials >= settings["min_trials_per_mouse"]

# the comparison range runs from lag_min up to the last lag before the first gap in coverage
hi = settings["lag_min"]
while hi + 1 <= settings["lag_max"] and lag_is_covered[hi + 1]:
    hi += 1
assert lag_is_covered[settings["lag_min"]:hi + 1].all()

MID = np.sqrt(settings["lag_min"] * hi)  # near: lag_min <= preferred < MID, far: MID <= preferred <= hi
print(f"comparison range {settings['lag_min']}-{hi}, near/far split at {MID:.2f}")

# %% [markdown]
# ## measure (rules 1-6): split the trials, count spikes, preferred lag on half A, width on half B

# %%
rows = []  # one table of measured cells per (session, direction, population, split, draw)
tuning = {}  # tuning[(direction, population)] = list of (preferred lags, half B curves), for the tuning figure

for split in range(settings["splits"]):
    half_a_trials = {}  # session -> the trials in its half A
    for sim in sims:
        session = sim["session"]
        if session not in half_a_trials:  # the same trial split is used for past and future
            session_trials = []
            for other in sims:
                if other["session"] == session:
                    session_trials.append(other["trial"])
            session_trials = np.unique(np.concatenate(session_trials))
            half_a_trials[session] = rng.permutation(session_trials)[:len(session_trials) // 2]
        in_half_a = np.isin(sim["trial"], half_a_trials[session])  # shape (step-visits,)

        for population, rates in sim["rate"].items():
            expected_counts = rates * sim["dur"][:, None]  # shape (step-visits, cells)
            for draw in range(-1, settings["draws"]):  # draw -1 is the expected counts, with no spike noise
                if draw < 0:
                    counts = expected_counts
                else:
                    counts = rng.poisson(expected_counts).astype(float)

                preferred_lag, width, half_b_curves = recover.measure_cells(
                    sim["lag"], sim["dur"], counts, in_half_a, len(LAGS), settings["min_seconds_per_half"])
                # preferred_lag and width have shape (cells,), half_b_curves has shape (lags, cells)

                rows.append(pd.DataFrame({
                    "mouse": sim["mouse"], "session": session, "direction": sim["direction"],
                    "population": population, "split": split, "draw": draw,
                    "cell": np.arange(len(tau)), "tau_star": tau, "pref": preferred_lag, "width": width,
                }))
                if split == 0 and draw == 0:  # averaged tuning curves (like doohan S8b), first split and draw only
                    key = (sim["direction"], population)
                    tuning.setdefault(key, []).append((preferred_lag, half_b_curves))
    print("split", split, "done")

# one row per measured cell
cells = pd.concat(rows, ignore_index=True)
cells.to_pickle(out / "cells.pkl")

n_dropped = (cells.pref < 0).sum() // len(tau)
n_measurements = len(cells) // len(tau)
print("measurements dropped, half without usable data (session x direction x population x split x draw):",
      n_dropped, "of", n_measurements)

# wiring check: noise-free near future cells peak where they were built
near_future_bank = cells[(cells.draw < 0) & (cells.direction == "future") & (cells.population == "bank")
                         & (cells.tau_star < 8)]
assert (near_future_bank.pref - near_future_bank.tau_star).abs().median() <= 1

# %% [markdown]
# ## main result (rule 8): far minus near median width, bank minus control, per mouse and direction

# %%
cells["group"] = recover.group(cells.pref, settings["lag_min"], MID, hi)
compared = cells[cells.group != "out"]  # only cells whose preferred lag is near or far
widen = recover.widening(cells, settings["lag_min"], MID, hi)

# the fraction of cells with a measurable width, per mouse, direction, population and group (spike draws only)
with_spikes = compared[compared.draw >= 0]
with_spikes = with_spikes.assign(ok=with_spikes.width.notna())
measurable = with_spikes.groupby(["mouse", "direction", "population", "group"]).ok.mean()
measurable = measurable.unstack(["population", "group"])

# the built-in widening, from the isolated reward
reference = pd.read_csv(out.parent / "isolated" / "reference.csv")  # from experiments/exp1/isolated.py
reference = reference[(reference.k == K) & (reference.rule == settings["rule"])
                      & reference.population.str.startswith("past")]
reference_groups = reference.assign(group=recover.group(reference.tau_star, settings["lag_min"], MID, hi))
reference_groups = reference_groups.query("group != 'out'")
reference_medians = reference_groups.groupby(["population", "group"]).width.median().unstack("group")
built_in = reference_medians.far - reference_medians.near  # one value per population
truth = {"bank": built_in["past_bank"], "control": built_in["past_control"],
         "difference": built_in["past_bank"] - built_in["past_control"]}
(out / "truth.json").write_text(json.dumps({"lag_min": settings["lag_min"], "hi": int(hi), "mid": MID, "truth": truth},
                                           indent=2))


# mean and 95% interval over splits and draws, per mouse, direction and noise


def lower_95(values):
    return np.nanpercentile(values, 2.5)


def upper_95(values):
    return np.nanpercentile(values, 97.5)


draws_of_widen = widen.index.get_level_values("draw")
noise = np.where(draws_of_widen < 0, "expected", "spikes")
by_mouse_direction_noise = widen.groupby([widen.index.get_level_values("mouse"),
                                          widen.index.get_level_values("direction"), noise])
summary = by_mouse_direction_noise.agg(["mean", lower_95, upper_95])
# columns become bank_mean, bank_lo, bank_hi, control_mean, ..., difference_hi
short_stat = {"mean": "mean", "lower_95": "lo", "upper_95": "hi"}
summary.columns = [f"{name}_{short_stat[stat]}" for name, stat in summary.columns]
summary.index.names = ["mouse", "direction", "noise"]
summary.to_csv(out / "primary.csv")
measurable.to_csv(out / "measurable.csv")

rounded_truth = {}
for name, value in truth.items():
    rounded_truth[name] = round(value, 2)
print("built-in widening (isolated reward, far - near median width):", rounded_truth)
print(summary.round(2).to_string())
print(measurable.round(2).to_string())

# %% [markdown]
# ## figures

# %%
BLUE, ORANGE = "#257de0", "#f47230"  # the dataviz reference palette, validated for light mode
mice = sorted(cells.mouse.unique())
if settings["past"] == "clamped":
    PAST = "moves since trial start"
else:
    PAST = "moves since last reward"

# figure 1: recovered width against preferred lag, with the measurable fraction below
fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
spike_cells = cells[cells.draw >= 0]
for col, direction in enumerate(["past", "future"]):
    width_ax, measurable_ax = axes[0, col], axes[1, col]
    for population, color, linestyle in [("bank", BLUE, "-"), ("control", ORANGE, "--")]:
        in_range = spike_cells.pref.between(settings["lag_min"], settings["lag_max"])
        these = spike_cells[(spike_cells.direction == direction) & (spike_cells.population == population) & in_range]
        width_by_pref = these.groupby("pref").width
        quartiles = width_by_pref.quantile([0.25, 0.5, 0.75]).unstack()  # one row per preferred lag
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
    if direction == "past":
        title = f"{direction}: {PAST}"
    else:
        title = f"{direction}: moves until next reward"
    width_ax.set(title=title, ylabel="width, FWHM (moves)", ylim=(0, 45))
    measurable_ax.set(xlabel="preferred lag, estimated on the other half (moves)", ylabel="measurable", ylim=(0, 1.05))
axes[0, 0].legend(frameon=False, fontsize=8)
fig.suptitle(f"{TAG}: recovered width vs preferred lag, all mice (band: IQR over cells, sessions, splits, draws). Dotted: near/far split at {MID:.1f}", fontsize=10)
fig.tight_layout()
fig.savefig(out / "fig_width_vs_lag.png", dpi=150)

# figure 2: the main number per mouse, measured and built in
fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for ax, direction in zip(axes, ["past", "future"]):
    for j, (noise_kind, marker, color) in enumerate([("spikes", "o", "0.15"), ("expected", "s", "0.6")]):
        per_mouse = summary.xs((direction, noise_kind), level=("direction", "noise")).reindex(mice)
        x = np.arange(len(mice)) + (j - 0.5) * 0.2  # spikes slightly left, expected slightly right
        error_below = per_mouse.difference_mean - per_mouse.difference_lo
        error_above = per_mouse.difference_hi - per_mouse.difference_mean
        if noise_kind == "spikes":
            label = "spikes (95% over splits x draws)"
        else:
            label = "expected (no spike noise)"
        ax.errorbar(x, per_mouse.difference_mean, [error_below, error_above],
                    fmt=marker, color=color, ms=8, capsize=3, label=label)
    ax.axhline(truth["difference"], color=BLUE, lw=1.5, ls=":", label="built in (isolated reward)")
    ax.axhline(0, color="0.3", lw=1)
    ax.set(xticks=range(len(mice)), xticklabels=mice, title=direction, xlabel="mouse")
    ax.grid(color="0.92", axis="y")
axes[0].set_ylabel("extra widening, bank minus control\n(far - near median width, moves)")
axes[0].legend(frameon=False, fontsize=8, loc="lower left")
fig.suptitle(f"{TAG}: does the bank widen more than its fixed-width control? (near {settings['lag_min']}-{MID:.1f}, far {MID:.1f}-{hi})", fontsize=10)
fig.tight_layout()
fig.savefig(out / "fig_primary.png", dpi=150)

# figure 3: average half B tuning curves, cells grouped by their half A preferred lag
bins = [2, 4, 6, 9, 13, 19, 31]  # edges of the preferred-lag groups
fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True, sharey=True)
for (direction, population), per_session in tuning.items():
    ax = axes[["bank", "control"].index(population), ["past", "future"].index(direction)]
    preferred_lags = np.concatenate([pref for pref, _ in per_session])  # shape (cells over all sessions,)
    curves = np.concatenate([curve for _, curve in per_session], axis=1)  # shape (lags, cells over all sessions)
    curves = curves / np.nanmax(curves, axis=0)  # each curve peaks at 1
    for i, (low, high) in enumerate(zip(bins[:-1], bins[1:])):
        in_bin = (preferred_lags >= low) & (preferred_lags < high)
        mean_curve = np.nanmean(curves[:45, in_bin], axis=1)
        color = plt.cm.viridis(i / (len(bins) - 2))
        ax.plot(LAGS[:45], mean_curve, color=color, lw=2, label=f"pref {low}-{high - 1} (n={in_bin.sum()})")
    ax.set(title=f"{population}, {direction}", ylabel="rate / max (half B)")
    ax.grid(color="0.92")
    ax.legend(frameon=False, fontsize=7)
for ax in axes[1]:
    ax.set_xlabel("lag (moves)")
fig.suptitle(f"{TAG}: average tuning curves on half B, cells grouped by preferred lag from half A (S8b-style; split 0, draw 0)", fontsize=10)
fig.tight_layout()
fig.savefig(out / "fig_tuning.png", dpi=150)
print(out)
