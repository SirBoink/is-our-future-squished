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

P, _ = recover.overrides(sys.argv[1:], recover.DEFAULTS)
assert P["past"] in ("continuous", "clamped")
TAG = recover.label(P)
out = run.start("exp1", TAG, P)
rng = np.random.default_rng(P["seed"])
K, LAGS = P["k"], np.arange(P["max_lag"] + 1)
s = bank.rates(K, P["lag_min"], P["lag_max"], P["per_decade"])
sigma = bank.control_sigma(K, s, P["rule"])
iso = np.zeros(300)
iso[0] = 1
iso_bank, tau = bank.post(bank.past(iso, s), s, K)
iso_peak = iso_bank.max(0)  # each bank cell's response at its preferred lag after one isolated reward


# %% [markdown]
# ## simulate: the expected firing rate of every cell on every step-visit
# a step-visit is the frames one trial spends on one step. all readouts are constant within a step-visit,
# so its spike count is poisson(rate x time spent), which is the same as summing per-frame poisson draws.

# %%
def simulate(p, info):
    """
    p = the session folder
    info = its session_info

    control cells are scaled so their average rate equals their bank partner's.

    simulates every cell along one session's real path.

    returns two entries, one per direction ("past", "future"). each one holds, for every navigation step-visit, its
    trial, its lag (moves since the last reward, or since the trial start if past=clamped, and moves until reward
    for the future), the time spent (s), and every cell's firing rate (Hz) for the bank and the control.

    """
    d = data.session(p, files=["trials.htsv", "frames.trajectories.htsv", "frames.trialInfo.htsv"])
    fr, tr, _ = steps.session_steps(d)
    fr["dur"] = np.diff(fr.time.to_numpy(), append=fr.time.iloc[-1])  # the time until the next frame
    nav = fr[fr.nav]
    g = nav.groupby(["trial", "step"])
    assert (g.past_lag.nunique(dropna=False) == 1).all() and (g.future_lag.nunique() == 1).all()
    seg = g.agg(dur=("dur", "sum"), past_lag=("past_lag", "first"), future_lag=("future_lag", "first")).reset_index()
    assert seg.step.min() >= 0

    empty = {"bank": np.zeros((len(seg), len(tau))), "control": np.zeros((len(seg), len(tau)))}
    resp = {"past": empty, "future": {k: v.copy() for k, v in empty.items()}}
    if P["past"] == "continuous":  # every reward over the whole session counts (D6)
        pulses = np.bincount(tr.reward_step, minlength=fr.step.max() + 1).astype(float)
        resp["past"] = {"bank": bank.post(bank.past(pulses, s), s, K)[0][seg.step],
                        "control": bank.fixed_past(pulses, tau, sigma)[seg.step]}
    else:  # clamped: moves since this trial's start
        seg["past_lag"] = seg.step - seg.trial.map(tr.set_index("trial").cue_step)
    for t in tr.itertuples():  # one trial at a time
        rows = (seg.trial == t.trial).to_numpy()
        if not rows.any():
            continue
        i = seg.step[rows].to_numpy() - t.cue_step
        sides = [("future", "end")] + ([("past", "start")] if P["past"] == "clamped" else [])
        for direction, at in sides:
            b, c = recover.one_trial(t.reward_step - t.cue_step, s, K, tau, sigma, at)
            resp[direction]["bank"][rows], resp[direction]["control"][rows] = b[i], c[i]

    sims = []
    for direction, r in resp.items():
        lag = seg[f"{direction}_lag"]
        keep = lag.notna().to_numpy()  # the continuous past has no known previous reward before the session's first reward
        dur = seg.dur.to_numpy()[keep]
        b = r["bank"][keep] / iso_peak * P["peak_hz"]
        c = r["control"][keep]
        c = c * (dur @ b) / (dur @ c)  # each control cell gets the same mean rate as its bank partner (same tau*)
        assert np.allclose(dur @ b, dur @ c)
        sims.append({"mouse": info["subject_ID"], "session": f"{p.parent.name}/{p.name}", "direction": direction,
                     "trial": seg.trial.to_numpy()[keep], "lag": lag.to_numpy()[keep].astype(int), "dur": dur,
                     "rate": {"bank": P["baseline_hz"] + b, "control": P["baseline_hz"] + c}})
    return sims


sims = []
for p in data.sessions("ephys"):
    info = data._load(p / "session_info.json")
    if data.is_lockbox(info) or not (p / "trials.htsv").exists():  # m3 maze_1 day 3 has no files
        continue
    sims += simulate(p, info)
print(len(sims) // 2, "sessions")

# %% [markdown]
# ## comparison range (rule 7), from coverage only

# %%
cov = pd.DataFrame([{"mouse": x["mouse"], "direction": x["direction"], "lag": l, "trial": f'{x["session"]}/{t}'}
                    for x in sims for l, t in set(zip(x["lag"], x["trial"]))])
reach = cov.groupby(["direction", "mouse", "lag"]).trial.nunique().unstack("lag").reindex(columns=LAGS).fillna(0).min(axis=0)
ok = (reach >= P["min_trials_per_mouse"]).reindex(LAGS)
hi = P["lag_min"]
while hi + 1 <= P["lag_max"] and ok[hi + 1]:
    hi += 1
assert ok[P["lag_min"]:hi + 1].all()
MID = np.sqrt(P["lag_min"] * hi)  # near: lag_min <= preferred < MID, far: MID <= preferred <= hi
print(f"comparison range {P['lag_min']}-{hi}, near/far split at {MID:.2f}")
cov.groupby(["direction", "mouse", "lag"]).trial.nunique().to_csv(out / "coverage_trials.csv")

# %% [markdown]
# ## measure (rules 1-6): split the trials, count spikes, preferred lag on half A, width on half B

# %%
rows, tuning = [], {}
for split in range(P["splits"]):
    halves = {}
    for x in sims:
        if x["session"] not in halves:  # the same trial split is used for past and future
            trials = np.unique(np.concatenate([y["trial"] for y in sims if y["session"] == x["session"]]))
            halves[x["session"]] = rng.permutation(trials)[:len(trials) // 2]
        half_a = np.isin(x["trial"], halves[x["session"]])
        for pop, rate in x["rate"].items():
            mu = rate * x["dur"][:, None]
            for draw in range(-1, P["draws"]):  # draw -1 is the expected counts, with no spike noise
                counts = mu if draw < 0 else rng.poisson(mu).astype(float)
                pref, width, curve_b = recover.measure_cells(x["lag"], x["dur"], counts, half_a, len(LAGS),
                                                             P["min_seconds_per_half"])
                rows.append(pd.DataFrame({"mouse": x["mouse"], "session": x["session"], "direction": x["direction"],
                                          "population": pop, "split": split, "draw": draw, "cell": np.arange(len(tau)),
                                          "tau_star": tau, "pref": pref, "width": width}))
                if split == 0 and draw == 0:  # averaged tuning curves (like doohan S8b), first split and draw only
                    tuning.setdefault((x["direction"], pop), []).append((pref, curve_b))
    print("split", split, "done")
cells = pd.concat(rows, ignore_index=True)
cells.to_pickle(out / "cells.pkl")
print("measurements dropped, half without usable data (session x direction x population x split x draw):",
      (cells.pref < 0).sum() // len(tau), "of", len(cells) // len(tau))
e = cells[(cells.draw < 0) & (cells.direction == "future") & (cells.population == "bank") & (cells.tau_star < 8)]
assert (e.pref - e.tau_star).abs().median() <= 1  # wiring check: noise-free near future cells peak where they were built

# %% [markdown]
# ## main result (rule 8): far minus near median width, bank minus control, per mouse and direction

# %%
cells["group"] = recover.group(cells.pref, P["lag_min"], MID, hi)
g = cells[cells.group != "out"]
widen = recover.widening(cells, P["lag_min"], MID, hi)
measurable = g[g.draw >= 0].assign(ok=g.width.notna()).groupby(["mouse", "direction", "population", "group"]).ok.mean().unstack(["population", "group"])

ref = pd.read_csv(out.parent / "isolated" / "reference.csv")  # from experiments/exp1/isolated.py
ref = ref[(ref.k == K) & (ref.rule == P["rule"]) & ref.population.str.startswith("past")]
rm = ref.assign(group=recover.group(ref.tau_star, P["lag_min"], MID, hi)).query("group != 'out'")
rm = rm.groupby(["population", "group"]).width.median().unstack("group")
truth = rm.far - rm.near
truth = {"bank": truth["past_bank"], "control": truth["past_control"], "difference": truth["past_bank"] - truth["past_control"]}
(out / "truth.json").write_text(json.dumps({"lag_min": P["lag_min"], "hi": int(hi), "mid": MID, "truth": truth}, indent=2))

noise = np.where(widen.index.get_level_values("draw") < 0, "expected", "spikes")
summary = widen.groupby([widen.index.get_level_values("mouse"), widen.index.get_level_values("direction"), noise]).agg(
    ["mean", lambda v: np.nanpercentile(v, 2.5), lambda v: np.nanpercentile(v, 97.5)])
summary.columns = [f"{a}_{['mean', 'lo', 'hi'][i % 3]}" for i, (a, _) in enumerate(summary.columns)]
summary.index.names = ["mouse", "direction", "noise"]
summary.to_csv(out / "primary.csv")
measurable.to_csv(out / "measurable.csv")
print("built-in widening (isolated reward, far - near median width):", {k: round(v, 2) for k, v in truth.items()})
print(summary.round(2).to_string())
print(measurable.round(2).to_string())

# %% [markdown]
# ## figures

# %%
BLUE, ORANGE = "#257de0", "#f47230"  # the dataviz reference palette, validated for light mode
mice = sorted(cells.mouse.unique())
PAST = "moves since trial start" if P["past"] == "clamped" else "moves since last reward"

fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
spk = cells[cells.draw >= 0]
for col, direction in enumerate(["past", "future"]):
    ax, ax2 = axes[0, col], axes[1, col]
    for pop, colr, ls in [("bank", BLUE, "-"), ("control", ORANGE, "--")]:
        d = spk[(spk.direction == direction) & (spk.population == pop) & spk.pref.between(P["lag_min"], P["lag_max"])]
        q = d.groupby("pref").width.quantile([0.25, 0.5, 0.75]).unstack()
        ax.plot(q.index, q[0.5], color=colr, lw=2, ls=ls, label=f"{pop}, recovered (median)")
        ax.fill_between(q.index, q[0.25], q[0.75], color=colr, alpha=0.15, lw=0)
        r = ref[ref.population == f"past_{pop}"]
        ax.plot(r.tau_star, r.width, color=colr, lw=1, ls=":", label=f"{pop}, built in")
        ax2.plot(q.index, d.groupby("pref").width.apply(lambda w: w.notna().mean()), color=colr, lw=2, ls=ls)
    for a in (ax, ax2):
        a.axvline(MID, color="0.6", lw=1, ls=":")
        a.grid(color="0.92")
    ax.set(title=f"{direction}: {PAST if direction == 'past' else 'moves until next reward'}",
           ylabel="width, FWHM (moves)", ylim=(0, 45))
    ax2.set(xlabel="preferred lag, estimated on the other half (moves)", ylabel="measurable", ylim=(0, 1.05))
axes[0, 0].legend(frameon=False, fontsize=8)
fig.suptitle(f"{TAG}: recovered width vs preferred lag, all mice (band: IQR over cells, sessions, splits, draws). Dotted: near/far split at {MID:.1f}", fontsize=10)
fig.tight_layout()
fig.savefig(out / "fig_width_vs_lag.png", dpi=150)

fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for ax, direction in zip(axes, ["past", "future"]):
    for j, (nz, mk, colr) in enumerate([("spikes", "o", "0.15"), ("expected", "s", "0.6")]):
        sm = summary.xs((direction, nz), level=("direction", "noise")).reindex(mice)
        x = np.arange(len(mice)) + (j - 0.5) * 0.2
        ax.errorbar(x, sm.difference_mean, [sm.difference_mean - sm.difference_lo, sm.difference_hi - sm.difference_mean],
                    fmt=mk, color=colr, ms=8, capsize=3, label=f"{nz}" + (" (95% over splits x draws)" if nz == "spikes" else " (no spike noise)"))
    ax.axhline(truth["difference"], color=BLUE, lw=1.5, ls=":", label="built in (isolated reward)")
    ax.axhline(0, color="0.3", lw=1)
    ax.set(xticks=range(len(mice)), xticklabels=mice, title=direction, xlabel="mouse")
    ax.grid(color="0.92", axis="y")
axes[0].set_ylabel("extra widening, bank minus control\n(far - near median width, moves)")
axes[0].legend(frameon=False, fontsize=8, loc="lower left")
fig.suptitle(f"{TAG}: does the bank widen more than its fixed-width control? (near {P['lag_min']}-{MID:.1f}, far {MID:.1f}-{hi})", fontsize=10)
fig.tight_layout()
fig.savefig(out / "fig_primary.png", dpi=150)

bins = [2, 4, 6, 9, 13, 19, 31]
fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True, sharey=True)
for (direction, pop), lst in tuning.items():
    ax = axes[["bank", "control"].index(pop), ["past", "future"].index(direction)]
    pref = np.concatenate([p for p, _ in lst])
    cur = np.concatenate([c for _, c in lst], axis=1)
    cur = cur / np.nanmax(cur, axis=0)
    for i, (lo, up) in enumerate(zip(bins[:-1], bins[1:])):
        m = (pref >= lo) & (pref < up)
        ax.plot(LAGS[:45], np.nanmean(cur[:45, m], axis=1), color=plt.cm.viridis(i / (len(bins) - 2)), lw=2, label=f"pref {lo}-{up - 1} (n={m.sum()})")
    ax.set(title=f"{pop}, {direction}", ylabel="rate / max (half B)")
    ax.grid(color="0.92")
    ax.legend(frameon=False, fontsize=7)
for ax in axes[1]:
    ax.set_xlabel("lag (moves)")
fig.suptitle(f"{TAG}: average tuning curves on half B, cells grouped by preferred lag from half A (S8b-style; split 0, draw 0)", fontsize=10)
fig.tight_layout()
fig.savefig(out / "fig_tuning.png", dpi=150)
print(out)
