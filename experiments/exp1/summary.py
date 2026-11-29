"""
experiment 1 summary. it reads the finished experiments/exp1/recover.py runs in experiments/exp1/runs/ and makes three extra views.
these are exploratory follow-ups, they were not pre-registered.

1. across mice. the main run's result with each mouse as one data point: the per-mouse values, their mean and
   spread, how many mice are above zero, and future minus past per mouse.
2. realistic cell counts. the main number is recomputed keeping only n random cells per session (n = 5, 10, 20),
   many times over, to see whether the answer survives having as few tuned neurons as a real recording.
3. sensitivity. the main number for every run (other k, other width rule, other firing rates, past clamped to the
   trial start), with one dot per mouse and what was built in for that setting.

the main run is experiments/exp1/runs/main/. runs without truth.json (made before it existed, or crashed) are skipped.
writes experiments/exp1/runs/summary/.

"""
# %%
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from iofs import recover, run

def per_mouse(folder):
    """
    folder = the run folder

    the numbers use spike noise and are averaged over splits and draws.

    the per-mouse main number of one run.

    returns a table with the columns mouse, direction, bank, control and difference.

    """
    t = pd.read_csv(folder / "primary.csv").query("noise == 'spikes'")
    return t.rename(columns={"bank_mean": "bank", "control_mean": "control", "difference_mean": "difference"})[
        ["mouse", "direction", "bank", "control", "difference"]]


runs = []
for folder in sorted((run.REPO / "experiments" / "exp1" / "runs").iterdir()):
    if (folder / "truth.json").exists() and (folder / "primary.csv").exists():
        params = json.loads((folder / "meta.json").read_text())["params"]
        runs.append({"folder": folder, "label": recover.label(params), **json.loads((folder / "truth.json").read_text())})
runs = pd.DataFrame(runs)
assert runs.label.is_unique, "two run folders have the same settings"
assert "main" in set(runs.label), "no finished main run with truth.json: run experiments/exp1/recover.py first"
main = runs.set_index("label").loc["main"]
out = run.start("exp1", "summary", {"runs": [str(f.name) for f in runs.folder], "main": main.folder.name})
BLUE, ORANGE = "#257de0", "#f47230"

# %% [markdown]
# ## 1. across mice (main run)

# %%
pm = per_mouse(main.folder)
across = pm.groupby("direction").difference.agg(["mean", "std", "min", "max", lambda v: (v > 0).sum()])
across.columns = ["mean", "sd", "min", "max", "mice_above_0"]
fp = pm.pivot(index="mouse", columns="direction", values="difference")
fp["future_minus_past"] = fp.future - fp.past
across.to_csv(out / "across_mice.csv")
fp.to_csv(out / "per_mouse.csv")
print(across.round(2).to_string(), "\n", fp.round(2).to_string())

fig, ax = plt.subplots(figsize=(5, 4.5))
for m, r in fp.iterrows():
    ax.plot([0, 1], [r.past, r.future], color="0.75", lw=1, marker="o", ms=6, mfc="0.4", mec="0.4")
for x, d in enumerate(["past", "future"]):
    ax.errorbar(x + 0.12, across.loc[d, "mean"], across.loc[d, "sd"], fmt="s", color="black", ms=8, capsize=4)
ax.axhline(main.truth["difference"], color=BLUE, lw=1.5, ls=":", label="built in")
ax.axhline(0, color="0.3", lw=1)
ax.set(xticks=[0, 1], xticklabels=["past", "future"], xlim=(-0.4, 1.4), ylim=(0, None),
       ylabel="extra widening, bank minus control (moves)",
       title="Grey: one mouse. Black: mean ± SD over mice")
ax.legend(frameon=False, fontsize=8, loc="lower right")
ax.grid(color="0.92", axis="y")
fig.tight_layout()
fig.savefig(out / "fig_across_mice.png", dpi=150)

# %% [markdown]
# ## 2. realistic cell counts (main run, spike draws only)

# %%
cells = pd.read_pickle(main.folder / "cells.pkl").query("draw >= 0")
rng = np.random.default_rng(0)
REPEATS, rows = 50, []
for n in (5, 10, 20):
    for rep in range(REPEATS):
        keep = recover.pick_cells(cells.session, cells.cell, n, rng)
        w = recover.widening(cells[keep], main.lag_min, main.mid, main.hi)
        w = w.groupby(level=["mouse", "direction"]).difference.mean().reset_index()  # the mean over splits and draws
        rows.append(w.assign(n=n, rep=rep))
full = pm[["mouse", "direction", "difference"]].assign(n=95, rep=0)
few = pd.concat(rows + [full], ignore_index=True)
few.to_csv(out / "cell_counts.csv", index=False)
fc = few.groupby(["n", "direction", "mouse"]).difference.agg(
    mean="mean", lo=lambda v: np.nanpercentile(v, 2.5), hi=lambda v: np.nanpercentile(v, 97.5),
    above_0=lambda v: (v > 0).mean())
fc.to_csv(out / "cell_counts_summary.csv")
print(fc.round(2).to_string())

fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
ns = [5, 10, 20, 95]
for ax, d in zip(axes, ["past", "future"]):
    for i, m in enumerate(sorted(pm.mouse.unique())):
        t = fc.xs((d, m), level=("direction", "mouse")).reindex(ns)
        x = np.arange(len(ns)) + (i - 2.5) * 0.08
        ax.errorbar(x, t["mean"], [t["mean"] - t.lo, t.hi - t["mean"]], fmt="o", ms=4, color="0.3", capsize=2, lw=1)
    ax.axhline(main.truth["difference"], color=BLUE, lw=1.5, ls=":", label="built in")
    ax.axhline(0, color="0.3", lw=1)
    ax.set(xticks=range(len(ns)), xticklabels=[f"{n}" for n in ns], xlabel="tuned cells per session", title=d)
    ax.grid(color="0.92", axis="y")
axes[0].set_ylabel("extra widening, bank minus control (moves)")
axes[0].legend(frameon=False, fontsize=8)
fig.suptitle(f"Fewer cells: each dot is one mouse (95% range over {REPEATS} random picks of cells; 95 = all cells)", fontsize=10)
fig.tight_layout()
fig.savefig(out / "fig_cell_counts.png", dpi=150)

# %% [markdown]
# ## 3. sensitivity: every setting that has been run

# %%
sens = pd.concat([per_mouse(r.folder).assign(label=r.label, truth=r.truth["difference"]) for r in runs.itertuples()])
sens.to_csv(out / "sensitivity.csv", index=False)
order = ["main"] + sorted(set(sens.label) - {"main"})
print(sens.groupby(["label", "direction"]).difference.agg(["mean", "min", "max"]).round(2).to_string())

fig, axes = plt.subplots(2, 1, figsize=(max(8, 0.9 * len(order)), 8), sharex=True)
for ax, d in zip(axes, ["past", "future"]):
    for x, lab in enumerate(order):
        t = sens[(sens.label == lab) & (sens.direction == d)]
        ax.plot(np.full(len(t), x) + np.linspace(-0.2, 0.2, len(t)), t.difference, "o", color="0.3", ms=5)
        ax.plot([x - 0.3, x + 0.3], [t.difference.mean()] * 2, color="black", lw=2)
        ax.plot([x - 0.3, x + 0.3], [t.truth.iloc[0]] * 2, color=BLUE, lw=1.5, ls=":")
    ax.axhline(0, color="0.3", lw=1)
    ax.set(ylabel="extra widening (moves)", title=f"{d} (dots: mice; black: mean; dotted blue: built in for that setting)")
    ax.grid(color="0.92", axis="y")
axes[1].set_xticks(range(len(order)), order, rotation=30, ha="right")
fig.tight_layout()
fig.savefig(out / "fig_sensitivity.png", dpi=150)
print(out)
