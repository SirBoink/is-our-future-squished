"""
script for experiment 1, summarising the finished experiments/exp1/recover.py runs in experiments/exp1/runs/ with
three extra views, which are exploratory follow-ups that were not pre-registered.

1. across mice, which shows the main run's result with each mouse as one data point, with the per-mouse values,
   their mean and spread, how many mice are above zero, and future minus past for each mouse.
2. realistic cell counts, where the main number is recomputed many times over while keeping only n random cells
   per session (n = 5, 10, 20), to see whether the answer survives having as few tuned neurons as a real recording.
3. sensitivity, which shows the main number for every run (other k, other width rule, other firing rates, and the
   past clamped to the trial start), with one dot per mouse and what was built in for that setting.

The main run is experiments/exp1/runs/main/, and runs without a truth.json (because they were made before it
existed, or because they crashed) are skipped.

It writes experiments/exp1/runs/summary/.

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

    The numbers use spike noise and are averaged over splits and draws.

    It reads the per-mouse main number of one run.

    returns a table with the columns mouse, direction, bank, control and difference.

    """
    primary = pd.read_csv(folder / "primary.csv").query("noise == 'spikes'")
    primary = primary.rename(columns={"bank_mean": "bank", "control_mean": "control", "difference_mean": "difference"})
    return primary[["mouse", "direction", "bank", "control", "difference"]]


def count_above_0(values):
    return (values > 0).sum()


def fraction_above_0(values):
    return (values > 0).mean()


def lower_95(values):
    return np.nanpercentile(values, 2.5)


def upper_95(values):
    return np.nanpercentile(values, 97.5)


# one row per finished run, with its folder, its label, and everything in its truth.json (lag_min, hi, mid, truth)
runs = []
for folder in sorted((run.REPO / "experiments" / "exp1" / "runs").iterdir()):
    if not (folder / "truth.json").exists() or not (folder / "primary.csv").exists():
        continue
    params = json.loads((folder / "meta.json").read_text())["params"]
    # truth.json holds lag_min, hi, mid and truth
    truth_file = json.loads((folder / "truth.json").read_text())
    one_run = {"folder": folder, "label": recover.label(params)}
    one_run.update(truth_file)
    runs.append(one_run)
runs = pd.DataFrame(runs)
assert runs.label.is_unique, "two run folders have the same settings"
assert "main" in set(runs.label), "no finished main run with truth.json: run experiments/exp1/recover.py first"
main = runs.set_index("label").loc["main"]
run_names = [str(folder.name) for folder in runs.folder]
out = run.start("exp1", "summary", {"runs": run_names, "main": main.folder.name})
BLUE, ORANGE = "#257de0", "#f47230"

# %% [markdown]
# ## 1. across mice (main run)

# %%
# one row per (mouse, direction)
main_per_mouse = per_mouse(main.folder)

# one row per direction, with the spread of the per-mouse values
across = main_per_mouse.groupby("direction").difference.agg(["mean", "std", "min", "max", count_above_0])
across.columns = ["mean", "sd", "min", "max", "mice_above_0"]

# one row per mouse, with past and future side by side
past_future = main_per_mouse.pivot(index="mouse", columns="direction", values="difference")
past_future["future_minus_past"] = past_future.future - past_future.past
across.to_csv(out / "across_mice.csv")
past_future.to_csv(out / "per_mouse.csv")
print(across.round(2).to_string(), "\n", past_future.round(2).to_string())

fig, ax = plt.subplots(figsize=(5, 4.5))
# one grey line per mouse
for mouse, values in past_future.iterrows():
    ax.plot([0, 1], [values.past, values.future], color="0.75", lw=1, marker="o", ms=6, mfc="0.4", mec="0.4")
for x, direction in enumerate(["past", "future"]):
    ax.errorbar(x + 0.12, across.loc[direction, "mean"], across.loc[direction, "sd"],
                fmt="s", color="black", ms=8, capsize=4)
ax.axhline(main.truth["difference"], color=BLUE, lw=1.5, ls=":", label="built in")
ax.axhline(0, color="0.3", lw=1)
ax.set(xticks=[0, 1], xticklabels=["past", "future"], xlim=(-0.4, 1.4), ylim=(0, None),
       ylabel="extra widening, bank minus control (steps)",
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
REPEATS = 50
# one table per (n, repeat), with one row per (mouse, direction)
rows = []
for n in (5, 10, 20):
    for rep in range(REPEATS):
        keep = recover.pick_cells(cells.session, cells.cell, n, rng)
        widen = recover.widening(cells[keep], main.lag_min, main.mid, main.hi)
        # the mean over splits and draws
        widen = widen.groupby(level=["mouse", "direction"]).difference.mean()
        widen = widen.reset_index()
        rows.append(widen.assign(n=n, rep=rep))
all_cells = main_per_mouse[["mouse", "direction", "difference"]].assign(n=95, rep=0)
few = pd.concat(rows + [all_cells], ignore_index=True)
few.to_csv(out / "cell_counts.csv", index=False)

# one row per (n, direction, mouse), with the mean and the 95% range over the repeats
few_summary = few.groupby(["n", "direction", "mouse"]).difference.agg(
    mean="mean", lo=lower_95, hi=upper_95, above_0=fraction_above_0)
few_summary.to_csv(out / "cell_counts_summary.csv")
print(few_summary.round(2).to_string())

fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
ns = [5, 10, 20, 95]
for ax, direction in zip(axes, ["past", "future"]):
    for i, mouse in enumerate(sorted(main_per_mouse.mouse.unique())):
        # one row per n
        this_mouse = few_summary.xs((direction, mouse), level=("direction", "mouse")).reindex(ns)
        # the mice are placed side by side
        x = np.arange(len(ns)) + (i - 2.5) * 0.08
        error_below = this_mouse["mean"] - this_mouse.lo
        error_above = this_mouse.hi - this_mouse["mean"]
        ax.errorbar(x, this_mouse["mean"], [error_below, error_above], fmt="o", ms=4, color="0.3", capsize=2, lw=1)
    ax.axhline(main.truth["difference"], color=BLUE, lw=1.5, ls=":", label="built in")
    ax.axhline(0, color="0.3", lw=1)
    ax.set(xticks=range(len(ns)), xticklabels=[str(n) for n in ns], xlabel="tuned cells per session", title=direction)
    ax.grid(color="0.92", axis="y")
axes[0].set_ylabel("extra widening, bank minus control (steps)")
axes[0].legend(frameon=False, fontsize=8)
fig.suptitle(f"Fewer cells: each dot is one mouse (95% range over {REPEATS} random picks of cells; 95 = all cells)",
             fontsize=10)
fig.tight_layout()
fig.savefig(out / "fig_cell_counts.png", dpi=150)

# %% [markdown]
# ## 3. sensitivity, for every setting that has been run

# %%
# one row per (run, mouse, direction)
tables = []
for r in runs.itertuples():
    tables.append(per_mouse(r.folder).assign(label=r.label, truth=r.truth["difference"]))
sensitivity = pd.concat(tables)
sensitivity.to_csv(out / "sensitivity.csv", index=False)
order = ["main"] + sorted(set(sensitivity.label) - {"main"})
print(sensitivity.groupby(["label", "direction"]).difference.agg(["mean", "min", "max"]).round(2).to_string())

fig, axes = plt.subplots(2, 1, figsize=(max(8, 0.9 * len(order)), 8), sharex=True)
for ax, direction in zip(axes, ["past", "future"]):
    for x, label in enumerate(order):
        # one row per mouse
        this_run = sensitivity[(sensitivity.label == label) & (sensitivity.direction == direction)]
        # the mice are placed side by side
        spread = np.full(len(this_run), x) + np.linspace(-0.2, 0.2, len(this_run))
        ax.plot(spread, this_run.difference, "o", color="0.3", ms=5)
        ax.plot([x - 0.3, x + 0.3], [this_run.difference.mean()] * 2, color="black", lw=2)
        ax.plot([x - 0.3, x + 0.3], [this_run.truth.iloc[0]] * 2, color=BLUE, lw=1.5, ls=":")
    ax.axhline(0, color="0.3", lw=1)
    ax.set(ylabel="extra widening (steps)",
           title=f"{direction} (dots: mice; black: mean; dotted blue: built in for that setting)")
    ax.grid(color="0.92", axis="y")
axes[1].set_xticks(range(len(order)), order, rotation=30, ha="right")
fig.tight_layout()
fig.savefig(out / "fig_sensitivity.png", dpi=150)
print(out)
