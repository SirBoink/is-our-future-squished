"""
experiment 1, the isolated-reward ground truth.

there is one reward and no trajectory. for every cell of the four groups (bank and control, past and future) this
finds where it peaks and how wide it is (measure.width) on the whole-step grid. this is the reference for how much
widening was built in, and experiments/exp1/recover.py compares its measurements against it.

the main setting is k = 4 with the control sigma rule "mid". k = 1, 2, 8 and the rule "mean" are extras.
writes experiments/exp1/runs/isolated/ with reference.csv (every cell), summary.csv (slopes per setting) and two figures.

"""
# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from iofs import bank, measure, run

PARAMS = {"k": [1, 2, 4, 8], "rule": ["mid", "mean"], "main": [4, "mid"],
          "lag_min": 2, "lag_max": 30, "per_decade": 80, "n_steps": 300}
N = PARAMS["n_steps"]  # the slowest far flank (k = 1, tau* = 30) ends near lag 80
out = run.start("exp1", "isolated", PARAMS)


def isolated(k, rule):
    """
    k = the bank's sharpness
    rule = the control sigma rule

    for the past the reward is at step 0, so a row is steps since. for the future the reward is on a trial's last
    step, and the rows are flipped so a row is steps until.

    the response of every cell to one reward, at lags 0 to N-1.

    returns (tau*, sigma, {group: (lag, cell) array}).

    """
    s = bank.rates(k, PARAMS["lag_min"], PARAMS["lag_max"], PARAMS["per_decade"])
    sigma = bank.control_sigma(k, s, rule)
    f = np.zeros(N)
    f[0] = 1
    past, tau = bank.post(bank.past(f, s), s, k)
    return tau, sigma, {
        "past_bank": past,
        "future_bank": bank.post(bank.future(f[::-1], s), s, k)[0][::-1],
        "past_control": bank.fixed_past(f, tau, sigma),
        "future_control": bank.fixed_future(f[::-1], tau, sigma)[::-1],
    }


curves, tables = {}, []
for k in PARAMS["k"]:
    for rule in PARAMS["rule"]:
        tau, sigma, resp = isolated(k, rule)
        curves[k, rule] = tau, resp
        for pop, R in resp.items():
            peak, width = np.array([measure.width(r) for r in R.T]).T
            tables.append(pd.DataFrame({"k": k, "rule": rule, "sigma": sigma, "population": pop,
                                        "tau_star": tau, "peak": peak, "width": width}))
ref = pd.concat(tables, ignore_index=True)
control = ref.population.str.endswith("control")
ref["cut"] = control & (ref.tau_star - bank.FWHM * ref.sigma / 2 <= 1)  # the near flank is cut off by the silent lag 0
ref.to_csv(out / "reference.csv", index=False)

# %% [markdown]
# ## checks: the reference is what we meant to build in

# %%
for (k, rule), (tau, resp) in curves.items():
    assert np.allclose(resp["future_bank"], resp["past_bank"]), (k, rule)  # the future is the past mirrored
    assert np.allclose(resp["future_control"], resp["past_control"]), (k, rule)
assert ref.width.notna().all()  # every field has both flanks inside N steps
assert ((ref.peak - ref.tau_star).abs()[~control] <= 1).all()  # bank cells peak on a whole step next to tau*
assert (ref.peak == ref.tau_star.round())[control].all()
uncut = control & ~ref.cut
assert np.allclose(ref.width[uncut], bank.FWHM * ref.sigma[uncut], rtol=0.02)  # the control has one width
assert (ref.width[ref.cut] < bank.FWHM * ref.sigma[ref.cut]).all()


def slope(g):
    """
    g = a table of cells with the columns tau_star and width

    the log-log slope of width on tau*. 1 means width is proportional to lag, and 0 means it is constant.

    returns the slope.

    """
    return np.polyfit(np.log(g.tau_star), np.log(g.width), 1)[0]


rows = []
for (k, rule, pop), g in ref.groupby(["k", "rule", "population"]):
    is_control = pop.endswith("control")
    rows.append({"k": k, "rule": rule, "population": pop, "sigma": g.sigma.iloc[0],
                 "slope_all": slope(g),
                 "slope_clean": slope(g[~g.cut] if is_control else g[g.tau_star >= 8]),  # uncut controls, bank tau* >= 8 (the whole-step grid coarsens below)
                 "n_cells": len(g), "n_cut": g.cut.sum(),
                 "full_width_from_tau": g.tau_star[~g.cut].min() if is_control else np.nan,
                 "width_min": g.width.min(), "width_max": g.width.max()})
summary = pd.DataFrame(rows)
bank_rows = ~summary.population.str.endswith("control")
assert summary.slope_clean[bank_rows].between(0.97, 1.03).all()  # weber
assert (summary.slope_clean[~bank_rows].abs() < 0.01).all()
summary.to_csv(out / "summary.csv", index=False)
print(summary.round(3).to_string())

# %% [markdown]
# ## figures. past and future are identical (checked above), so one panel stands for both

# %%
BLUE, ORANGE = "#257de0", "#f47230"  # the dataviz reference palette, validated for light mode


def width_panel(ax, k, rule):
    """
    ax = the matplotlib axis
    k, rule = the setting to plot

    plots width against preferred lag for the bank and the control.

    returns nothing, it draws on ax.

    """
    g = ref[(ref.k == k) & (ref.rule == rule)]
    b, c = g[g.population == "past_bank"], g[g.population == "past_control"]
    ax.plot(b.tau_star, b.width, color=BLUE, lw=2, label="bank (Post)")
    ax.plot(c.tau_star, c.width, color=ORANGE, lw=2, ls="--", label="fixed-width control")
    if c.cut.any():
        ax.axvline(c.tau_star[~c.cut].min(), color="0.6", lw=1, ls=":")
    ax.set(xlabel="preferred lag τ* (steps)", ylabel="width, FWHM (steps)", title=f"k = {k}, σ rule {rule}")
    ax.grid(color="0.92")


k0, rule0 = PARAMS["main"]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
width_panel(a1, k0, rule0)
a1.legend(frameon=False)
tau, resp = curves[k0, rule0]
lag = np.arange(60)

for x in (2, 8, 15, 30):  # spaced out so the labels don't overlap
    i = np.argmin(np.abs(tau - x))
    for pop, col, ls in [("past_bank", BLUE, "-"), ("past_control", ORANGE, "--")]:
        r = resp[pop][:60, i]
        a2.plot(lag, r / r.max(), color=col, lw=2, ls=ls)
    a2.annotate(f"τ*={tau[i]:.0f}", (tau[i], 1.02), ha="center", fontsize=8)
a2.set(xlabel="lag (steps since / until reward)", ylabel="response / peak", title=f"example cells, k = {k0}, σ rule {rule0}", ylim=(0, 1.1))
a2.grid(color="0.92")
fig.suptitle("Isolated-reward ground truth (dotted line: control cells left of it are cut by lag 0)", fontsize=10)
fig.tight_layout()
fig.savefig(out / "fig_main.png", dpi=150)

fig, axes = plt.subplots(2, 4, figsize=(16, 7))
for row, rule in zip(axes, PARAMS["rule"]):
    for ax, k in zip(row, PARAMS["k"]):
        width_panel(ax, k, rule)
axes[0, 0].legend(frameon=False)
fig.tight_layout()
fig.savefig(out / "fig_sweep.png", dpi=150)
print(out)
