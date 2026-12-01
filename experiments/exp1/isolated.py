"""
script for experiment 1, building the isolated-reward ground truth.

There is one reward and no trajectory, and for every cell of the four groups (bank and control, past and future)
it finds where the cell peaks and how wide it is (measure.width) on the whole-step grid, which is the reference
for how much widening was built in, and experiments/exp1/recover.py compares its measurements against it.

The main setting is k = 4 with the control sigma rule "mid", while k = 1, 2, 8 and the rule "mean" are extras.

It writes experiments/exp1/runs/isolated/ with reference.csv (every cell), summary.csv (the slopes per setting) and
two figures.

"""
# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from iofs import bank, measure, run

settings = {"k": [1, 2, 4, 8], "rule": ["mid", "mean"], "main": [4, "mid"],
            "lag_min": 2, "lag_max": 30, "per_decade": 80, "n_steps": 300}
# the slowest far flank (k = 1, tau* = 30) ends near lag 80
N = settings["n_steps"]
out = run.start("exp1", "isolated", settings)


def isolated(k, rule):
    """
    k = the bank's sharpness
    rule = the control sigma rule

    For the past the reward is at step 0, so a row is the steps since the reward, while for the future the reward
    is on a trial's last step, and the rows are flipped so that a row is the steps until the reward.

    It gives the response of every cell to one reward, at lags 0 to N-1.

    returns (tau*, sigma, {group: (lag, cell) array}).

    """
    s = bank.rates(k, settings["lag_min"], settings["lag_max"], settings["per_decade"])
    sigma = bank.control_sigma(k, s, rule)
    # there is one reward, at step 0
    f = np.zeros(N)
    f[0] = 1
    # this is the same reward, but on the last step
    f_reversed = f[::-1]

    past_bank, tau = bank.post(bank.past(f, s), s, k)
    future_bank_reversed, _ = bank.post(bank.future(f_reversed, s), s, k)
    # row i is i steps until the reward
    future_bank = future_bank_reversed[::-1]
    past_control = bank.fixed_past(f, tau, sigma)
    future_control = bank.fixed_future(f_reversed, tau, sigma)[::-1]
    # each response is shaped (N lags, cells)
    responses = {
        "past_bank": past_bank,
        "future_bank": future_bank,
        "past_control": past_control,
        "future_control": future_control,
    }
    return tau, sigma, responses


def measure_cells(cell_responses):
    """
    cell_responses = one population's responses, shaped (N lags, cells)

    returns (peaks, widths), each an array with one value per cell (from measure.width).

    """
    peaks = []
    widths = []
    # one_cell has the shape (N lags,)
    for one_cell in cell_responses.T:
        peak, width = measure.width(one_cell)
        peaks.append(peak)
        widths.append(width)
    return np.array(peaks, dtype=float), np.array(widths, dtype=float)


# %%
# (k, rule) -> (tau*, responses)
curves = {}
# one table of cells per (k, rule, population)
tables = []
for k in settings["k"]:
    for rule in settings["rule"]:
        tau, sigma, responses = isolated(k, rule)
        curves[k, rule] = (tau, responses)
        for population, cell_responses in responses.items():
            peaks, widths = measure_cells(cell_responses)
            tables.append(pd.DataFrame({"k": k, "rule": rule, "sigma": sigma, "population": population,
                                        "tau_star": tau, "peak": peaks, "width": widths}))

# one row per cell, for every setting and population
reference = pd.concat(tables, ignore_index=True)
control = reference.population.str.endswith("control")
# the control's near half-height point
near_flank = reference.tau_star - bank.FWHM * reference.sigma / 2
# a cut cell has its near flank cut off by the silent lag 0
reference["cut"] = control & (near_flank <= 1)
reference.to_csv(out / "reference.csv", index=False)

# %% [markdown]
# ## checks that the reference is what we meant to build in

# %%
for (k, rule), (tau, responses) in curves.items():
    # the future is the past, mirrored
    assert np.allclose(responses["future_bank"], responses["past_bank"]), (k, rule)
    assert np.allclose(responses["future_control"], responses["past_control"]), (k, rule)
# every field has both of its flanks inside N steps
assert reference.width.notna().all()
peak_offset = (reference.peak - reference.tau_star).abs()
# bank cells peak on a whole step next to tau*
assert (peak_offset[~control] <= 1).all()
assert (reference.peak == reference.tau_star.round())[control].all()
uncut = control & ~reference.cut
cut = reference.cut
# the control has one width
assert np.allclose(reference.width[uncut], bank.FWHM * reference.sigma[uncut], rtol=0.02)
assert (reference.width[cut] < bank.FWHM * reference.sigma[cut]).all()

# %% [markdown]
# ## how width grows with tau*, per setting and population

# %%
def slope(cells):
    """
    cells = a table of cells with the columns tau_star and width

    It fits the log-log slope of width on tau*, where 1 means that the width is proportional to the lag and 0
    means that it is constant.

    returns the slope.

    """
    slope_value, _ = np.polyfit(np.log(cells.tau_star), np.log(cells.width), 1)
    return slope_value


# one row per (k, rule, population)
rows = []
for (k, rule, population), cells in reference.groupby(["k", "rule", "population"]):
    # the clean cells are the uncut controls and the bank cells with tau* >= 8, because the whole-step grid is
    # coarse below that
    if population.endswith("control"):
        clean_cells = cells[~cells.cut]
        # the first control cell that isn't cut
        full_width_from_tau = cells.tau_star[~cells.cut].min()
    else:
        clean_cells = cells[cells.tau_star >= 8]
        full_width_from_tau = np.nan
    rows.append({"k": k, "rule": rule, "population": population, "sigma": cells.sigma.iloc[0],
                 "slope_all": slope(cells),
                 "slope_clean": slope(clean_cells),
                 "n_cells": len(cells), "n_cut": cells.cut.sum(),
                 "full_width_from_tau": full_width_from_tau,
                 "width_min": cells.width.min(), "width_max": cells.width.max()})
summary = pd.DataFrame(rows)
bank_rows = ~summary.population.str.endswith("control")
# width grows in proportion to tau* (weber's law)
assert summary.slope_clean[bank_rows].between(0.97, 1.03).all()
assert (summary.slope_clean[~bank_rows].abs() < 0.01).all()
summary.to_csv(out / "summary.csv", index=False)
print(summary.round(3).to_string())

# %% [markdown]
# ## figures, where past and future are identical (checked above), so one panel stands for both

# %%
# the dataviz reference palette, validated for light mode
BLUE, ORANGE = "#257de0", "#f47230"


def width_panel(ax, k, rule):
    """
    ax = the matplotlib axis
    k, rule = the setting to plot

    It plots width against preferred lag for the bank and the control.

    returns nothing, because it draws on ax.

    """
    setting = reference[(reference.k == k) & (reference.rule == rule)]
    bank_cells = setting[setting.population == "past_bank"]
    control_cells = setting[setting.population == "past_control"]
    ax.plot(bank_cells.tau_star, bank_cells.width, color=BLUE, lw=2, label="bank (Post)")
    ax.plot(control_cells.tau_star, control_cells.width, color=ORANGE, lw=2, ls="--", label="fixed-width control")
    if control_cells.cut.any():
        first_uncut = control_cells.tau_star[~control_cells.cut].min()
        ax.axvline(first_uncut, color="0.6", lw=1, ls=":")
    ax.set(xlabel="preferred lag τ* (steps)", ylabel="width, FWHM (steps)", title=f"k = {k}, σ rule {rule}")
    ax.grid(color="0.92")


# figure 1 shows the main setting, with the widths on the left and a few example cells on the right
main_k, main_rule = settings["main"]
fig, (width_ax, example_ax) = plt.subplots(1, 2, figsize=(11, 4.2))
width_panel(width_ax, main_k, main_rule)
width_ax.legend(frameon=False)
tau, responses = curves[main_k, main_rule]
lag = np.arange(60)

# these are spaced out so that the labels don't overlap
for wanted_tau in (2, 8, 15, 30):
    # the cell with the tau* closest to wanted_tau
    cell = np.argmin(np.abs(tau - wanted_tau))
    for population, color, linestyle in [("past_bank", BLUE, "-"), ("past_control", ORANGE, "--")]:
        response = responses[population][:60, cell]
        example_ax.plot(lag, response / response.max(), color=color, lw=2, ls=linestyle)
    example_ax.annotate(f"τ*={tau[cell]:.0f}", (tau[cell], 1.02), ha="center", fontsize=8)
example_ax.set(xlabel="lag (steps since / until reward)", ylabel="response / peak",
               title=f"example cells, k = {main_k}, σ rule {main_rule}", ylim=(0, 1.1))
example_ax.grid(color="0.92")
fig.suptitle("Isolated-reward ground truth (dotted line: control cells left of it are cut by lag 0)", fontsize=10)
fig.tight_layout()
fig.savefig(out / "fig_main.png", dpi=150)

# figure 2 shows every setting, with one panel each
fig, axes = plt.subplots(2, 4, figsize=(16, 7))
for row, rule in zip(axes, settings["rule"]):
    for ax, k in zip(row, settings["k"]):
        width_panel(ax, k, rule)
axes[0, 0].legend(frameon=False)
fig.tight_layout()
fig.savefig(out / "fig_sweep.png", dpi=150)
print(out)
