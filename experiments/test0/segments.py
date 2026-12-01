"""
script for test 0, checking whether the model finds the segments of agent B, by running agents A and B (see
Decision 14) at three strengths of segment:
    strong   5 segments of 4-8 steps, committed with p = 0.9
    middle   10 segments of 2-12 steps, committed with p = 0.5
    weak     20 segments of 2-12 steps, committed with p = 0.25
which go from segments that change the paths a lot to segments that barely change them at all.

It feeds every input to the hebbian learner, which are the present only, exact lags, fixed width and the
log-compressed bank (see Decision 11), and it stacks levels on top of each other (see Decision 13).

It scores every level with every metric we use (see Decisions 17, 19, 20), and it uses one maze_1 session, which
agents.fit_session() picks.

The learner is unsupervised and is scored on the same trials it was trained on, because test 0 asks whether the
model finds what's there, not whether it generalises.

It also runs level 1 with the old per-cell z-score in front of the unit length, which is the setting that Decision
12 dropped, so that the before and after in Decision 12 come from the same run as everything else.

It writes experiments/test0/runs/segments/ with
    agents.csv      how much A and B commit and wander at each strength, and how often they walk B's segments
    results.csv     every score, for each strength, input, seed and level
    fig_segments.png  how consistent the level-1 code is, and B minus A run consistency, for every input and strength

To run it from the repo root, commit first (see README) and then run
    pixi run python experiments/test0/segments.py
or, with other settings,
    pixi run python experiments/test0/segments.py seeds=10 K=50

"""
# %%
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from iofs import agents, features, learner, levels, recover, run, score

DEFAULTS = {
    # the bank's sharpness
    "k": 4,
    # the cells per feature, which is the same for the bank and both controls (see Decision 15)
    "n_cells": 10,
    # the units per level
    "K": 30,
    "n_levels": 3,
    # the learner seeds per setting
    "seeds": 2,
    # each agent replays the session's starts and goals this many times
    "repeats": 5,
    # the threshold of levels.chunks()
    "threshold": 0.5,
    "agent_seed": 0,
}
STRENGTHS = {
    "strong": {"n_segments": 5, "shortest": 4, "longest": 8, "commit": 0.9},
    "middle": {"n_segments": 10, "shortest": 2, "longest": 12, "commit": 0.5},
    "weak": {"n_segments": 20, "shortest": 2, "longest": 12, "commit": 0.25},
}
INPUTS = ["present", "exact", "fixed", "bank"]
ZSCORED_INPUTS = ["fixed", "bank"]
# the segment lengths in steps, used to break recovery down by length
LENGTH_BANDS = {"2-4": (2, 4), "5-8": (5, 8), "9-12": (9, 12)}

settings, _ = recover.overrides(sys.argv[1:], DEFAULTS)
tag = recover.label(settings, DEFAULTS, precision=())
if tag == "main":
    tag = "segments"
else:
    tag = "segments_" + tag
out = run.start("test0", tag, settings)


# %% [markdown]
# ## the agents
# The plain model is fitted to one real session, and each strength gets one library for B and a new library per
# trial for A, all cut from the plain model's routes.

# %%
def make_agents(strength, plain, starts, goals, rng):
    """
    strength = one entry of STRENGTHS
    plain = the routes of the plain model, to cut segments from
    starts, goals = one start tower and one goal tower per trial
    rng = a numpy random generator

    returns a dict with library (B's library), routes_a, routes_b, labels_a and labels_b (segment_of_step per
    trial).

    """
    n_segments, shortest, longest = strength["n_segments"], strength["shortest"], strength["longest"]
    b_library = agents.make_library(plain, n_segments, shortest, longest, rng)
    a_libraries = []
    for _ in starts:
        a_libraries.append(agents.make_library(plain, n_segments, shortest, longest, rng))
    routes_b, labels_b = agents.run_trials(maze, starts, goals, weights, habit, rng,
                                           [b_library] * len(starts), strength["commit"])
    routes_a, labels_a = agents.run_trials(maze, starts, goals, weights, habit, rng, a_libraries, strength["commit"])
    return {"library": b_library, "routes_a": routes_a, "routes_b": routes_b,
            "labels_a": labels_a, "labels_b": labels_b}


def times_walked(routes, library):
    """
    routes = one agent's trials
    library = agent B's library

    returns how many times the towers of any library segment show up in a row in the routes, whether the agent
    committed to the segment or not.

    """
    count = 0
    for segment in library:
        n_steps = len(segment) - 1
        for route in routes:
            count += agents.pieces(route, n_steps).count(tuple(segment))
    return count


def describe_agents(name, agent):
    """
    name = the strength's name
    agent = from make_agents()

    returns one row with how much A and B commit and wander, and how often they walk B's segments.

    """
    inside_a = np.concatenate(agent["labels_a"]) != -1
    inside_b = np.concatenate(agent["labels_b"]) != -1
    lengths = sorted(len(segment) - 1 for segment in agent["library"])
    return {
        "strength": name,
        "segment_lengths": " ".join(str(length) for length in lengths),
        "inside_a": inside_a.mean(),
        "inside_b": inside_b.mean(),
        "extra_steps_a": agents.extra_steps(maze, agent["routes_a"]).mean(),
        "extra_steps_b": agents.extra_steps(maze, agent["routes_b"]).mean(),
        "b_segments_committed": len(score.segment_runs(agent["labels_b"], agent["library"])),
        "b_segments_walked_by_b": times_walked(agent["routes_b"], agent["library"]),
        "b_segments_walked_by_a": times_walked(agent["routes_a"], agent["library"]),
    }


# %%
maze, real_routes, real_goals, habit, weights = agents.fit_session()
starts = [route[0] for route in real_routes] * settings["repeats"]
goals = real_goals * settings["repeats"]
rng = np.random.default_rng(settings["agent_seed"])
plain, _ = agents.run_trials(maze, starts, goals, weights, habit, rng)

print("weights", dict(zip(agents.STRATEGIES, np.round(weights, 2))), f"{len(starts)} trials per agent")
print(f"extra steps: mouse {agents.extra_steps(maze, real_routes).mean():.1f}, "
      f"plain model {agents.extra_steps(maze, plain).mean():.1f}")

# %%
# strength name -> from make_agents()
agent_of = {}
for name, strength in STRENGTHS.items():
    agent_of[name] = make_agents(strength, plain, starts, goals, rng)

agent_table = pd.DataFrame([describe_agents(name, agent) for name, agent in agent_of.items()])
agent_table.to_csv(out / "agents.csv", index=False)
print(agent_table.round(2).to_string(index=False))


# %% [markdown]
# ## the scores of one level
# Each function takes one level's winners and gives back a few named numbers.

# %%
def code_scores(units_b, runs):
    """
    units_b = agent B's winners at this level, one array per trial
    runs = B's segment runs (score.segment_runs)

    returns units_per_segment and modal_share (score.segment_codes), averaged over segments, where the modal share
    only counts segments that were run at least twice.

    """
    codes = score.segment_codes(units_b, runs).values()
    units = [code["units"] for code in codes]
    modal_shares = [code["modal_share"] for code in codes if code["runs"] >= 2]
    return {"units_per_segment": np.mean(units), "modal_share": np.mean(modal_shares)}


def chunk_scores(level_a, level_b, units_a, units_b, agent, runs):
    """
    level_a, level_b = the frozen levels with their links (levels.fit_levels)
    units_a, units_b = their winners, one array per trial
    agent = from make_agents()
    runs = B's segment runs

    returns the share of B's segment runs that were found as a chunk, overall and by length band, and the false
    finds per 100 steps for A and for B (see Decision 20).

    """
    chunks_a = [levels.chunks(units, level_a["forward"], level_a["backward"], settings["threshold"])
                for units in units_a]
    chunks_b = [levels.chunks(units, level_b["forward"], level_b["backward"], settings["threshold"])
                for units in units_b]
    found = score.runs_found(chunks_b, runs, agent["library"])

    row = {
        "runs_found": share_found(found.values()),
        "false_per_100_steps_a": score.false_finds_per_100_steps(agent["routes_a"], chunks_a, []),
        "false_per_100_steps_b": score.false_finds_per_100_steps(agent["routes_b"], chunks_b, runs),
    }
    for band, (shortest, longest) in LENGTH_BANDS.items():
        in_band = [segment for segment in found.values() if shortest <= segment["length"] <= longest]
        row[f"runs_found_{band}"] = share_found(in_band)
    return row


def share_found(segments):
    """
    segments = entries of score.runs_found()

    returns the share of their runs that were found, or NaN if they have no runs.

    """
    n_runs = sum(segment["runs"] for segment in segments)
    n_found = sum(segment["found"] for segment in segments)
    if n_runs == 0:
        return np.nan
    return n_found / n_runs


def link_strengths(units_b, runs, forward):
    """
    units_b = agent B's winners at this level, one array per trial
    runs = B's segment runs
    forward = the level's forward links (levels.transition_links)

    A handover between towers t and t + 1 is inside a segment if both towers sit in the same run, at its edge if
    only one of them does, and outside if neither of them does.

    returns link_inside, link_edge and link_outside, which are the median forward links of those handovers.

    """
    # trial -> list of its runs
    runs_of_trial = {}
    for one_run in runs:
        runs_of_trial.setdefault(one_run["trial"], []).append(one_run)

    links = {"inside": [], "edge": [], "outside": []}
    for trial, units in enumerate(units_b):
        for t in range(len(units) - 1):
            if units[t] == units[t + 1]:
                continue
            where = handover_place(t, runs_of_trial.get(trial, []))
            links[where].append(forward[units[t], units[t + 1]])

    medians = {}
    for where, values in links.items():
        medians[f"link_{where}"] = np.median(values) if values else np.nan
    return medians


def handover_place(t, trial_runs):
    """
    t = the handover is between towers t and t + 1
    trial_runs = the runs of this trial

    returns "inside", "edge" or "outside" (see link_strengths()).

    """
    place = "outside"
    for one_run in trial_runs:
        t_in = one_run["first"] <= t <= one_run["last"]
        next_in = one_run["first"] <= t + 1 <= one_run["last"]
        if t_in and next_in:
            return "inside"
        if t_in or next_in:
            place = "edge"
    return place


# %% [markdown]
# ## every input, every seed and every level

# %%
def score_one_fit(name, agent, kind, seed):
    """
    name = the strength's name
    agent = from make_agents()
    kind = the learner's input, one of INPUTS
    seed = the learner's seed

    It fits n_levels levels on A and on B with the same seed, and scores every level.

    returns one row per level.

    """
    stack_a, units_a = levels.fit_levels(agent["routes_a"], grid, kind, settings["K"], settings["n_levels"],
                                         np.random.default_rng(seed))
    stack_b, units_b = levels.fit_levels(agent["routes_b"], grid, kind, settings["K"], settings["n_levels"],
                                         np.random.default_rng(seed))
    runs = score.segment_runs(agent["labels_b"], agent["library"])
    labels = np.concatenate([score.step_labels(segment_of_step) for segment_of_step in agent["labels_b"]])

    rows = []
    for level in range(settings["n_levels"]):
        row = {"strength": name, "input": kind, "seed": seed, "level": level + 1}
        row.update(code_scores(units_b[level], runs))
        row["consistency_a"] = score.consistency(agent["routes_a"], units_a[level])
        row["consistency_b"] = score.consistency(agent["routes_b"], units_b[level])
        row.update(score.score(labels, np.concatenate(units_b[level])))
        row.update(chunk_scores(stack_a[level], stack_b[level], units_a[level], units_b[level], agent, runs))
        row.update(link_strengths(units_b[level], runs, stack_b[level]["forward"]))
        rows.append(row)
    return rows


# %%
grid = features.make_grid(settings["k"], settings["n_cells"])
rows = []
for name, agent in agent_of.items():
    for kind in INPUTS:
        for seed in range(settings["seeds"]):
            rows.extend(score_one_fit(name, agent, kind, seed))
        print(f"{name:6s} {kind} done", flush=True)


# %% [markdown]
# ## the z-scored control (see Decision 12), on level 1 only

# %%
def zscored_level_one(routes, kind, seed):
    """
    routes = one agent's trials
    kind = one of ZSCORED_INPUTS
    seed = the learner's seed

    It is the same as level 1 of levels.fit_levels(), but with the per-cell z-score of Decision 12's old rule in
    front of the unit length, where cells that never change get an sd of 1.

    returns one array of winning units per trial.

    """
    inputs = [features.trial_input(features.observation(route), grid, kind) for route in routes]
    X = np.concatenate(inputs)  # shape (moments, dims)
    sd = X.std(axis=0)
    sd[sd == 0] = 1
    Z = learner.normalise((X - X.mean(axis=0)) / sd)
    weights, _ = learner.train(Z, settings["K"], np.random.default_rng(seed))
    trial_ends = np.cumsum([len(route) for route in routes])[:-1]
    return np.split(learner.winners(Z, weights), trial_ends)


def score_zscored(name, agent, kind, seed):
    """
    name, agent, kind and seed are the same as in score_one_fit().

    returns one row with the level-1 scores that don't need links.

    """
    units_a = zscored_level_one(agent["routes_a"], kind, seed)
    units_b = zscored_level_one(agent["routes_b"], kind, seed)
    runs = score.segment_runs(agent["labels_b"], agent["library"])
    labels = np.concatenate([score.step_labels(segment_of_step) for segment_of_step in agent["labels_b"]])

    row = {"strength": name, "input": f"{kind}_zscored", "seed": seed, "level": 1}
    row.update(code_scores(units_b, runs))
    row["consistency_a"] = score.consistency(agent["routes_a"], units_a)
    row["consistency_b"] = score.consistency(agent["routes_b"], units_b)
    row.update(score.score(labels, np.concatenate(units_b)))
    return row


# %%
for name, agent in agent_of.items():
    for kind in ZSCORED_INPUTS:
        for seed in range(settings["seeds"]):
            rows.append(score_zscored(name, agent, kind, seed))
        print(f"{name:6s} {kind}_zscored done", flush=True)

# %% [markdown]
# ## summary, which is the mean over seeds

# %%
results = pd.DataFrame(rows)
results.to_csv(out / "results.csv", index=False)

summary = results.groupby(["strength", "input", "level"], sort=False).mean(numeric_only=True)
summary = summary.drop(columns="seed")
summary["consistency_b_minus_a"] = summary.consistency_b - summary.consistency_a
with pd.option_context("display.width", 250, "display.max_columns", 40):
    print(summary.round(2))

# %% [markdown]
# ## the figure, for level 1 and every input and strength

# %%
NAMES = {"present": "current tower\nonly", "exact": "exact lags", "fixed": "fixed width", "bank": "log-\ncompressed"}
# one hue, where the darkest shade is the strongest segments
SHADES = {"strong": "#1c5cab", "middle": "#3987e5", "weak": "#9ec5f4"}
level_one = summary.xs(1, level="level")

fig, (consistency_ax, detection_ax) = plt.subplots(1, 2, figsize=(12, 4.4))
x = np.arange(len(INPUTS))
bar_width = 0.26
for offset, (name, strength) in zip([-1, 0, 1], STRENGTHS.items()):
    values = level_one.loc[name].loc[INPUTS]
    label = (f"{strength['n_segments']} segments, {strength['shortest']}-{strength['longest']} steps, "
             f"p = {strength['commit']}")
    bar_x = x + offset * (bar_width + 0.01)
    consistency_ax.bar(bar_x, values.modal_share, bar_width, color=SHADES[name], label=label)
    detection_ax.bar(bar_x, values.consistency_b_minus_a, bar_width, color=SHADES[name], label=label)

consistency_ax.set_title("A. consistency of the level-1 code", loc="left")
consistency_ax.set_ylabel("runs with the modal unit sequence (fraction)")
consistency_ax.set_ylim(0, 1)
detection_ax.set_title("B. segment detection (agent B − agent A)", loc="left")
detection_ax.set_ylabel("Δ run consistency")
detection_ax.axhline(0, color="#52514e", lw=0.8)
for ax in (consistency_ax, detection_ax):
    ax.set_xticks(x, [NAMES[kind] for kind in INPUTS])
    ax.set_xlabel("input to the learner")
    ax.spines[["top", "right"]].set_visible(False)
detection_ax.legend(loc="upper left", fontsize=9.5, frameon=False, title="agent B library, commit probability p",
                    title_fontsize=9.5)
fig.tight_layout()
fig.savefig(out / "fig_segments.png", dpi=200)
print(f"wrote {out}")
