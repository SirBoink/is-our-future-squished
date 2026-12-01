"""
script for test 0, comparing the real mice with doohan et al.'s mixture-of-strategies model.

It checks how closely the simulated agents walk like the mice, where the simulated agents wander more than the
mice do, which is a known limit (see Decision 14).

It checks whether the mice repeat pieces of route more often than their one-step habits alone would predict.

It uses every dev ephys session on maze_1 and maze_2 that has at least min_trials trials, and for each one the
habit table comes from the same mouse's other dev sessions on that maze, the four weights are fitted to the
session, and the plain model (with no segments) replays the session's starts and goals `repeats` times.

It writes experiments/test0/runs/mice/ with
    sessions.csv   one row per session, with the weights, extra steps, share of shortest routes and share of
                   recurring pieces, for the mouse and for the model
    fig_mice.png   the share of recurring pieces by piece length, for the mice and for the model

To run it from the repo root, commit first (see README) and then run
    pixi run python experiments/test0/mice.py

"""
# %%
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from iofs import agents, data, recover, run, steps

DEFAULTS = {
    "min_trials": 40,
    # the number of simulations per session
    "repeats": 5,
    "seed": 0,
}
# the piece lengths in steps
PIECE_LENGTHS = [3, 5, 8]

settings, _ = recover.overrides(sys.argv[1:], DEFAULTS)
tag = recover.label(settings, DEFAULTS, precision=())
if tag == "main":
    tag = "mice"
else:
    tag = "mice_" + tag
out = run.start("test0", tag, settings)

# %% [markdown]
# ## every dev session, grouped by mouse and by maze

# %%
# (mouse, maze) -> list of (folder, info, routes, goals)
sessions_of = {}
for folder, info in data.dev_sessions("ephys"):
    routes, goals = steps.session_routes(data.session(folder, files=data.PATH_FILES))
    key = (info["subject_ID"], info["maze_name"])
    sessions_of.setdefault(key, []).append((folder, info, routes, goals))
print(sum(len(sessions) for sessions in sessions_of.values()), "sessions loaded")


# %% [markdown]
# ## fitting doohan et al.'s model to one session and simulating it

# %%
def describe_session(info, routes, goals, maze, habit, rng):
    """
    info = the session's session_info
    routes, goals = the mouse's trials in this session
    maze = the maze graph
    habit = the habits from the mouse's other sessions on this maze (agents.habit_table)
    rng = a numpy random generator

    It fits the weights, runs the plain model `repeats` times on the same starts and goals, and compares the model
    with the mouse.

    returns one row with the weights, extra steps, share of shortest routes and share of recurring pieces, for the
    mouse and for the model.

    """
    weights = agents.fit_weights(maze, routes, goals, habit)
    starts = [route[0] for route in routes]
    simulations = []
    for _ in range(settings["repeats"]):
        simulated, _ = agents.run_trials(maze, starts, goals, weights, habit, rng)
        simulations.append(simulated)

    row = {"mouse": info["subject_ID"], "maze": info["maze_name"], "day": info["day_on_maze"], "trials": len(routes)}
    for strategy, weight in zip(agents.STRATEGIES, weights):
        row[f"w_{strategy}"] = weight

    mouse_extra = agents.extra_steps(maze, routes)
    model_extra = [agents.extra_steps(maze, simulated) for simulated in simulations]
    row["extra_steps_mouse"] = mouse_extra.mean()
    row["extra_steps_model"] = np.mean([extra.mean() for extra in model_extra])
    row["shortest_share_mouse"] = np.mean(mouse_extra == 0)
    row["shortest_share_model"] = np.mean([np.mean(extra == 0) for extra in model_extra])

    for n_steps in PIECE_LENGTHS:
        row[f"recurring_{n_steps}_mouse"] = agents.recurring_share(routes, n_steps)
        model_shares = [agents.recurring_share(simulated, n_steps) for simulated in simulations]
        row[f"recurring_{n_steps}_model"] = np.mean(model_shares)
    return row


# %%
rows = []
rng = np.random.default_rng(settings["seed"])
for (mouse, maze_name), sessions in sorted(sessions_of.items()):
    _, first_info, _, _ = sessions[0]
    maze = data.maze_graph(first_info)
    routes_by_folder = [(folder, routes) for folder, _, routes, _ in sessions]
    for folder, info, routes, goals in sessions:
        if len(routes) < settings["min_trials"]:
            continue
        habit = agents.habit_table(agents.other_routes(routes_by_folder, folder))
        row = describe_session(info, routes, goals, maze, habit, rng)
        rows.append(row)
        print(f"{mouse} {maze_name} day {row['day']:2d}: extra steps mouse {row['extra_steps_mouse']:4.1f} "
              f"model {row['extra_steps_model']:4.1f}", flush=True)

table = pd.DataFrame(rows)
table.to_csv(out / "sessions.csv", index=False)

# %% [markdown]
# ## summary over all sessions

# %%
print(f"\n{len(table)} sessions, {table.mouse.nunique()} mice")
print(f"extra steps: mice {table.extra_steps_mouse.mean():.1f}, model {table.extra_steps_model.mean():.1f}")
print(f"shortest routes: mice {table.shortest_share_mouse.mean():.2f}, "
      f"model {table.shortest_share_model.mean():.2f}")
for n_steps in PIECE_LENGTHS:
    mice = table[f"recurring_{n_steps}_mouse"]
    model = table[f"recurring_{n_steps}_model"]
    print(f"recurring {n_steps}-step pieces: mice {mice.mean():.3f}, model {model.mean():.3f}, "
          f"mice above model in {np.mean(mice > model):.0%} of sessions")

# %% [markdown]
# ## the figure

# %%
fig, ax = plt.subplots(figsize=(5, 4))
mice_means = [table[f"recurring_{n_steps}_mouse"].mean() for n_steps in PIECE_LENGTHS]
model_means = [table[f"recurring_{n_steps}_model"].mean() for n_steps in PIECE_LENGTHS]
ax.plot(PIECE_LENGTHS, mice_means, "o-", color="#1c5cab", lw=2, label="mice")
ax.plot(PIECE_LENGTHS, model_means, "o-", color="#9ec5f4", lw=2, label="one-step habit model")
ax.set_xticks(PIECE_LENGTHS)
ax.set_xlabel("piece length (steps)")
ax.set_ylabel("share of pieces seen in another trial")
ax.set_ylim(0, 1)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False)
ax.set_title(f"{len(table)} dev sessions, mazes 1 and 2", loc="left", fontsize=10)
fig.tight_layout()
fig.savefig(out / "fig_mice.png", dpi=200)
print(f"wrote {out}")
