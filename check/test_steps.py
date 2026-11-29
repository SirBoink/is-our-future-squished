"""
frames to steps: a hand-made path first, then things that must hold on every dev ephys session.

"""
import networkx as nx
import numpy as np

from iofs import data, steps


def test_tower_steps():
    pos = ["A-B", "A", "A-B", "A", "A-B", "B", "B-C", "C", "C", "B-C", "B"]
    step, towers = steps.tower_steps(pos)
    assert list(step) == [-1, 0, 0, 0, 0, 1, 1, 2, 2, 2, 3]
    assert list(towers) == ["A", "B", "C", "B"]


def test_dev_sessions():
    for folder in data.sessions("ephys"):
        info = data._load(folder / "session_info.json")
        if data.is_lockbox(info) or not (folder / "trials.htsv").exists():  # m3 maze_1 day 3 has no files
            continue
        session = data.session(folder, files=["trials.htsv", "frames.trajectories.htsv", "frames.trialInfo.htsv"])
        frames, trials, towers = steps.session_steps(session)
        maze = data.maze_graph(info)

        # every step is along a corridor, and each trial's reward step is at its goal
        for here, there in zip(towers[:-1], towers[1:]):
            assert maze.has_edge(here, there), folder
        assert (towers[trials.reward_step] == trials.goal).all(), folder
        assert (np.diff(trials.reward_time) > 0).all(), folder

        # extra moves beyond the shortest path
        moves = trials.reward_step - trials.cue_step
        shortest = []
        for cue_step, goal in zip(trials.cue_step, trials.goal):
            shortest.append(nx.shortest_path_length(maze, towers[cue_step], goal))
        excess = moves - shortest
        assert (excess >= 0).all() and (excess % 2 == 0).all(), folder  # the grid is bipartite

        nav = frames[frames.nav]
        assert (nav.future_lag >= 0).all() and (nav.past_lag.dropna() >= 0).all(), folder
        moves_of_trial = trials.set_index("trial").reward_step - trials.set_index("trial").cue_step
        assert (nav.future_lag <= nav.trial.map(moves_of_trial)).all(), folder