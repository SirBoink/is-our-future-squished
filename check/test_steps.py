"""
Frames-to-steps reconstruction: a hand-made path, then invariants on every dev ephys session.

"""
import networkx as nx
import numpy as np

from squish import data, steps


def test_tower_steps():
    pos = ["A-B", "A", "A-B", "A", "A-B", "B", "B-C", "C", "C", "B-C", "B"]
    step, towers = steps.tower_steps(pos)
    assert list(step) == [-1, 0, 0, 0, 0, 1, 1, 2, 2, 2, 3]
    assert list(towers) == ["A", "B", "C", "B"]


def test_dev_sessions():
    for p in data.sessions("ephys"):
        info = data._load(p / "session_info.json")
        info = data._load(p / "session_info.json")
        if data.is_lockbox(info) or not (p / "trials.htsv").exists():  # m3 maze_1 day 3 has no files
            continue
        d = data.session(p, files=["trials.htsv", "frames.trajectories.htsv", "frames.trialInfo.htsv"])
        frames, trials, towers = steps.session_steps(d)
        G = data.maze_graph(info)
        assert all(G.has_edge(a, b) for a, b in zip(towers[:-1], towers[1:])), p
        assert (towers[trials.reward_step] == trials.goal).all(), p
        assert (np.diff(trials.reward_time) > 0).all(), p
        moves = trials.reward_step - trials.cue_step
        excess = moves - [nx.shortest_path_length(G, towers[c], g) for c, g in zip(trials.cue_step, trials.goal)]
        assert (excess >= 0).all() and (excess % 2 == 0).all(), p  # grid is bipartite
        nav = frames[frames.nav]
        assert (nav.future_lag >= 0).all() and (nav.past_lag.dropna() >= 0).all(), p
        assert (nav.future_lag <= nav.trial.map(trials.set_index("trial").reward_step - trials.set_index("trial").cue_step)).all(), p