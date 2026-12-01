"""
checks for turning frames into steps, first on a hand-made path and then on things that must hold in every dev
ephys session.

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
    for folder, info in data.dev_sessions("ephys"):
        session = data.session(folder, files=data.PATH_FILES)
        frames, trials, towers = steps.session_steps(session)
        maze = data.maze_graph(info)

        # every step is along a corridor, and each trial's reward step is at its goal
        for here, there in zip(towers[:-1], towers[1:]):
            assert maze.has_edge(here, there), folder
        assert (towers[trials.reward_step] == trials.goal).all(), folder
        assert (np.diff(trials.reward_time) > 0).all(), folder

        # the extra steps beyond the shortest path
        steps_taken = trials.reward_step - trials.cue_step
        shortest = []
        for cue_step, goal in zip(trials.cue_step, trials.goal):
            shortest.append(nx.shortest_path_length(maze, towers[cue_step], goal))
        excess = steps_taken - shortest
        # the grid is bipartite, so detours always add an even number of steps
        assert (excess >= 0).all() and (excess % 2 == 0).all(), folder

        nav = frames[frames.nav]
        assert (nav.future_lag >= 0).all() and (nav.past_lag.dropna() >= 0).all(), folder
        by_trial = trials.set_index("trial")
        steps_of_trial = by_trial.reward_step - by_trial.cue_step
        assert (nav.future_lag <= nav.trial.map(steps_of_trial)).all(), folder