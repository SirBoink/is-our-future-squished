"""
feedback events from a hand-made run of winners, then two levels stacked on agent B's routes.

"""
import numpy as np

from iofs import agents, features, levels
from test_agents import first_dev_session


def test_feedback():
    unit_per_step = np.array([2, 2, 0, 0, 0, 1])
    events = levels.feedback(unit_per_step, 3)
    onset, offset = events[:, :3], events[:, 3:]
    assert [tuple(index) for index in np.argwhere(onset)] == [(0, 2), (2, 0), (5, 1)]
    assert [tuple(index) for index in np.argwhere(offset)] == [(1, 2), (4, 0), (5, 1)]

    sustained = levels.feedback(unit_per_step, 3, "sustained")
    assert list(sustained.argmax(axis=1)) == list(unit_per_step)
    assert sustained.sum() == 6


def test_two_levels_on_agent_b():
    maze, starts, goals = first_dev_session()
    rng = np.random.default_rng(0)
    library = agents.make_library(maze, starts, goals, 5, 3, 6, rng)
    routes = []
    for start, goal in zip(starts, goals):
        route, _ = agents.segment_route(maze, start, goal, library, 2, 1, rng)
        routes.append(route)

    grid = features.make_grid(4)
    K = 10
    stack, unit_per_trial = levels.fit_levels(routes, grid, "bank", K, 2, rng)

    assert len(stack) == 2
    assert stack[0]["weights"].shape == (K, 54 * (1 + 2 * 10))
    assert stack[1]["weights"].shape == (K, (54 + 2 * K) * (1 + 2 * 10))  # observations + level 1 feedback
    for level, units in zip(stack, unit_per_trial):
        assert level["changed"][-1] < 0.01  # it settled
        assert [len(u) for u in units] == [len(route) for route in routes]
