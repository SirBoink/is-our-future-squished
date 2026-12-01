"""
checks for the levels, which test the feedback events of a hand-made run of winners, two levels stacked on agent
B's routes, and the links and chunks on hand-made winners.

"""
import numpy as np

from iofs import agents, features, levels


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
    maze, real_routes, goals, habit, weights = agents.fit_session()
    starts = [route[0] for route in real_routes]
    rng = np.random.default_rng(0)
    plain, _ = agents.run_trials(maze, starts, goals, weights, habit, rng)
    library = agents.make_library(plain, 10, 2, 12, rng)
    routes, _ = agents.run_trials(maze, starts, goals, weights, habit, rng, [library] * len(starts), 0.5)

    grid = features.make_grid(4)
    K = 10
    stack, unit_per_trial = levels.fit_levels(routes, grid, "bank", K, 2, rng)

    assert len(stack) == 2
    assert stack[0]["weights"].shape == (K, 54 * (1 + 2 * 10))
    # level 2 sees the observations plus the feedback of level 1
    assert stack[1]["weights"].shape == (K, (54 + 2 * K) * (1 + 2 * 10))
    for level, units in zip(stack, unit_per_trial):
        # the level settled
        assert level["changed"][-1] < 0.01
        assert [len(u) for u in units] == [len(route) for route in routes]


def test_transition_links():
    units = [np.array([0, 1, 2]), np.array([0, 1, 3]), np.array([3, 1, 2])]
    forward, backward = levels.transition_links(units, 4)
    # 0 is always followed by 1
    assert np.isclose(forward[0, 1], 1)
    assert np.isclose(forward[1, 2], 2 / 3) and np.isclose(forward[1, 3], 1 / 3)
    # 1 comes after 0 or after 3
    assert np.isclose(backward[1, 0], 2 / 3) and np.isclose(backward[1, 3], 1 / 3)
    # 2 always comes after 1
    assert np.isclose(backward[2, 1], 1)
    # 2 is never followed by anything inside a trial
    assert np.allclose(forward[2], 0)

    # a unit that keeps winning is one event, so here 0 holds for 3 steps and always hands over to 1
    forward, backward = levels.transition_links([np.array([0, 0, 0, 1]), np.array([2, 0, 0, 1])], 3)
    assert np.isclose(forward[0, 1], 1) and np.isclose(backward[1, 0], 1)
    assert np.allclose(np.diag(forward), 0) and np.allclose(np.diag(backward), 0)


def test_chunks():
    # 0 -> 1 -> 2 always runs together, but many different units lead into 0 and many follow 2
    units = [np.array([5, 0, 1, 2, 6]), np.array([7, 0, 1, 2, 8]), np.array([6, 0, 1, 2, 5])]
    forward, backward = levels.transition_links(units, 9)
    assert levels.chunks(units[0], forward, backward) == [(0, 0), (1, 3), (4, 4)]

    # this is the same, but 1 sometimes wins for two steps in a row, and those steps stay in the chunk
    units = [np.array([5, 0, 1, 1, 2, 6]), np.array([7, 0, 1, 2, 8]), np.array([6, 0, 1, 1, 2, 5])]
    forward, backward = levels.transition_links(units, 9)
    assert levels.chunks(units[0], forward, backward) == [(0, 0), (1, 4), (5, 5)]
