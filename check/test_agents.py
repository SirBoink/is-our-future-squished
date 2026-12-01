"""
checks for the test 0 agents, which test the strategy values on a small hand-made maze, check that known weights
are recovered, and run both agents on a real maze_1 session.

"""
import networkx as nx
import numpy as np

from iofs import agents

# A2 - B2 - C2
# |    |
# A1 - B1
SMALL = nx.Graph([("A1", "A2"), ("A1", "B1"), ("A2", "B2"), ("B1", "B2"), ("B2", "C2")])


def is_walk(maze, route):
    """
    maze = the maze graph
    route = a list of towers

    returns True if every step in the route goes along a corridor.

    """
    for here, there in zip(route[:-1], route[1:]):
        if not maze.has_edge(here, there):
            return False
    return True


def test_habit_table():
    table = agents.habit_table([["A1", "B1", "B2"], ["A1", "B1", "B2"], ["A1", "B1", "A1"], ["A2"]])
    assert table == {("A1", "B1"): {"B2": 2 / 3, "A1": 1 / 3}}


def test_recurring_share():
    # of the 2-step pieces, A B C and B C D recur, while X Y Z doesn't
    routes = [["A", "B", "C", "D"], ["A", "B", "C", "D"], ["X", "Y", "Z"]]
    assert agents.recurring_share(routes, 2) == 4 / 5
    assert agents.recurring_share(routes, 9) == 0


def test_strategy_values():
    steps_to_goal = nx.shortest_path_length(SMALL, target="C2")
    habit = {("A1", "B1"): {"B2": 0.75, "A1": 0.25}}
    neighbours, values = agents.strategy_values(SMALL, "A1", "B1", "C2", habit, steps_to_goal)
    assert neighbours == ["A1", "B2"]
    # the columns are vector, structure, habit and backtrack, and C2 is 1 to the right of B1 and 1 up from it
    assert np.allclose(values[0], [-1 / np.sqrt(2), -1, 0.25, -1])
    assert np.allclose(values[1], [1 / np.sqrt(2), 1, 0.75, 0])


def test_weights_are_recovered():
    # this simulates the plain model with known weights on a real maze with its real habits, and then fits the
    # weights back
    maze, routes, goals, habit, _ = agents.fit_session()
    known = np.array([0.5, 0.5, 2.0, 2.5])
    starts = [route[0] for route in routes] * 5
    rng = np.random.default_rng(0)
    simulated, _ = agents.run_trials(maze, starts, goals * 5, known, habit, rng)
    fitted = agents.fit_weights(maze, simulated, goals * 5, habit)
    assert np.abs(fitted - known).max() < 0.3, fitted


def check_labels(route, segment_of_step, library):
    """
    route, segment_of_step = from agents.walk()
    library = the library that walk used

    returns True if every labelled run of the route is exactly one whole segment of the library.

    """
    step = 0
    while step < len(segment_of_step):
        index = segment_of_step[step]
        if index == -1:
            step += 1
            continue
        segment = library[index]
        if route[step:step + len(segment)] != segment:
            return False
        step += len(segment) - 1
    return True


def test_agents_on_real_trials():
    maze, routes, goals, habit, weights = agents.fit_session()
    starts = [route[0] for route in routes] * 5
    goals = goals * 5
    rng = np.random.default_rng(0)

    # the plain model walks the real maze, from each real start to each real goal
    plain, segment_of_step_per_trial = agents.run_trials(maze, starts, goals, weights, habit, rng)
    for route, start, goal, segment_of_step in zip(plain, starts, goals, segment_of_step_per_trial):
        assert is_walk(maze, route) and route[0] == start and route[-1] == goal and goal not in route[:-1]
        assert segment_of_step == [-1] * (len(route) - 1)

    # every segment is a piece of a plain route, has the right length, and appears only once in the library
    library = agents.make_library(plain, 20, 2, 12, rng)
    assert len({tuple(segment) for segment in library}) == 20
    for segment in library:
        assert 2 <= len(segment) - 1 <= 12
        found = False
        for route in plain:
            for first in range(len(route) - len(segment) + 1):
                if route[first:first + len(segment)] == segment:
                    found = True
        assert found

    # B keeps one library while A gets a new one every trial, and both run every segment they commit to in full
    libraries_b = [library] * len(starts)
    libraries_a = [agents.make_library(plain, 20, 2, 12, rng) for _ in starts]
    routes_b, labels_b = agents.run_trials(maze, starts, goals, weights, habit, rng, libraries_b, 0.5)
    routes_a, labels_a = agents.run_trials(maze, starts, goals, weights, habit, rng, libraries_a, 0.5)
    for routes_x, labels_x, libraries_x in ((routes_a, labels_a, libraries_a), (routes_b, labels_b, libraries_b)):
        for route, segment_of_step, goal, trial_library in zip(routes_x, labels_x, goals, libraries_x):
            assert is_walk(maze, route) and route[-1] == goal and goal not in route[:-1]
            assert len(segment_of_step) == len(route) - 1
            assert check_labels(route, segment_of_step, trial_library)

    # A and B commit about as often as each other and wander about as much, so they only differ in reuse
    inside_a = np.mean(np.concatenate(labels_a) != -1)
    inside_b = np.mean(np.concatenate(labels_b) != -1)
    extra_a = agents.extra_steps(maze, routes_a).mean()
    extra_b = agents.extra_steps(maze, routes_b).mean()
    print(f"inside segments A {inside_a:.2f} B {inside_b:.2f}, extra steps A {extra_a:.1f} B {extra_b:.1f}")
    assert abs(inside_a - inside_b) < 0.1 and abs(extra_a - extra_b) < 0.3 * max(extra_a, extra_b)

    # with commit 0, nothing is ever run as a segment
    _, labels = agents.run_trials(maze, starts[:50], goals[:50], weights, habit, rng, libraries_b[:50], 0)
    assert all(index == -1 for segment_of_step in labels for index in segment_of_step)
