"""
the test 0 agents: a hand-made square maze first, then both agents on a real maze_1 session's trials.

"""
import networkx as nx
import numpy as np

from iofs import agents, data, steps

# A - B
# |   |
# C - D     two equally short routes from A to D
SQUARE = nx.Graph([("A", "B"), ("A", "C"), ("B", "D"), ("C", "D")])


def is_walk(maze, route):
    """
    maze = the maze graph
    route = a list of towers

    returns True if every move in the route is along a corridor.

    """
    for here, there in zip(route[:-1], route[1:]):
        if not maze.has_edge(here, there):
            return False
    return True


def test_shortest_route_uses_both_ties():
    routes_seen = set()
    for seed in range(20):
        route = agents.shortest_route(SQUARE, "A", "D", np.random.default_rng(seed))
        assert len(route) == 3 and is_walk(SQUARE, route)
        routes_seen.add(tuple(route))
    assert routes_seen == {("A", "B", "D"), ("A", "C", "D")}


def test_segment_route_on_square():
    rng = np.random.default_rng(0)
    library = [["A", "B", "D"]]

    # the segment lies on a shortest route, so with use_probability 1 it's always run
    route, segment_of_move = agents.segment_route(SQUARE, "A", "D", library, 0, 1, rng)
    assert route == ["A", "B", "D"] and segment_of_move == [0, 0]

    # with use_probability 0 it's agent A, all glue
    route, segment_of_move = agents.segment_route(SQUARE, "A", "D", library, 0, 0, rng)
    assert len(route) == 3 and segment_of_move == [-1, -1]

    # going to B the segment would walk past the goal, so it's never used
    route, segment_of_move = agents.segment_route(SQUARE, "A", "B", library, 2, 1, rng)
    assert route == ["A", "B"] and segment_of_move == [-1]

    # going to C, A->B->D costs a 2-move detour. allowed with slack 2, not with slack 0
    route, segment_of_move = agents.segment_route(SQUARE, "A", "C", library, 2, 1, rng)
    assert route == ["A", "B", "D", "C"] and segment_of_move == [0, 0, -1]
    route, segment_of_move = agents.segment_route(SQUARE, "A", "C", library, 0, 1, rng)
    assert route == ["A", "C"]


def first_dev_session(min_trials=50):
    """
    min_trials = skip sessions with fewer trials than this (the first days have under 15)

    finds the first maze_1 ephys session outside the lockbox with at least min_trials trials.

    returns (maze graph, start towers, goal towers), one start and goal per trial.

    """
    for folder in data.sessions("ephys"):
        info = data._load(folder / "session_info.json")
        if info["maze_name"] != "maze_1" or data.is_lockbox(info) or not (folder / "trials.htsv").exists():
            continue
        session = data.session(folder, files=["trials.htsv", "frames.trajectories.htsv", "frames.trialInfo.htsv"])
        frames, trials, towers = steps.session_steps(session)
        if len(trials) < min_trials:
            continue
        starts = towers[trials.cue_step]  # the tower the mouse was on at cue
        return data.maze_graph(info), list(starts), list(trials.goal)


def test_agents_on_real_trials():
    maze, starts, goals = first_dev_session()
    rng = np.random.default_rng(0)
    library = agents.make_library(maze, starts, goals, n_segments=5, shortest=3, longest=6, rng=rng)

    # every segment is a real walk, a shortest route, the right length, and there are no repeats
    assert len({tuple(segment) for segment in library}) == 5
    for segment in library:
        assert is_walk(maze, segment)
        assert 3 <= len(segment) - 1 <= 6
        assert len(segment) - 1 == nx.shortest_path_length(maze, segment[0], segment[-1])

    moves_in_segments = 0
    total_moves = 0
    for start, goal in zip(starts, goals):
        shortest = nx.shortest_path_length(maze, start, goal)

        route_a = agents.shortest_route(maze, start, goal, rng)
        assert is_walk(maze, route_a) and route_a[-1] == goal
        assert len(route_a) - 1 == shortest

        route_b, segment_of_move = agents.segment_route(maze, start, goal, library, 2, 1, rng)
        assert is_walk(maze, route_b) and route_b[0] == start and route_b[-1] == goal
        assert len(segment_of_move) == len(route_b) - 1
        assert shortest <= len(route_b) - 1 <= shortest + 2
        assert goal not in route_b[:-1]

        # every labelled stretch is exactly one whole library segment
        move = 0
        while move < len(segment_of_move):
            index = segment_of_move[move]
            if index == -1:
                move += 1
                continue
            segment = library[index]
            assert route_b[move:move + len(segment)] == segment
            move += len(segment) - 1
        moves_in_segments += sum(1 for index in segment_of_move if index != -1)
        total_moves += len(segment_of_move)

    assert moves_in_segments > 0  # B actually uses its library on real trials
    print(f"{len(starts)} trials, {moves_in_segments / total_moves:.0%} of B's moves are inside segments")
