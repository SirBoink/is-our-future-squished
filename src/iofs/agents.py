"""
simulated mice for test 0 (see Decision 14).

Both agents walk on a real maze graph (data.maze_graph), from a start tower to a goal tower, and the trial ends
the first time the agent reaches the goal.

They choose where to go with doohan et al.'s mixture-of-strategies model run forward (their methods section
"mixture-of-strategies modelling", and GridMaze/analysis/navigation_strategies in their code), where at every
tower each neighbouring tower gets four values:
    vector      how well the step points towards the goal (the cosine of the angle between them)
    structure   +1 if the step brings the agent closer to the goal along the maze, and -1 if it takes it further away
    habit       how often the real mouse took this step from here, given the tower it came from, in its other
                sessions on the same maze (this one ignores the goal)
    backtrack   -1 if the step goes straight back to the tower it just left
and the next tower is drawn from a softmax of the weighted sum of these four values, with the four weights fitted
to one real session by maximum likelihood, so that the agents can replay that session's starts and goals.

Both agents also carry a library of segments, which are short routes cut from routes of the plain model, and when
an agent happens to take the first step of a segment, it runs the rest of that segment with probability commit,
without deciding again.

Agent B keeps the same library for the whole session, so its segments come back across trials, while agent A gets
a new library on every trial, so it commits just as often to segments that are just as long and just as blind to
the goal, but nothing comes back, which makes reuse the only difference between the two agents. Every step that
isn't inside a segment is called a primitive.

A route is the list of towers visited, with the start first and the goal last, and steps are counted between
towers, so a route of n + 1 towers is n steps long. Towers can repeat because a mouse can turn back, but the goal
only ever comes at the end.

"""
from collections import Counter

import networkx as nx
import numpy as np
from scipy.optimize import minimize

from iofs import data, steps

# the column order of strategy_values()
STRATEGIES = ["vector", "structure", "habit", "backtrack"]


def position(tower):
    """
    tower = a tower name like "C2"

    returns (x, y), where the letter gives x and the number gives y.

    """
    return np.array([ord(tower[0]) - ord("A"), int(tower[1:])])


def habit_table(routes):
    """
    routes = a mouse's routes from its other sessions on the same maze (steps.session_routes)

    The first step of a trial has no tower it came from, so it isn't counted, which is the same as in doohan's code.

    It counts every step by the tower the mouse came from and the tower it is at.

    returns a dict, (previous tower, tower) -> {next tower -> share of the steps taken from there}.

    """
    # (previous tower, tower) -> Counter of next towers
    counts = {}
    for route in routes:
        for previous, here, after in zip(route[:-2], route[1:-1], route[2:]):
            counts.setdefault((previous, here), Counter())[after] += 1
    table = {}
    for situation, next_counts in counts.items():
        total = sum(next_counts.values())
        table[situation] = {}
        for tower, count in next_counts.items():
            table[situation][tower] = count / total
    return table


def strategy_values(maze, previous, here, goal, habit, steps_to_goal):
    """
    maze = the maze graph
    previous = the tower before this one, or None on the first step of a trial
    here, goal = tower names
    habit = from habit_table()
    steps_to_goal = a dict, tower -> shortest-path steps to the goal

    A situation the mouse never met gets a habit of 0, which is the same as in doohan's code, and vector is 0 when
    the mouse walks over the goal tower without poking, because there's no direction to the goal from there.

    It scores every neighbour of here on the four strategies.

    returns (neighbours, values), where neighbours is a sorted list of towers and values is an array shaped
    (neighbours, 4) in the order of STRATEGIES.

    """
    neighbours = sorted(maze[here])
    to_goal = position(goal) - position(here)  # shape (2,)
    distance = np.linalg.norm(to_goal)
    # next tower -> share, which is empty if the mouse never met this situation
    habit_here = habit.get((previous, here), {})

    # one value per neighbour in each list
    vector, structure, habit_share, backtrack = [], [], [], []
    for neighbour in neighbours:
        # the step is one of (1, 0), (-1, 0), (0, 1) or (0, -1)
        step = position(neighbour) - position(here)
        vector.append(step @ to_goal / distance if distance > 0 else 0.0)
        structure.append(np.sign(steps_to_goal[here] - steps_to_goal[neighbour]))
        habit_share.append(habit_here.get(neighbour, 0))
        backtrack.append(-1 if neighbour == previous else 0)
    values = np.column_stack([vector, structure, habit_share, backtrack])  # shape (neighbours, 4)
    return neighbours, values


def decisions(maze, routes, goals, habit):
    """
    maze and habit are the same as in strategy_values().
    routes, goals = one real session (steps.session_routes)

    There is one decision per step, at every tower of a route except the last one.

    returns a list of (values, index of the neighbour the mouse took), with one entry per decision.

    """
    out = []
    for route, goal in zip(routes, goals):
        steps_to_goal = nx.shortest_path_length(maze, target=goal)
        previous = None
        for here, taken in zip(route[:-1], route[1:]):
            neighbours, values = strategy_values(maze, previous, here, goal, habit, steps_to_goal)
            out.append((values, neighbours.index(taken)))
            previous = here
    return out


def negative_log_likelihood(weights, decision_list):
    """
    weights = one weight per strategy
    decision_list = from decisions()

    returns minus the summed log probability of every choice the mouse made under the softmax.

    """
    total = 0.0
    for values, chosen in decision_list:
        scores = values @ weights  # shape (neighbours,)
        # subtracting the largest score keeps exp from overflowing, and doesn't change the probabilities
        scores = scores - scores.max()
        log_probability = scores[chosen] - np.log(np.exp(scores).sum())
        total -= log_probability
    return total


def fit_weights(maze, routes, goals, habit):
    """
    maze, routes, goals and habit are the same as in decisions().

    The weights are on the raw strategy values, so that they can be used to run the agent, while doohan z-scores
    the values first to compare weights across strategies, which only rescales each weight.

    It fits the four weights by maximum likelihood, using BFGS from zeros as in doohan's code.

    returns the weights, an array shaped (4,).

    """
    decision_list = decisions(maze, routes, goals, habit)
    start = np.zeros(len(STRATEGIES))
    fit = minimize(negative_log_likelihood, start, args=(decision_list,), method="BFGS")
    return fit.x


def draw_next_tower(maze, previous, here, goal, weights, habit, steps_to_goal, rng):
    """
    maze, previous, here, goal, habit and steps_to_goal are the same as in strategy_values().
    weights = from fit_weights()
    rng = a numpy random generator

    It draws the next tower from the softmax of the weighted strategy values.

    returns the tower.

    """
    neighbours, values = strategy_values(maze, previous, here, goal, habit, steps_to_goal)
    scores = values @ weights  # shape (neighbours,)
    probabilities = np.exp(scores - scores.max())
    probabilities = probabilities / probabilities.sum()
    return neighbours[rng.choice(len(neighbours), p=probabilities)]


def segments_starting_with(library, here, next_tower, goal):
    """
    library = the segments, from make_library()
    here, next_tower = the step that is about to be taken
    goal = the trial's goal

    Segments that pass through the goal before their end are left out, because reaching the goal ends the trial.

    returns the library indices of the segments whose first step is here -> next_tower.

    """
    out = []
    for index, segment in enumerate(library):
        first_step_matches = segment[0] == here and segment[1] == next_tower
        passes_goal = goal in segment[:-1]
        if first_step_matches and not passes_goal:
            out.append(index)
    return out


def walk(maze, start, goal, weights, habit, rng, library=(), commit=0.0, max_steps=2000):
    """
    maze, start, goal and habit are the same as in strategy_values().
    weights = from fit_weights()
    rng = a numpy random generator, e.g. np.random.default_rng(0)
    library = the segments, from make_library(), where an empty library gives the plain model
    commit = the chance of running the rest of a segment once its first step is taken
    max_steps = it raises an error if the trial hasn't ended by then

    It runs one trial, where at every tower the next tower is drawn from the softmax of the weighted strategy
    values, and if that step is the first step of one or more segments, then with probability commit one of them is
    picked at random and the rest of it is run.

    returns (route, segment_of_step), where route is the list of towers and segment_of_step has one entry per step,
    which is the library index of the segment that step belongs to, or -1 for a primitive step.

    """
    # tower -> steps left to the goal
    steps_to_goal = nx.shortest_path_length(maze, target=goal)
    route = [start]
    segment_of_step = []
    previous = None
    while route[-1] != goal:
        if len(route) > max_steps:
            raise RuntimeError(f"no goal after {max_steps} steps")
        here = route[-1]
        next_tower = draw_next_tower(maze, previous, here, goal, weights, habit, steps_to_goal, rng)
        candidates = segments_starting_with(library, here, next_tower, goal)

        if candidates and rng.random() < commit:
            chosen = candidates[rng.integers(len(candidates))]
            rest_of_segment = library[chosen][1:]
            route.extend(rest_of_segment)
            segment_of_step.extend([chosen] * len(rest_of_segment))
        else:
            route.append(next_tower)
            segment_of_step.append(-1)
        previous = route[-2]
    return route, segment_of_step


def run_trials(maze, starts, goals, weights, habit, rng, libraries=None, commit=0.0):
    """
    maze, weights, habit, rng and commit are the same as in walk().
    starts, goals = one start tower and one goal tower per trial
    libraries = one library per trial, or None for no segments, where agent B gets the same library on every trial
        and agent A gets a new one on every trial (see Decision 14)

    returns (routes, segment_of_step_per_trial), with one entry per trial as in walk(), where the segment indices
    refer to that trial's library.

    """
    if libraries is None:
        libraries = [()] * len(starts)
    routes = []
    segment_of_step_per_trial = []
    for start, goal, library in zip(starts, goals, libraries):
        route, segment_of_step = walk(maze, start, goal, weights, habit, rng, library, commit)
        routes.append(route)
        segment_of_step_per_trial.append(segment_of_step)
    return routes, segment_of_step_per_trial


def extra_steps(maze, routes):
    """
    maze = the maze graph
    routes = a list of routes

    returns the extra steps each route took over the shortest route, with one value per route.

    """
    excess = []
    for route in routes:
        steps_taken = len(route) - 1
        shortest = nx.shortest_path_length(maze, route[0], route[-1])
        excess.append(steps_taken - shortest)
    return np.array(excess)


def pieces(route, n_steps):
    """
    route = a list of towers
    n_steps = the length of the pieces in steps

    returns every piece of the route that is n_steps long, overlapping, with each piece a tuple of n_steps + 1
    towers.

    """
    out = []
    for first in range(len(route) - n_steps):
        out.append(tuple(route[first:first + n_steps + 1]))
    return out


def recurring_share(routes, n_steps):
    """
    routes = one session's routes, real or simulated
    n_steps = the length of the pieces in steps

    Running a model of the same session that only has one-step habits gives the share you'd expect from habits and
    the maze layout alone.

    It cuts every route into all of its pieces of n_steps steps, and checks which pieces also turn up in another
    trial of the same session.

    returns the share of all pieces that recur, from 0 to 1, or 0 if no route is long enough.

    """
    pieces_per_trial = [pieces(route, n_steps) for route in routes]

    # piece -> how many trials it shows up in
    trials_with_piece = Counter()
    for trial_pieces in pieces_per_trial:
        trials_with_piece.update(set(trial_pieces))

    total = 0
    recurring = 0
    for trial_pieces in pieces_per_trial:
        for piece in trial_pieces:
            total += 1
            if trials_with_piece[piece] >= 2:
                recurring += 1
    if total == 0:
        return 0.0
    return recurring / total


def make_library(plain_routes, n_segments, shortest, longest, rng, max_tries=100_000):
    """
    plain_routes = routes of the plain model, from run_trials() with no libraries
    n_segments = how many segments go in the library
    shortest, longest = the range of segment lengths in steps
    rng = a numpy random generator
    max_tries = it gives up after this many tries

    Segments come from the plain model's routes, so they are pieces that a mouse-like agent walks anyway, wherever
    they fall (on the shortest route, on a detour or while wandering), and they lie on the way to real goals. A
    segment only goes one way.

    It picks a random route and a random piece of it, with a length drawn uniformly from shortest to longest, and
    keeps the piece if it isn't in the library yet.

    returns the library, a list of routes.

    """
    library = []
    for _ in range(max_tries):
        if len(library) == n_segments:
            return library
        route = plain_routes[rng.integers(len(plain_routes))]
        length = int(rng.integers(shortest, longest + 1))
        # the route is too short for this length
        if len(route) - 1 < length:
            continue
        # the index of the segment's first tower in the route
        first = int(rng.integers(len(route) - length))
        segment = route[first:first + length + 1]
        if segment not in library:
            library.append(segment)
    raise RuntimeError(f"only found {len(library)} of {n_segments} segments in {max_tries} tries")


def other_routes(sessions, folder):
    """
    sessions = a list of (folder, routes) for one mouse on one maze
    folder = the session to leave out

    returns every route from the mouse's other sessions, in one list.

    """
    out = []
    for other_folder, routes in sessions:
        if other_folder != folder:
            out.extend(routes)
    return out


def first_long_session(sessions, min_trials):
    """
    sessions = a list of (folder, session info), from data.dev_sessions()
    min_trials = the fewest trials a session may have

    returns (folder, info, routes, goals) of the first session that has at least min_trials trials.

    """
    for folder, info in sessions:
        routes, goals = steps.session_routes(data.session(folder, files=data.PATH_FILES))
        if len(routes) >= min_trials:
            return folder, info, routes, goals
    raise RuntimeError(f"no session with {min_trials} trials or more")


def fit_session(min_trials=50):
    """
    min_trials = sessions with fewer trials than this are skipped (the first days have under 15)

    This is the session that test 0 runs on, and its habits come only from the mouse's other sessions, so the
    fitted session never sees its own choices inside its habits.

    It finds the first maze_1 ephys dev session with at least min_trials trials, builds the habit table from the
    same mouse's other dev sessions on maze_1, and fits the strategy weights to it.

    returns (maze, routes, goals, habit, weights).

    """
    maze_1 = data.dev_sessions("ephys", mazes=("maze_1",))
    folder, info, routes, goals = first_long_session(maze_1, min_trials)

    # (folder, routes) of this mouse's maze_1 sessions
    same_mouse = []
    for other_folder, other_info in maze_1:
        if other_info["subject_ID"] == info["subject_ID"]:
            their_routes, _ = steps.session_routes(data.session(other_folder, files=data.PATH_FILES))
            same_mouse.append((other_folder, their_routes))

    maze = data.maze_graph(info)
    habit = habit_table(other_routes(same_mouse, folder))
    weights = fit_weights(maze, routes, goals, habit)
    return maze, routes, goals, habit, weights
