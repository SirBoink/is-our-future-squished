"""
simulated mice for test 0. both walk the real maze graph (data.maze_graph) from a start tower to a goal tower.

agent A has no segments: it takes a shortest route every trial, and where several moves are equally good it picks one at
random. agent B has segments: it carries a small library of fixed multi-step routes and runs one whole whenever it fits,
with single shortest-route steps (glue) in between.

a route is the list of towers visited, start first and goal last. moves are counted between towers, so a route of
n + 1 towers has n moves.

"""
import networkx as nx


def shortest_route(maze, start, goal, rng):
    """
    maze = the maze graph (data.maze_graph)
    start, goal = tower names like "C2"
    rng = a numpy random generator, e.g. np.random.default_rng(0)

    agent A. at every tower it looks at the neighbours that are one move closer to the goal and picks one at random,
    so equally short routes all get used, none is a habit.

    returns the route, a list of towers.

    """
    moves_to_goal = nx.shortest_path_length(maze, target=goal)  # dict, tower -> moves left to the goal
    route = [start]
    while route[-1] != goal:
        here = route[-1]
        closer = []
        for neighbour in sorted(maze[here]):  # sorted so the same seed gives the same route
            if moves_to_goal[neighbour] == moves_to_goal[here] - 1:
                closer.append(neighbour)
        route.append(closer[rng.integers(len(closer))])
    return route


def make_library(maze, starts, goals, n_segments, shortest, longest, rng):
    """
    maze and rng are the same as in shortest_route().
    starts, goals = one start and one goal tower per trial, from a real session
    n_segments = how many segments in the library
    shortest, longest = the range of segment lengths, in steps

    segments are cut from the session's own trials, because random routes on the maze almost never lie on the way
    to a real goal (on a 9-trial maze_1 session B used them on 0% of moves). they're still picked by us, not taken
    from the mouse's paths. every segment is part of a shortest route, so running one never wastes moves by itself.
    a segment is one-way, running it backwards is a different route.

    picks a random trial, a random shortest route for it (agent A), and a random stretch of that route of random
    length. repeats until there are n_segments different ones.

    returns the library, a list of routes.

    """
    library = []
    while len(library) < n_segments:
        trial = rng.integers(len(starts))
        route = shortest_route(maze, starts[trial], goals[trial], rng)
        length = int(rng.integers(shortest, longest + 1))
        if len(route) - 1 < length:  # trial too short for this length, try another
            continue
        first = int(rng.integers(len(route) - length))  # index of the segment's first tower in the route
        segment = route[first:first + length + 1]
        if segment not in library:
            library.append(segment)
    return library


def segment_route(maze, start, goal, library, slack, use_probability, rng):
    """
    maze, start, goal and rng are the same as in shortest_route().
    library = the segments, from make_library()
    slack = how many extra moves a trial may spend on segments, beyond the shortest route
    use_probability = the chance of running a segment that fits, so 0 gives agent A and 1 always uses one

    the maze is a grid, so any detour costs an even number of moves. slack 0 only allows segments that lie on a
    shortest route, slack 2 allows one small detour per trial.

    agent B. at every tower it looks for segments that start here and fit: the goal isn't passed through partway, and
    moves so far + the segment + moves from its end to the goal stay within shortest + slack. if some fit, with
    probability use_probability it picks one at random and runs the whole thing, no replanning inside. otherwise
    it takes one shortest-route step (glue).

    returns (route, segment_of_move). route is the list of towers. segment_of_move has one entry per move, the
    library index of the segment that move belongs to, or -1 for a glue move.

    """
    moves_to_goal = nx.shortest_path_length(maze, target=goal)  # dict, tower -> moves left to the goal
    budget = moves_to_goal[start] + slack  # the most moves this trial may take
    route = [start]
    segment_of_move = []
    while route[-1] != goal:
        here = route[-1]
        moves_so_far = len(route) - 1

        fitting = []  # library indices of segments that could run from here
        for index, segment in enumerate(library):
            if segment[0] != here:
                continue
            if goal in segment[:-1]:  # would walk past the goal, which ends the trial
                continue
            segment_moves = len(segment) - 1
            if moves_so_far + segment_moves + moves_to_goal[segment[-1]] <= budget:
                fitting.append(index)

        if fitting and rng.random() < use_probability:
            chosen = fitting[rng.integers(len(fitting))]
            segment = library[chosen]
            route.extend(segment[1:])
            segment_of_move.extend([chosen] * (len(segment) - 1))
        else:
            next_tower = shortest_route(maze, here, goal, rng)[1]
            route.append(next_tower)
            segment_of_move.append(-1)
    return route, segment_of_move
