"""
stacks levels on top of each other (see Decision 13), where a level is trained, frozen and run over every step, and
its winners are fed back as new features for the next level, so nothing is learned live and a frozen level never
changes again.

By default the feedback is two events per unit, "this unit started winning" and "this unit stopped winning" (onset
and offset), while "sustained" feeds back a 1 on every step a unit wins instead, for the head-to-head on agent B.

Every level also learns links between its own units from which unit takes over from which (transition_links), and
cuts trials into chunks where those links are weak (chunks, see Decision 20), and it does this the same way at
every level, so nothing is set up for segments to appear at one level in particular.

"""
import numpy as np

from iofs import features, learner


def feedback(unit_per_step, K, kind="onset_offset"):
    """
    unit_per_step = the winning unit at every step of one trial, shaped (steps,)
    K = how many units the level has
    kind = "onset_offset" or "sustained"

    A run is a span of steps where the same unit keeps winning, and the trial's first step always starts a run and
    its last step always ends one (see Decision 9).

    It turns one trial's winners into features for the next level.

    returns an array shaped (steps, 2K) for onset_offset, with the onsets first and then the offsets, or (steps, K)
    for sustained.

    """
    unit_per_step = np.asarray(unit_per_step)
    steps = len(unit_per_step)
    # sustained[t, j] is 1 if unit j wins at step t
    sustained = np.zeros((steps, K))
    for step, unit in enumerate(unit_per_step):
        sustained[step, unit] = 1
    if kind == "sustained":
        return sustained
    assert kind == "onset_offset"

    # the first step always starts a run
    starts_run = np.ones(steps, bool)
    starts_run[1:] = unit_per_step[1:] != unit_per_step[:-1]
    # the last step always ends a run
    ends_run = np.ones(steps, bool)
    ends_run[:-1] = unit_per_step[:-1] != unit_per_step[1:]
    onset = sustained * starts_run[:, None]  # shape (steps, K)
    offset = sustained * ends_run[:, None]
    return np.concatenate([onset, offset], axis=1)


def fit_level(trial_features, grid, kind, K, rng):
    """
    trial_features = one array per training trial, each shaped (steps, features)
    grid, kind = the same as in features.readouts()
    K and rng are the same as in learner.train().

    It builds the inputs of every training trial and trains the learner on them.

    returns the frozen level, which is a dict with weights and changed (the convergence curve).

    """
    inputs = []
    for f in trial_features:
        inputs.append(features.trial_input(f, grid, kind))
    X = np.concatenate(inputs)  # shape (moments, dims)
    weights, changed = learner.train(learner.normalise(X), K, rng)
    return {"weights": weights, "changed": changed}


def run_level(level, trial_features, grid, kind):
    """
    level = from fit_level()
    trial_features, grid and kind are the same as in fit_level(), but these can be any trials, not only training ones.

    It runs a frozen level over trials.

    returns one array of winning units per trial, each shaped (steps,).

    """
    unit_per_trial = []
    for f in trial_features:
        X = learner.normalise(features.trial_input(f, grid, kind))
        unit_per_trial.append(learner.winners(X, level["weights"]))
    return unit_per_trial


def fit_levels(routes, grid, kind, K, n_levels, rng, feedback_kind="onset_offset"):
    """
    routes = the training trials, one list of towers each
    grid, kind = the same as in features.readouts()
    K = units per level
    n_levels = how many levels there are (Decision 13 aims for 2)
    rng = a numpy random generator
    feedback_kind = "onset_offset" or "sustained" (see feedback())

    Level 1 sees the observations, and every level after it sees the observations plus the feedback of all the
    levels below it.

    It trains level 1, freezes it, runs it, learns its links and adds its feedback to the features, and then trains
    level 2 in the same way, and so on.

    returns (levels, unit_per_trial), where levels is the list of frozen levels, each a dict with weights, changed,
    forward and backward, and unit_per_trial has one entry per level, each a list with one array of winning units
    per trial.

    """
    trial_features = []
    for route in routes:
        trial_features.append(features.observation(route))

    levels = []
    unit_per_trial = []
    for _ in range(n_levels):
        level = fit_level(trial_features, grid, kind, K, rng)
        units = run_level(level, trial_features, grid, kind)
        level["forward"], level["backward"] = transition_links(units, K)
        levels.append(level)
        unit_per_trial.append(units)

        with_feedback = []
        for f, unit_per_step in zip(trial_features, units):
            events = feedback(unit_per_step, K, feedback_kind)
            with_feedback.append(np.concatenate([f, events], axis=1))
        trial_features = with_feedback
    return levels, unit_per_trial


def handovers(units):
    """
    units = the winning unit at every step of one trial

    A unit that keeps winning for a few steps is one event, so only changes of winner count.

    returns a list of (unit before, unit after), with one entry per change of winner, in order.

    """
    out = []
    for before, after in zip(units[:-1], units[1:]):
        if before != after:
            out.append((before, after))
    return out


def transition_links(unit_per_trial, K):
    """
    unit_per_trial = the winning unit at every step, one array per trial (run_level)
    K = how many units the level has

    Only handovers count, which are the same events as the onset/offset feedback, because counting every step
    instead would add a self-link for each repeat, and then a unit that holds for 3 steps before handing over to j
    would link to j at only 1/3, even when j always comes next.

    These links are the fixed points of two hebbian rules for a link from unit i to unit j (grossberg's outstar and
    instar), where the forward rule is w_ij <- w_ij + eta y_i(t) (y_j(t+1) - w_ij), learned when i stops winning
    and j takes over, and the backward rule is the same with time reversed. With eta = 1 / (how often i has handed
    over), the online rule gives exactly these shares, so they're computed by counting, and links never cross from
    one trial to the next.

    It learns which unit tends to take over from which.

    returns (forward, backward), each shaped (K, K) with a zero diagonal, where forward[i, j] is the share of i's
    handovers that went to j and backward[j, i] is the share of j's takeovers that came from i, and a unit that
    never handed over (or never took over) has a row of 0.

    """
    # counts[i, j] is how often unit j took over from unit i
    counts = np.zeros((K, K))
    for units in unit_per_trial:
        for before, after in handovers(units):
            counts[before, after] += 1

    # how often each unit handed over, and how often each unit took over, each shaped (K,)
    handed_over = counts.sum(axis=1)
    took_over = counts.sum(axis=0)
    forward = np.zeros((K, K))
    backward = np.zeros((K, K))
    for i in range(K):
        if handed_over[i] > 0:
            forward[i] = counts[i] / handed_over[i]
        if took_over[i] > 0:
            backward[i] = counts[:, i] / took_over[i]
    return forward, backward


def chunks(units, forward, backward, threshold=0.5):
    """
    units = the winning unit at every step of one trial
    forward, backward = from transition_links()
    threshold = how strong both links have to be for two steps to stay in the same chunk

    A step ends a chunk when what comes next isn't predictable from it (the forward link is below threshold), or
    when the next step can be reached from many places (the backward link is below threshold). Inside a segment
    both links are strong, while at its edges at least one of them is weak, which makes this chunking by
    transitional probability (saffran et al. 1996), with the probabilities learned by hebbian links, and steps
    where the same unit keeps winning are never cut apart.

    It cuts one trial into chunks.

    returns a list of (first, last) step indices, inclusive, covering the trial in order.

    """
    out = []
    first = 0
    for step in range(len(units) - 1):
        before, after = units[step], units[step + 1]
        if before == after:
            continue
        linked = forward[before, after] >= threshold and backward[after, before] >= threshold
        if not linked:
            out.append((first, step))
            first = step + 1
    out.append((first, len(units) - 1))
    return out
