"""
stacks levels (D13). a level is trained, frozen, run over every step, and its winners are fed back as new features
for the next level. nothing is learned live, a frozen level never changes again.

the feedback is two events per unit by default: "this unit started winning" and "this unit stopped winning" (onset
and offset). "sustained" feeds back 1 on every step a unit wins instead, for the head-to-head on agent B.

"""
import numpy as np

from iofs import features, learner


def feedback(unit_per_step, K, kind="onset_offset"):
    """
    unit_per_step = the winning unit at every step of one trial, shaped (steps,)
    K = how many units the level has
    kind = "onset_offset" or "sustained"

    a run is a stretch of steps where the same unit keeps winning. the trial's first step starts a run and its last
    step ends one (D9).

    turns one trial's winners into features for the next level.

    returns an array shaped (steps, 2K) for onset_offset (onsets first, then offsets), or (steps, K) for sustained.

    """
    steps = len(unit_per_step)
    sustained = np.zeros((steps, K))  # shape (steps, K)
    sustained[np.arange(steps), unit_per_step] = 1
    if kind == "sustained":
        return sustained
    assert kind == "onset_offset"

    previous_unit = np.concatenate([[-1], unit_per_step[:-1]])  # -1 means "before the trial"
    next_unit = np.concatenate([unit_per_step[1:], [-1]])  # -1 means "after the trial"
    onset = sustained * (unit_per_step != previous_unit)[:, None]
    offset = sustained * (unit_per_step != next_unit)[:, None]
    return np.concatenate([onset, offset], axis=1)


def fit_level(trial_features, grid, kind, K, rng):
    """
    trial_features = one array per training trial, each shaped (steps, features)
    grid, kind = the same as in features.readouts()
    K and rng are the same as in learner.train().

    builds the inputs of every training trial, fits the normaliser on them, and trains the learner.

    returns the frozen level, a dict with mean, sd, weights and changed (the convergence curve).

    """
    inputs = []
    for f in trial_features:
        inputs.append(features.trial_input(f, grid, kind))
    X = np.concatenate(inputs)  # shape (moments, dims)
    mean, sd = learner.fit_normaliser(X)
    weights, changed = learner.train(learner.normalise(X, mean, sd), K, rng)
    return {"mean": mean, "sd": sd, "weights": weights, "changed": changed}


def run_level(level, trial_features, grid, kind):
    """
    level = from fit_level()
    trial_features, grid and kind are the same as in fit_level(), but any trials, not only training ones.

    uses the training mean and sd, so held-out trials are normalised the same way (D12).

    runs a frozen level over trials.

    returns one array of winning units per trial, each shaped (steps,).

    """
    unit_per_trial = []
    for f in trial_features:
        X = learner.normalise(features.trial_input(f, grid, kind), level["mean"], level["sd"])
        unit_per_trial.append(learner.winners(X, level["weights"]))
    return unit_per_trial


def fit_levels(routes, grid, kind, K, n_levels, rng, feedback_kind="onset_offset"):
    """
    routes = the training trials, one list of towers each
    grid, kind = the same as in features.readouts()
    K = units per level
    n_levels = how many levels (D13 aims for 2)
    rng = a numpy random generator
    feedback_kind = "onset_offset" or "sustained", see feedback()

    level 1 sees the observations. every next level sees the observations plus the feedback of all levels below.

    trains level 1, freezes it, runs it, adds its feedback to the features, trains level 2, and so on.

    returns (levels, unit_per_trial). levels is the list of frozen levels. unit_per_trial has one entry per level,
    each a list with one array of winning units per trial.

    """
    trial_features = []
    for route in routes:
        trial_features.append(features.observation(route))

    levels = []
    unit_per_trial = []
    for _ in range(n_levels):
        level = fit_level(trial_features, grid, kind, K, rng)
        units = run_level(level, trial_features, grid, kind)
        levels.append(level)
        unit_per_trial.append(units)

        with_feedback = []
        for f, unit_per_step in zip(trial_features, units):
            with_feedback.append(np.concatenate([f, feedback(unit_per_step, K, feedback_kind)], axis=1))
        trial_features = with_feedback
    return levels, unit_per_trial
