"""
scores a level's winners against agent B's segments (D17).

three numbers on the steps inside segments, about which segment the mouse is in:
- AMI, adjusted mutual information (vinh, epps & bailey 2010). how much the winning unit tells you about the segment,
  minus what chance would give. 0 is chance, 1 is perfect.
- homogeneity: each unit sits inside one segment.
- completeness: each segment is caught by one unit (rosenberg & hirschberg 2007).

a level that tiles segments (one unit per position inside a segment) shows up as high homogeneity, low completeness.

one number on all steps, about segment or glue: homogeneity of the units for inside / outside a segment, so each unit
should be all segment or all glue. it's not AMI, because AMI would also punish splitting the segment steps over
several units, which is fine here. glue isn't scored for "which", because glue moves are all sorts of different
moves and the learner is right to split them.

AMI is corrected for chance already. the homogeneities and completeness aren't, so shuffled() gives their chance floor.
the geometry baseline (towers alone already say something about segments) is the same learner on the present only,
kind="present" in features.trial_input().

"""
import numpy as np
from sklearn.metrics import adjusted_mutual_info_score, homogeneity_completeness_v_measure


def step_labels(segment_of_move):
    """
    segment_of_move = from agents.segment_route(), one entry per move

    a step gets the label of the move that brought the mouse there, the same way heading works in
    features.observation(). so the first tower of a segment counts as before it, and the first step of the trial
    counts as glue.

    turns the move labels of one trial into step labels.

    returns an array shaped (steps,), the segment index or -1 for glue.

    """
    return np.array([-1] + list(segment_of_move))


def score(labels, units):
    """
    labels = step labels of all trials, joined together, from step_labels()
    units = the winning unit at every step, joined the same way

    returns a dict with which_ami, homogeneity and completeness (steps inside segments) and inside_homogeneity
    (all steps).

    """
    labels = np.asarray(labels)
    units = np.asarray(units)
    inside = labels != -1
    homogeneity, completeness, _ = homogeneity_completeness_v_measure(labels[inside], units[inside])
    inside_homogeneity, _, _ = homogeneity_completeness_v_measure(inside, units)
    return {
        "which_ami": adjusted_mutual_info_score(labels[inside], units[inside]),
        "homogeneity": homogeneity,
        "completeness": completeness,
        "inside_homogeneity": inside_homogeneity,
    }


def shuffled(labels, units, rng, n_shuffles=20):
    """
    labels and units are the same as in score().
    rng = a numpy random generator
    n_shuffles = how many shuffles to average

    the chance floor. shuffling the units over steps keeps how often each unit wins, but breaks any link to the
    segments.

    returns the same dict as score(), averaged over the shuffles.

    """
    total = {}
    for _ in range(n_shuffles):
        one = score(labels, rng.permutation(units))
        for name, value in one.items():
            total[name] = total.get(name, 0) + value / n_shuffles
    return total
