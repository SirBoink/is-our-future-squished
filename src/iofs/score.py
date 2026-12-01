"""
scores a level's winners against agent B's segments (see Decision 17).

There are three numbers on the steps inside segments, which are about which segment the mouse is in:
- AMI, the adjusted mutual information (vinh, epps & bailey 2010), which is how much the winning unit tells you
  about the segment, minus what chance would give, so 0 is chance and 1 is perfect.
- homogeneity, which is high when each unit sits inside one segment.
- completeness, which is high when each segment is caught by one unit (rosenberg & hirschberg 2007).

A level that tiles segments, with one unit per position inside a segment, shows up as high homogeneity and low
completeness.

There is one number on all steps, which is about segment or primitive: the homogeneity of the units for inside or
outside a segment, so each unit should be all segment or all primitive. It's not AMI, because AMI would also
punish splitting the segment steps over several units, which is fine here, and primitives aren't scored for which
one they are, because primitive steps are all sorts of different steps and the learner is right to split them.

AMI is already corrected for chance, but the homogeneities and completeness aren't, so shuffled() gives their
chance floor. The geometry baseline, because towers alone already say something about segments, is the same
learner on the present only (kind="present" in features.trial_input()).

"""
from collections import Counter

import numpy as np
from sklearn.metrics import adjusted_mutual_info_score, homogeneity_completeness_v_measure


def step_labels(segment_of_step):
    """
    segment_of_step = from agents.walk(), one entry per step

    A tower gets the label of the step that brought the mouse there, which is the same way heading works in
    features.observation(), so the first tower of a segment counts as before it, and the first step of the trial
    counts as a primitive.

    It turns the step labels of one trial into one label per tower of the route.

    returns an array shaped (towers,), holding the segment index or -1 for a primitive.

    """
    return np.array([-1] + list(segment_of_step))


def score(labels, units):
    """
    labels = the step labels of all trials, joined together, from step_labels()
    units = the winning unit at every step, joined in the same way

    returns a dict with which_ami, homogeneity and completeness (on the steps inside segments) and
    inside_homogeneity (on all steps).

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
    n_shuffles = how many shuffles to average over

    This is the chance floor, because shuffling the units over steps keeps how often each unit wins, but breaks any
    link to the segments.

    returns the same dict as score(), averaged over the shuffles.

    """
    total = {}
    for _ in range(n_shuffles):
        one = score(labels, rng.permutation(units))
        for name, value in one.items():
            total[name] = total.get(name, 0) + value / n_shuffles
    return total


def runs_of(units):
    """
    units = the winning unit at every tower of one trial

    A run is a span of towers where the same unit keeps winning.

    returns a list of (first, last) tower indices, inclusive, with one entry per run, covering the trial in order.

    """
    runs = []
    first = 0
    for tower in range(1, len(units)):
        if units[tower] != units[first]:
            runs.append((first, tower - 1))
            first = tower
    if len(units) > 0:
        runs.append((first, len(units) - 1))
    return runs


def consistency(routes, unit_per_trial):
    """
    routes = the trials, one list of towers each
    unit_per_trial = the winning unit at every tower, one array per trial (levels.run_level)

    This score needs no labels, so it works on agent A and on the real mice too (see Decision 19).

    The score goes up with K on its own, so only compare runs that use the same K, and always compare against agent
    A on the same start and goal towers.

    If a unit holds a segment, it should win on the same towers every time the segment is run (runs_of), and runs
    of one tower are left out, so that a unit that only knows the current tower scores 0.

    For every unit, it finds the unit's most common run and counts the towers covered by its repeats.

    returns the fraction of all towers that sit in a repeat of their unit's most common run, from 0 to 1.

    """
    # unit -> Counter of runs, with each run a tuple of towers
    runs_of_unit = {}
    total_towers = 0
    for route, units in zip(routes, unit_per_trial):
        total_towers += len(route)
        for first, last in runs_of(units):
            if last == first:
                continue
            run = tuple(route[first:last + 1])
            runs_of_unit.setdefault(units[first], Counter())[run] += 1

    covered = 0
    for run_counts in runs_of_unit.values():
        most_common_run, times = run_counts.most_common(1)[0]
        covered += times * len(most_common_run)
    return covered / total_towers


def per_segment(labels, units):
    """
    labels and units are the same as in score().

    This lets recovery be broken down by segment length and by where a segment lies (see Decision 17), and a
    segment that never changes behaviour, because it lies on the only shortest route, is expected to be missed.

    For every segment, it finds the unit that wins most of its steps, and then how much of the segment that unit
    catches (recall) and how much of that unit's wins are inside the segment (precision).

    returns a dict, segment index -> {"recall", "precision"}.

    """
    labels = np.asarray(labels)
    units = np.asarray(units)
    result = {}
    for segment in np.unique(labels[labels != -1]):
        in_segment = labels == segment
        unit_values, unit_counts = np.unique(units[in_segment], return_counts=True)
        best_unit = unit_values[unit_counts.argmax()]
        result[int(segment)] = {
            "recall": np.mean(units[in_segment] == best_unit),
            "precision": np.mean(labels[units == best_unit] == segment),
        }
    return result


def segment_runs(segment_of_step_per_trial, library):
    """
    segment_of_step_per_trial = agent B's labels from agents.walk(), one list per trial
    library = agent B's library

    A segment of n steps covers n + 1 towers, from the tower where it starts to the tower where it ends, and two
    runs of the same segment back to back stay two runs.

    It finds every time a segment was run.

    returns a list of dicts with trial, first and last (tower indices into the trial's route) and segment (its
    library index).

    """
    runs = []
    for trial, segment_of_step in enumerate(segment_of_step_per_trial):
        step = 0
        while step < len(segment_of_step):
            segment = segment_of_step[step]
            if segment == -1:
                step += 1
                continue
            n_steps = len(library[segment]) - 1
            runs.append({"trial": trial, "first": step, "last": step + n_steps, "segment": segment})
            step += n_steps
    return runs


def segment_codes(unit_per_trial, runs):
    """
    unit_per_trial = the winning unit at every tower, one array per trial (levels.run_level)
    runs = from segment_runs()

    A segment that the level holds well gets few units and the same unit sequence on every run, while one unit per
    tower means the level only tracks position.

    It looks at the winning units on all the towers of every run of each segment.

    returns a dict, segment index -> {"units": the distinct units over all its runs, "modal_share": the share of
    runs with its most common unit sequence, "runs": the number of runs}.

    """
    # segment index -> list of unit sequences, one per run
    sequences = {}
    for run in runs:
        units = unit_per_trial[run["trial"]][run["first"]:run["last"] + 1]
        sequences.setdefault(run["segment"], []).append(tuple(units))

    result = {}
    for segment, of_segment in sequences.items():
        distinct_units = set()
        for sequence in of_segment:
            distinct_units.update(sequence)
        _, times_most_common = Counter(of_segment).most_common(1)[0]
        result[segment] = {
            "units": len(distinct_units),
            "modal_share": times_most_common / len(of_segment),
            "runs": len(of_segment),
        }
    return result


def covers(chunk, run):
    """
    chunk = (first, last) tower indices of a chunk, from levels.chunks()
    run = one run, from segment_runs(), in the same trial

    The edge towers of a run are shared with whatever comes before and after it, so a chunk can leave one of them
    out, but it can't reach past the segment.

    returns True if the chunk starts at the run's first tower or the one after it, ends at its last tower or the
    one before it, and is at least one step long.

    """
    first, last = chunk
    starts_right = run["first"] <= first <= run["first"] + 1
    ends_right = run["last"] - 1 <= last <= run["last"]
    return starts_right and ends_right and last > first


def runs_found(chunks_per_trial, runs, library):
    """
    chunks_per_trial = one list of (first, last) tower indices per trial, from levels.chunks()
    runs = from segment_runs()
    library = agent B's library

    A run counts as found when one of its trial's chunks covers it (covers).

    returns a dict, segment index -> {"length": in steps, "runs": the number of runs, "found": the runs found,
    "trials_found": the trials with a run found}.

    """
    result = {}
    # segment index -> set of trials
    trials_found = {}
    for segment, towers in enumerate(library):
        result[segment] = {"length": len(towers) - 1, "runs": 0, "found": 0}
        trials_found[segment] = set()

    for run in runs:
        segment = run["segment"]
        result[segment]["runs"] += 1
        for chunk in chunks_per_trial[run["trial"]]:
            if covers(chunk, run):
                result[segment]["found"] += 1
                trials_found[segment].add(run["trial"])
                break

    for segment in result:
        result[segment]["trials_found"] = len(trials_found[segment])
    return result


def false_finds_per_100_steps(routes, chunks_per_trial, runs):
    """
    routes = the trials, one list of towers each
    chunks_per_trial = one list of (first, last) tower indices per trial, from levels.chunks()
    runs = from segment_runs(), or [] for agent A

    A recurring chunk is a chunk of 2 or more steps whose towers turn up as a chunk in at least 2 trials, and the
    ones that never cover a run of a library segment are false finds, so on agent A every recurring chunk is a
    false find.

    returns how many false recurring chunks there are per 100 steps.

    """
    # trial -> its runs
    runs_of_trial = {}
    for run in runs:
        runs_of_trial.setdefault(run["trial"], []).append(run)

    # towers of a chunk -> set of trials it shows up in
    trials_of_chunk = {}
    # towers of a chunk -> True if any of its occurrences covers a run
    is_segment = {}
    for trial, (route, chunks) in enumerate(zip(routes, chunks_per_trial)):
        for first, last in chunks:
            if last - first < 2:
                continue
            towers = tuple(route[first:last + 1])
            trials_of_chunk.setdefault(towers, set()).add(trial)
            covers_a_run = False
            for run in runs_of_trial.get(trial, []):
                if covers((first, last), run):
                    covers_a_run = True
            is_segment[towers] = is_segment.get(towers, False) or covers_a_run

    false_finds = 0
    for towers, trials in trials_of_chunk.items():
        if len(trials) >= 2 and not is_segment[towers]:
            false_finds += 1
    total_steps = sum(len(route) - 1 for route in routes)
    return 100 * false_finds / total_steps
