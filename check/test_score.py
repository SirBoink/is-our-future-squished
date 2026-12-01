"""
checks for the scores, on hand-made winners where the answer is known, which are perfect, tiled, merged and
random winners.

"""
import numpy as np

from iofs import score

# 3 trials, one label per step. segment 0 is 3 steps, segment 1 is 2 steps, the rest are primitives
TRIALS = [[-1, 0, 0, 0, -1], [1, 1, -1, -1], [-1, -1, 0, 0, 0, 1, 1]]
LABELS = np.concatenate([score.step_labels(segment_of_step) for segment_of_step in TRIALS])


def test_step_labels():
    assert list(score.step_labels([0, 0, -1])) == [-1, 0, 0, -1]


def test_perfect():
    # there is one unit per segment, and the primitives are all on unit 9
    units = np.where(LABELS == -1, 9, LABELS)
    result = score.score(LABELS, units)
    for name in ("which_ami", "homogeneity", "completeness", "inside_homogeneity"):
        assert np.isclose(result[name], 1), name


def test_tiled():
    # there is a different unit for every position inside a segment, so each unit is inside one segment, but each
    # segment is split
    units = []
    for segment_of_step in TRIALS:
        labels = score.step_labels(segment_of_step)
        position = 0
        for step, label in enumerate(labels):
            if label == -1:
                units.append(9)
                position = 0
            else:
                units.append(10 * (label + 1) + position)
                position += 1
    result = score.score(LABELS, np.array(units))
    assert np.isclose(result["homogeneity"], 1) and np.isclose(result["inside_homogeneity"], 1)
    assert result["completeness"] < 0.6


def test_merged():
    # both segments are on one unit, so it finds segments but not which one
    units = np.where(LABELS == -1, 9, 0)
    result = score.score(LABELS, units)
    assert np.isclose(result["inside_homogeneity"], 1)
    assert np.isclose(result["completeness"], 1)
    assert np.isclose(result["homogeneity"], 0)


def test_shuffled_floor():
    rng = np.random.default_rng(0)
    labels = np.repeat([-1, 0, 1, 2], 200)
    # the units are perfect before shuffling
    units = np.where(labels == -1, 9, labels)
    floor = score.shuffled(labels, units, rng)
    assert abs(floor["which_ami"]) < 0.02
    assert floor["homogeneity"] < 0.05 and floor["completeness"] < 0.05 and floor["inside_homogeneity"] < 0.05


def test_consistency():
    routes = [["A", "B", "C", "D"], ["A", "B", "C", "E"], ["X", "B", "C", "D"]]

    # unit 0 wins B C in every trial, which is a 2-tower run 3 times, so 6 of the 12 towers
    units = [np.array([1, 0, 0, 2]), np.array([1, 0, 0, 2]), np.array([3, 0, 0, 2])]
    assert np.isclose(score.consistency(routes, units), 6 / 12)

    # unit 0 wins A B C twice and X B C once, and only its most common run counts, so 6 of the 12 towers
    units = [np.array([0, 0, 0, 2]), np.array([0, 0, 0, 2]), np.array([0, 0, 0, 2])]
    assert np.isclose(score.consistency(routes, units), 6 / 12)

    # there is a new unit at every tower, so every run is one tower long and nothing counts
    units = [np.array([0, 1, 2, 3])] * 3
    assert score.consistency(routes, units) == 0


def test_runs_of():
    assert score.runs_of([3, 3, 1, 1, 1, 3]) == [(0, 1), (2, 4), (5, 5)]
    assert score.runs_of([]) == []


def test_per_segment():
    # segment 0 is all on unit 5, but unit 5 also wins 2 primitive steps, while segment 1 is split over units 6 and
    # 7
    labels = np.array([-1, 0, 0, 0, -1, 1, 1, 1, 1, -1, -1])
    units = np.array([9, 5, 5, 5, 5, 6, 6, 6, 7, 5, 9])
    result = score.per_segment(labels, units)
    assert np.isclose(result[0]["recall"], 1) and np.isclose(result[0]["precision"], 3 / 5)
    assert np.isclose(result[1]["recall"], 3 / 4) and np.isclose(result[1]["precision"], 1)


def test_segment_runs_and_codes():
    library = [["B", "C", "D"], ["X", "Y"]]
    segment_of_step = [[-1, 0, 0, -1], [0, 0, 1], [-1, 0, 0]]
    runs = score.segment_runs(segment_of_step, library)
    assert runs == [
        {"trial": 0, "first": 1, "last": 3, "segment": 0},
        {"trial": 1, "first": 0, "last": 2, "segment": 0},
        {"trial": 1, "first": 2, "last": 3, "segment": 1},
        {"trial": 2, "first": 1, "last": 3, "segment": 0},
    ]

    # segment 0 gets the units 4 5 5 twice and 4 5 6 once
    unit_per_trial = [np.array([9, 4, 5, 5, 9]), np.array([4, 5, 5, 7]), np.array([9, 4, 5, 6])]
    codes = score.segment_codes(unit_per_trial, runs)
    assert codes[0] == {"units": 3, "modal_share": 2 / 3, "runs": 3}
    assert codes[1] == {"units": 2, "modal_share": 1, "runs": 1}


def test_covers():
    run = {"trial": 0, "first": 2, "last": 6, "segment": 0}
    # the chunk covers the run exactly
    assert score.covers((2, 6), run)
    # the chunk leaves out both shared edge towers
    assert score.covers((3, 5), run)
    # the chunk reaches past the start
    assert not score.covers((1, 6), run)
    # the chunk reaches past the end
    assert not score.covers((2, 7), run)
    # the chunk is not even one step long
    assert not score.covers((3, 3), run)


def test_runs_found_and_false_finds():
    library = [["B", "C", "D"]]
    routes = [["A", "B", "C", "D", "E"], ["X", "B", "C", "D", "Y"], ["P", "Q", "R", "S"], ["Z", "Q", "R", "S"]]
    segment_of_step = [[-1, 0, 0, -1], [-1, 0, 0, -1], [-1, -1, -1], [-1, -1, -1]]
    chunks_per_trial = [
        # the segment is cut out exactly
        [(0, 0), (1, 3), (4, 4)],
        # the segment is missed
        [(0, 1), (2, 4)],
        # Q R S is a chunk but not a segment
        [(0, 0), (1, 3)],
        # Q R S comes again, so it recurs and is a false find
        [(0, 0), (1, 3)],
    ]
    runs = score.segment_runs(segment_of_step, library)
    found = score.runs_found(chunks_per_trial, runs, library)
    assert found == {0: {"length": 2, "runs": 2, "found": 1, "trials_found": 1}}
    false_finds = score.false_finds_per_100_steps(routes, chunks_per_trial, runs)
    assert np.isclose(false_finds, 100 * 1 / 14)
