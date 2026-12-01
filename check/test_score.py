"""
the score on hand-made winners where the answer is known: perfect, tiled, merged and random.

"""
import numpy as np

from iofs import score

# 3 trials. segment 0 is 3 moves, segment 1 is 2 moves, the rest is glue
MOVES = [[-1, 0, 0, 0, -1], [1, 1, -1, -1], [-1, -1, 0, 0, 0, 1, 1]]
LABELS = np.concatenate([score.step_labels(moves) for moves in MOVES])


def test_step_labels():
    assert list(score.step_labels([0, 0, -1])) == [-1, 0, 0, -1]


def test_perfect():
    units = np.where(LABELS == -1, 9, LABELS)  # one unit per segment, glue all on unit 9
    result = score.score(LABELS, units)
    for name in ("which_ami", "homogeneity", "completeness", "inside_homogeneity"):
        assert np.isclose(result[name], 1), name


def test_tiled():
    # a different unit for every position inside a segment: each unit is inside one segment, but each segment is split
    units = []
    for moves in MOVES:
        labels = score.step_labels(moves)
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
    units = np.where(LABELS == -1, 9, 0)  # both segments on one unit: it finds segments but not which
    result = score.score(LABELS, units)
    assert np.isclose(result["inside_homogeneity"], 1)
    assert np.isclose(result["completeness"], 1)
    assert np.isclose(result["homogeneity"], 0)


def test_shuffled_floor():
    rng = np.random.default_rng(0)
    labels = np.repeat([-1, 0, 1, 2], 200)
    units = np.where(labels == -1, 9, labels)  # perfect before shuffling
    floor = score.shuffled(labels, units, rng)
    assert abs(floor["which_ami"]) < 0.02
    assert floor["homogeneity"] < 0.05 and floor["completeness"] < 0.05 and floor["inside_homogeneity"] < 0.05
