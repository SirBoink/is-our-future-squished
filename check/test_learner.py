"""
checks for the normalisation and the competitive learner, on made-up clusters where the answer is known.

"""
import numpy as np

from iofs import learner


def clusters(rng, n_clusters=3, per_cluster=200, dims=20, noise=0.1):
    """
    rng = a numpy random generator
    n_clusters = how many clusters
    per_cluster = moments per cluster
    dims = input size
    noise = sd of the noise added around each cluster's centre

    returns (X, label), where X is shaped (moments, dims) and label is the true cluster of every moment.

    """
    centres = rng.normal(size=(n_clusters, dims))  # shape (clusters, dims)
    label = np.repeat(np.arange(n_clusters), per_cluster)
    X = centres[label] + noise * rng.normal(size=(len(label), dims))
    return X, label


def test_normalise():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(50, 6))
    # this moment is all zeros
    X[3] = 0
    Z = learner.normalise(X)
    assert np.allclose(np.linalg.norm(np.delete(Z, 3, axis=0), axis=1), 1)
    assert np.allclose(Z[3], 0)
    # only the pattern of a moment counts, not its size
    assert np.allclose(learner.normalise(5 * X), Z)


def test_train_finds_clusters():
    rng = np.random.default_rng(0)
    X, label = clusters(rng)
    Z = learner.normalise(X)
    weights, changed = learner.train(Z, 3, rng)

    assert np.allclose(np.linalg.norm(weights, axis=1), 1)
    # the learner settled
    assert changed[-1] < 0.01
    unit = learner.winners(Z, weights)
    for cluster in range(3):
        # every cluster goes to one unit
        assert len(np.unique(unit[label == cluster])) == 1
    # and every cluster goes to a different unit
    assert len(np.unique(unit)) == 3


def test_dead_units_are_restarted():
    # there is no noise, so every moment of a cluster is the same point, and with seed 3 two units start on cluster
    # 2 and two start on cluster 3, so one of each pair can never win (it's a tie that the other one always takes)
    # and clusters 0 and 1 have no unit, which means only restarting the dead units on the worst-fitting moments can
    # give every cluster its own unit
    rng = np.random.default_rng(3)
    X, label = clusters(rng, n_clusters=4, noise=0)
    Z = learner.normalise(X)
    weights, changed = learner.train(Z, 4, rng)
    unit = learner.winners(Z, weights)
    for cluster in range(4):
        assert len(np.unique(unit[label == cluster])) == 1
    assert len(np.unique(unit)) == 4
