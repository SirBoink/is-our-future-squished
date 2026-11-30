"""
one level of the model: the input normalisation (D12) and the competitive hebbian learner (rumelhart & zipser 1985).

K hidden units each hold a unit-length weight vector. at every moment the unit whose weights best match the input
(cosine) wins, and only the winner moves its weights toward that input. in the end each unit is roughly the average
of the moments it won, so it's online k-means on the sphere.

"""
import numpy as np


def fit_normaliser(X):
    """
    X = training inputs, all trials stacked, shaped (moments, dims)

    columns that never change (a tower no trial visits, a cell that is always 0) get sd 1, so they stay 0 after
    z-scoring instead of dividing by 0.

    the per-cell z-score is fit here, on training trials only (D12).

    returns (mean, sd), each shaped (dims,).

    """
    mean = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd == 0] = 1
    return mean, sd


def normalise(X, mean, sd):
    """
    X = inputs, shaped (moments, dims)
    mean, sd = from fit_normaliser()

    z-scores every cell, then scales every moment to unit length (D12).

    returns an array shaped like X.

    """
    Z = (X - mean) / sd  # shape (moments, dims)
    length = np.linalg.norm(Z, axis=1, keepdims=True)  # shape (moments, 1)
    length[length == 0] = 1  # a moment equal to the mean everywhere stays 0
    return Z / length


def winners(X, weights):
    """
    X = normalised inputs, shaped (moments, dims)
    weights = the units' weights, shaped (K, dims), each row unit length

    both are unit length, so the dot product is the cosine.

    picks the winning unit for every moment, with no learning.

    returns an array of unit indices, shaped (moments,).

    """
    match = X @ weights.T  # shape (moments, K)
    return match.argmax(axis=1)


def train(X, K, rng, eta=0.1, tolerance=0.01, max_passes=100):
    """
    X = normalised training inputs, shaped (moments, dims)
    K = how many hidden units
    rng = a numpy random generator
    eta = the starting learning rate. it shrinks to eta / (1 + pass) on each pass
    tolerance = stop once fewer than this fraction of moments changed winner since the last pass
    max_passes = stop here even if it hasn't settled

    dead units (units that won no moment in a pass) are moved onto a random moment, the usual k-means fix. it's
    used here instead of desieno's conscience, because it needs no extra settings.

    units start as K different random moments. every pass visits the moments in a new random order. the winner
    moves toward the moment, w <- w + eta (x - w), and is scaled back to unit length. after each pass every moment
    is reassigned with the current weights to see how many changed winner.

    returns (weights, changed). weights is shaped (K, dims). changed is the fraction of moments that changed
    winner on each pass, the convergence curve.

    """
    start = rng.choice(len(X), size=K, replace=False)
    weights = X[start].copy()  # shape (K, dims)
    previous = winners(X, weights)
    changed = []
    for done in range(max_passes):
        rate = eta / (1 + done)
        for moment in rng.permutation(len(X)):
            x = X[moment]
            winner = np.argmax(weights @ x)
            weights[winner] += rate * (x - weights[winner])
            weights[winner] /= np.linalg.norm(weights[winner])

        current = winners(X, weights)
        dead = np.setdiff1d(np.arange(K), current)
        weights[dead] = X[rng.choice(len(X), size=len(dead), replace=False)]
        if len(dead) > 0:
            current = winners(X, weights)

        changed.append(np.mean(current != previous))
        previous = current
        if changed[-1] < tolerance and len(dead) == 0:
            break
    return weights, np.array(changed)
