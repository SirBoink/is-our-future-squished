"""
one level of the model, which is the input normalisation (see Decision 12) and the competitive hebbian learner
(rumelhart & zipser 1985).

K hidden units each hold a unit-length weight vector, and at every moment the unit whose weights best match the
input (by cosine) wins, and only the winner moves its weights towards that input, so in the end each unit is
roughly the average of the moments it won, which makes it online k-means on the sphere.

"""
import numpy as np


def normalise(X):
    """
    X = inputs, shaped (moments, dims)

    There's no per-cell z-score (see Decision 12), because it would rescale every cell to count the same, which
    erases what makes the bank a log-compressed code, with tall, sharp cells for the near past and future and low,
    broad ones far away, so each code keeps its own natural shape, and the controls are treated the same way.

    It scales every moment to unit length, so that each moment counts the same and the winner is picked by the
    pattern of the moment, not its size.

    returns an array shaped like X.

    """
    length = np.linalg.norm(X, axis=1, keepdims=True)  # shape (moments, 1)
    # an all-zero moment stays 0
    length[length == 0] = 1
    return X / length


def winners(X, weights):
    """
    X = normalised inputs, shaped (moments, dims)
    weights = the units' weights, shaped (K, dims), with each row of unit length

    Both are unit length, so the dot product is the cosine.

    It picks the winning unit for every moment, without any learning.

    returns an array of unit indices, shaped (moments,).

    """
    match = X @ weights.T  # shape (moments, K)
    return match.argmax(axis=1)


def train(X, K, rng, eta=0.1, tolerance=0.01, max_passes=100):
    """
    X = normalised training inputs, shaped (moments, dims)
    K = how many hidden units there are
    rng = a numpy random generator
    eta = the starting learning rate, which shrinks to eta / (1 + pass) on each pass
    tolerance = training stops once fewer than this fraction of moments changed winner since the last pass
    max_passes = training stops here even if it hasn't settled

    A dead unit is a unit that didn't win a single moment in a pass, and dead units are restarted on the moments
    that fit their own winner worst (see Decision 16), which is the same fix that matlab's and scikit-learn's
    k-means use by default for empty clusters. It's used instead of desieno's conscience, which pushes every unit
    towards winning 1/K of the time and needs two extra settings, and because the units start on real moments it
    rarely fires (no unit was left dead on agent data at K = 10, 30 or 100).

    The units start on K different random moments, and every pass visits the moments in a new random order, where
    only the winning unit learns by moving towards the moment, w <- w + eta (x - w), and is then scaled back to unit
    length.

    After each pass, every moment is given to its best unit again to count how many moments changed winner, and
    training stops when fewer than tolerance of them changed.

    returns (weights, changed), where weights is shaped (K, dims) and changed is the fraction of moments that
    changed winner on each pass, which is the convergence curve.

    """
    first_moments = rng.choice(len(X), size=K, replace=False)
    weights = X[first_moments].copy()  # shape (K, dims)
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
        if len(dead) > 0:
            # the cosine of each moment to its winner, shape (moments,)
            fit_to_own_winner = np.sum(X * weights[current], axis=1)
            # the moments that are furthest from their winner
            worst_fit = np.argsort(fit_to_own_winner)[:len(dead)]
            weights[dead] = X[worst_fit]
            current = winners(X, weights)

        changed.append(np.mean(current != previous))
        previous = current
        if changed[-1] < tolerance and len(dead) == 0:
            break
    return weights, np.array(changed)
