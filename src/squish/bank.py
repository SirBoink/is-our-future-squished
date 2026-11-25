"""
Past bank (project plan, Eq. past) and Post readout (Eq. post, Shankar and Howard 2012).

Time is in tower steps. 

"""
from math import factorial
import numpy as np


def past(f, s):
    """
    Leaky integrators F(s,t) = e^(-s) F(s,t-1) + f(t). f: (steps,) or (steps, features). 
    
    Returns f.shape + (len(s),).

    """
    f = np.asarray(f, float)
    F = np.empty(f.shape + s.shape)
    prev = 0.0
    for t in range(len(f)):
        F[t] = prev = np.exp(-s) * prev + f[t, ..., None]
    return F


def future(f, s):
    """
    Hindsight future bank G(s,t) = sum_(tau>=1) e^(-s tau) f(t+tau), from the steps actually taken (Eq. future).

    Pass one trial's steps only (cue to reward step, D6). 

    """
    f = np.asarray(f, float)
    return past(f[::-1], s)[::-1] - f[..., None]


def post(F, s, k):
    """
    Post inversion over the last axis: one unit per rate, tau* = k/s. Event tau steps ago gives ~ tau^k e^(-k tau/tau*).
    Derivatives by finite differences, so the k rates at each end are dropped (edge error). 
    
    Returns (readout, tau_star).

    """
    assert k >= 1
    D = F
    for _ in range(k):
        D = np.gradient(D, s, axis=-1)
    R = (-1) ** k / factorial(k) * s ** (k + 1) * D
    return R[..., k:-k], (k / s)[k:-k]