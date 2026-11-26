"""
Past bank (project plan, Eq. past) and Post readout (Eq. post, Shankar and Howard 2012).

Time is in tower steps. 

"""
from math import factorial
import numpy as np
from squish import measure 

FWHM = 2 * np.sqrt(2 * np.log(2))  # Gaussian full width at half height, in sigmas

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


def rates(k, lag_min=2, lag_max=30, per_decade=80):
    """
    Decay rates s for post(): log-spaced tau* in [lag_min, lag_max], plus k padding rates at each end
    that post() drops. Same tau* (same cells) for every k.

    80 per decade keeps post() within ~3% of the analytic kernel up to k = 8. It fails by k = 12 (float64 cancellation).

    """
    n = round(np.log10(lag_max / lag_min) * per_decade) + 1
    r = (lag_max / lag_min) ** (1 / (n - 1))
    return np.sort(k / (lag_min * r ** np.arange(-k, n + k)))


def fixed_past(f, tau, sigma):
    """
    Fixed-width control: an event j >= 1 steps ago adds exp(-(j - tau*)^2 / (2 sigma^2)), same sigma for every cell.

    Lag 0 gives 0, as in the bank (tau^k is 0 there; the reward step's frames straddle the poke).
    f: (steps,) or (steps, features). Returns f.shape + (len(tau),).

    """
    f = np.asarray(f, float)
    R = np.zeros(f.shape + tau.shape)
    for j in range(1, min(len(f), int(tau.max() + 10 * sigma) + 1)):  # beyond: < e^-50
        R[j:] += f[:-j, ..., None] * np.exp(-(j - tau) ** 2 / (2 * sigma ** 2))
    return R


def fixed_future(f, tau, sigma):
    """
    Fixed-width control of the hindsight future: events j >= 1 steps ahead. Pass one trial's steps only (D6).

    """
    return fixed_past(np.asarray(f, float)[::-1], tau, sigma)[::-1]


def control_sigma(k, s, rule="mid"):
    """
    sigma of the fixed-width control, matched to the bank's width (measure.width) after one isolated reward.

    rule "mid": the bank cell nearest the geometric middle tau*. 
    rule "mean": mean over all cells.

    """
    f = np.zeros(int(10 * k / s.min()))  # long enough for the slowest cell's far flank
    f[0] = 1
    R, tau = post(past(f, s), s, k)
    w = np.array([measure.width(r)[1] for r in R.T])
    if rule == "mid":
        return w[np.argmin(np.abs(np.log(tau) - np.log(tau).mean()))] / FWHM
    assert rule == "mean"
    return w.mean() / FWHM