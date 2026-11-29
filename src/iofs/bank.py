"""
the past bank, the hindsight future bank, the post readout, and the fixed-width control cells.

the bank is the model from the project plan (eq. past, eq. future), and the readout is the post inversion
from shankar and howard (2012). time is counted in tower steps everywhere.

"""
from math import factorial
import numpy as np
from iofs import measure

FWHM = 2 * np.sqrt(2 * np.log(2))  # full width at half height of a gaussian, in sigmas

def past(f, s):
    """
    f = input per step, shaped (steps,) or (steps, features)
    s = array of decay rates

    runs a leaky integrator for every decay rate, F(s,t) = e^(-s) F(s,t-1) + f(t).

    returns an array shaped f.shape + (len(s),).

    """
    f = np.asarray(f, float)
    F = np.empty(f.shape + s.shape)
    prev = 0.0
    for t in range(len(f)):
        F[t] = prev = np.exp(-s) * prev + f[t, ..., None]
    return F


def future(f, s):
    """
    f and s are the same as in past().

    pass one trial's steps only, from cue to reward step (D6).

    the hindsight future bank, G(s,t) = sum over tau >= 1 of e^(-s tau) f(t+tau), built from the steps the mouse
    actually took (eq. future).
 
    returns an array shaped f.shape + (len(s),).

    """
    f = np.asarray(f, float)
    return past(f[::-1], s)[::-1] - f[..., None]


def post(F, s, k):
    """
    F = a bank from past() or future(), 
    s = its decay rates 
    k = the sharpness (k >= 1)

    the derivatives are finite differences, so the k rates at each end are wrong and are dropped.
    
    the post inversion over the last axis. it gives one cell per rate, with preferred lag tau* = k/s, and an event
    tau steps ago makes that cell respond roughly like tau^k e^(-k tau/tau*).

    returns (readout, tau_star).

    """
    assert k >= 1
    D = F
    for _ in range(k):
        D = np.gradient(D, s, axis=-1)
    R = (-1) ** k / factorial(k) * s ** (k + 1) * D
    return R[..., k:-k], (k / s)[k:-k]


def rates(k, lag_min=2, lag_max=30, per_decade=80):
    """
    k = the sharpness that post() will use
    lag_min, lag_max = the range of the preferred lags tau*
    per_decade = how many rates per decade of tau*

    80 rates per decade keeps post() within about 3% of the exact kernel up to k = 8. it breaks down by k = 12,
    because of float64 cancellation.

    the decay rates s to feed into post(). the preferred lags tau* are log-spaced between lag_min and lag_max, and
    k extra rates are added at each end because post() drops them. so every k gives the same cells.

    returns the sorted array of rates.

    """
    n = round(np.log10(lag_max / lag_min) * per_decade) + 1
    r = (lag_max / lag_min) ** (1 / (n - 1))
    return np.sort(k / (lag_min * r ** np.arange(-k, n + k)))


def fixed_past(f, tau, sigma):
    """
    f = input per step, shaped (steps,) or (steps, features)
    tau = the preferred lags
    sigma = one width, the same for every cell

    lag 0 gives 0, the same as in the bank (tau^k is 0 there, and the reward step's frames straddle the poke).

    the fixed-width control. an event j >= 1 steps ago adds exp(-(j - tau*)^2 / (2 sigma^2)).

    returns an array shaped f.shape + (len(tau),).

    """
    f = np.asarray(f, float)
    R = np.zeros(f.shape + tau.shape)
    for j in range(1, min(len(f), int(tau.max() + 10 * sigma) + 1)):  # anything further is below e^-50
        R[j:] += f[:-j, ..., None] * np.exp(-(j - tau) ** 2 / (2 * sigma ** 2))
    return R


def fixed_future(f, tau, sigma):
    """
    f, tau and sigma are the same as in fixed_past().

    pass one trial's steps only (D6).

    the fixed-width control for the hindsight future, so events j >= 1 steps ahead.

    returns an array shaped f.shape + (len(tau),).

    """
    return fixed_past(np.asarray(f, float)[::-1], tau, sigma)[::-1]


def control_sigma(k, s, rule="mid"):
    """
    k = the bank's sharpness
    s = the bank's decay rates
    rule = "mid" matches the bank cell nearest the geometric middle tau*, "mean" matches the average width of all cells

    the sigma of the fixed-width control, matched to the bank's width (measure.width) after one isolated reward.

    returns sigma.

    """
    f = np.zeros(int(10 * k / s.min()))  # long enough for the slowest cell's far flank
    f[0] = 1
    R, tau = post(past(f, s), s, k)
    w = np.array([measure.width(r)[1] for r in R.T])
    if rule == "mid":
        return w[np.argmin(np.abs(np.log(tau) - np.log(tau).mean()))] / FWHM
    assert rule == "mean"
    return w.mean() / FWHM
