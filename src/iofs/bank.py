"""
the past bank, the hindsight future bank, the post readout, and the fixed-width control cells.

The bank is the model from the project plan (eq. past and eq. future), and the readout is the post inversion from
shankar and howard (2012), with time counted in tower steps everywhere.

"""
from math import factorial
import numpy as np
from iofs import measure

# the full width at half height of a gaussian, in sigmas
FWHM = 2 * np.sqrt(2 * np.log(2))


def past(f, s):
    """
    f = the input at every step, shaped (steps,) or (steps, features)
    s = an array of decay rates

    It runs one leaky integrator for every decay rate, F(s, t) = e^(-s) F(s, t-1) + f(t).

    returns an array shaped f.shape + (len(s),).

    """
    f = np.asarray(f, float)
    F = np.empty(f.shape + s.shape)  # shape (steps, ..., rates)
    # how much of the bank is left after one step, with one value per rate
    decay = np.exp(-s)
    previous = 0.0
    for t in range(len(f)):
        F[t] = decay * previous + f[t, ..., None]  # f[t] gets a new last axis, one copy per rate
        previous = F[t]
    return F


def future(f, s):
    """
    f and s are the same as in past().

    Only pass the steps of one trial, from the cue step to the reward step (see Decision 6).

    It builds the hindsight future bank, G(s, t) = sum over tau >= 1 of e^(-s tau) f(t + tau), from the steps the
    mouse actually took (eq. future).

    returns an array shaped f.shape + (len(s),).

    """
    f = np.asarray(f, float)
    return past(f[::-1], s)[::-1] - f[..., None]


def post(F, s, k):
    """
    F = a bank from past() or future()
    s = its decay rates
    k = the sharpness (k >= 1)

    The derivatives are finite differences, so the k rates at each end come out wrong, and they are dropped.

    It applies the post inversion over the last axis, which gives one cell per rate with a preferred lag of
    tau* = k / s, and an event tau steps away makes that cell respond roughly like tau^k e^(-k tau / tau*).

    returns (readout, tau_star).

    """
    assert k >= 1
    # D becomes the k-th derivative of F with respect to s
    D = F
    for _ in range(k):
        D = np.gradient(D, s, axis=-1)
    R = (-1) ** k / factorial(k) * s ** (k + 1) * D
    readout = R[..., k:-k]  # the k rates at each end are dropped
    tau_star = (k / s)[k:-k]
    return readout, tau_star


def rates(k, lag_min=2, lag_max=30, per_decade=80):
    """
    k = the sharpness that post() will use
    lag_min, lag_max = the range of the preferred lags tau*
    per_decade = how many rates there are per decade of tau*

    80 rates per decade keeps post() within about 3% of the exact kernel up to k = 8, and it breaks down by k = 12
    because of float64 cancellation.

    It makes the decay rates s to feed into post(), where the preferred lags tau* are log-spaced between lag_min and
    lag_max, and k extra rates are added at each end because post() drops them, so every k gives the same cells.

    returns the sorted array of rates.

    """
    n_cells = round(np.log10(lag_max / lag_min) * per_decade) + 1
    # each tau* is this many times the one before it
    ratio = (lag_max / lag_min) ** (1 / (n_cells - 1))
    # this includes the k extra cells at each end
    tau_star = lag_min * ratio ** np.arange(-k, n_cells + k)
    return np.sort(k / tau_star)


def fixed_past(f, tau, sigma):
    """
    f = the input at every step, shaped (steps,) or (steps, features)
    tau = the preferred lags
    sigma = one width, the same for every cell

    Lag 0 gives 0, which is the same as in the bank, because tau^k is 0 there and because the frames of the reward
    step straddle the poke.

    It builds the fixed-width control, where an event j >= 1 steps ago adds exp(-(j - tau*)^2 / (2 sigma^2)).

    returns an array shaped f.shape + (len(tau),).

    """
    f = np.asarray(f, float)
    R = np.zeros(f.shape + tau.shape)  # shape (steps, ..., cells)
    # anything further away than this is below e^-50
    furthest = min(len(f) - 1, int(tau.max() + 10 * sigma))
    # j is how many steps ago the event was
    for j in range(1, furthest + 1):
        response_to_one_event = np.exp(-(j - tau) ** 2 / (2 * sigma ** 2))  # one value per cell
        # the input j steps back, times each cell's response at lag j
        R[j:] += f[:-j, ..., None] * response_to_one_event
    return R


def fixed_future(f, tau, sigma):
    """
    f, tau and sigma are the same as in fixed_past().

    Only pass the steps of one trial (see Decision 6).

    It builds the fixed-width control for the hindsight future, so for events j >= 1 steps ahead.

    returns an array shaped f.shape + (len(tau),).

    """
    return fixed_past(np.asarray(f, float)[::-1], tau, sigma)[::-1]


def control_sigma(k, s, rule="mid"):
    """
    k = the bank's sharpness
    s = the bank's decay rates
    rule = "mid" matches the bank cell nearest the geometric middle tau*, and "mean" matches the average width of
        all the cells

    It finds the sigma of the fixed-width control, matched to the bank's width (measure.width) after one isolated
    reward.

    returns sigma.

    """
    # long enough for the slowest cell's far flank
    f = np.zeros(int(10 * k / s.min()))
    f[0] = 1
    R, tau = post(past(f, s), s, k)  # R has shape (steps, cells)
    widths = []
    for cell_response in R.T:
        _, width = measure.width(cell_response)
        widths.append(width)
    widths = np.array(widths)
    if rule == "mid":
        log_tau = np.log(tau)
        middle_cell = np.argmin(np.abs(log_tau - log_tau.mean()))
        return widths[middle_cell] / FWHM
    assert rule == "mean"
    return widths.mean() / FWHM
