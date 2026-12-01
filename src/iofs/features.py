"""
builds what the learner sees at every step of a trial (see Decisions 10, 11).

A trial is a route, which is the list of towers from the cue step to the reward step, from a real mouse or from a
test 0 agent, and it becomes one observation per step (tower, heading and reward), where every observed feature is
read out by a past bank and a future bank that only see this one trial (see Decisions 6, 9).

The input at one step is [observation, past readout, future readout], flattened, and the readout can be the bank
(with the post readout) or one of the two controls (exact lags or fixed width), all on the same budget of cells.

"""
import numpy as np

from iofs import bank

# "A1" ... "G7", the 7 x 7 grid of towers
TOWERS = [letter + str(number) for letter in "ABCDEFG" for number in range(1, 8)]
# a step written as (change in letter, change in number)
HEADINGS = [(1, 0), (-1, 0), (0, 1), (0, -1)]
N_OBSERVED = len(TOWERS) + len(HEADINGS) + 1  # 49 + 4 + 1 = 54


def observation(route):
    """
    route = the towers of one trial, with the cue step first and the reward step last, like ["C2", "C3", "D3"]

    The heading is the step that brought the mouse to this tower, and the first step has no heading (all zeros),
    because the trial starts there (see Decision 9).

    It turns a route into one observation per step, made of the tower one-hot, the heading one-hot and the reward,
    which is 1 on the last step.

    returns an array shaped (steps, 54).

    """
    obs = np.zeros((len(route), N_OBSERVED))  # shape (steps, 54)
    for step, tower in enumerate(route):
        obs[step, TOWERS.index(tower)] = 1
        if step > 0:
            previous = route[step - 1]
            direction = (ord(tower[0]) - ord(previous[0]), int(tower[1:]) - int(previous[1:]))
            obs[step, len(TOWERS) + HEADINGS.index(direction)] = 1
    # the reward is delivered on the last step
    obs[-1, -1] = 1
    return obs


def make_grid(k, n_cells=10):
    """
    k = the bank's sharpness
    n_cells = the cell budget, which is the same for the bank and both controls

    The bank is computed on the dense rates from bank.rates(), because post() needs them to be accurate, and then
    n_cells log-spaced cells are kept. Neighbouring kept cells still overlap a lot, because at k = 4 a cell is wider
    than its own tau*, so cells only cross at half height when they are about 3x apart.

    It sets up the cells that every trial shares.

    returns a dict with k, s (the dense rates), keep (the indices of the kept bank cells), tau (their preferred
    lags), exact_lags (lag 1 plus tau rounded to whole steps, with repeats removed, see Decision 18) and sigma (the
    fixed-width control's width, matched to the bank's middle cell).

    """
    s = bank.rates(k)
    # the preferred lags that post() returns, one per dense cell
    tau_dense = (k / s)[k:-k]
    wanted = np.geomspace(tau_dense.min(), tau_dense.max(), n_cells)
    keep = []
    for lag in wanted:
        keep.append(int(np.argmin(np.abs(np.log(tau_dense) - np.log(lag)))))
    keep = np.array(keep)
    tau = tau_dense[keep]
    return {
        "k": k,
        "s": s,
        "keep": keep,
        "tau": tau,
        # lag 1 is added too, because the tau* = 2 bank cell sees it at 46% of its peak
        "exact_lags": np.unique(np.concatenate([[1], np.round(tau)])),
        "sigma": bank.control_sigma(k, s, rule="mid"),
    }


def readouts(f, grid, kind):
    """
    f = one trial's features per step, shaped (steps, features)
    grid = from make_grid()
    kind = "bank", "exact" or "fixed"

    Exact cells are fixed-width cells with a tiny width at whole-step lags, so each one holds the input from
    exactly that many steps ago (or ahead) and nothing else.

    It reads out the past and the future of every feature.

    returns (past, future), each shaped (steps, features, cells).

    """
    if kind == "bank":
        past, _ = bank.post(bank.past(f, grid["s"]), grid["s"], grid["k"])
        future, _ = bank.post(bank.future(f, grid["s"]), grid["s"], grid["k"])
        # only the chosen cells are kept, on the last axis, giving shape (steps, features, n_cells)
        return past[:, :, grid["keep"]], future[:, :, grid["keep"]]
    if kind == "exact":
        # e^(-0.5^2 / (2 tiny^2)) is 0, so only the exact lag counts
        tiny = 1e-3
        return bank.fixed_past(f, grid["exact_lags"], tiny), bank.fixed_future(f, grid["exact_lags"], tiny)
    assert kind == "fixed"
    return bank.fixed_past(f, grid["tau"], grid["sigma"]), bank.fixed_future(f, grid["tau"], grid["sigma"])


def trial_input(f, grid, kind):
    """
    f and grid are the same as in readouts().
    kind = "bank", "exact", "fixed", or "present" for the present only, with no past or future, which is the
        geometry baseline of the score (see Decision 17)

    The present goes in directly, because every readout is 0 at lag 0 (see Decision 10).

    It puts together the learner's input for one trial.

    returns an array shaped (steps, features + 2 x features x cells), or (steps, features) for "present".

    """
    if kind == "present":
        return f
    past, future = readouts(f, grid, kind)
    steps = len(f)
    return np.concatenate([f, past.reshape(steps, -1), future.reshape(steps, -1)], axis=1)
