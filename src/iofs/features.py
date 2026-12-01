"""
builds what the learner sees at every step of a trial (D10, D11).

a trial is a route, the list of towers from the cue step to the reward step, from a real mouse or a test 0 agent.
it becomes one observation per step (tower, heading, reward), and every observed feature is read out by a past and
a future bank. both banks only see this trial (D6, D9).

the input at one step is [observation, past readout, future readout], flattened. the readout can be the bank
(post) or one of the two controls (exact lags, fixed width), all on the same budget of cells.

"""
import numpy as np

from iofs import bank

TOWERS = [letter + str(number) for letter in "ABCDEFG" for number in range(1, 8)]  # "A1" ... "G7", the 7 x 7 grid
HEADINGS = [(1, 0), (-1, 0), (0, 1), (0, -1)]  # a move as (change in letter, change in number)
N_OBSERVED = len(TOWERS) + len(HEADINGS) + 1  # 49 + 4 + 1 = 54


def observation(route):
    """
    route = the towers of one trial, cue step first and reward step last, like ["C2", "C3", "D3"]

    heading is the move that brought the mouse to this tower. the first step has none (all zeros), because the
    trial starts there (D9).

    turns a route into one observation per step: tower one-hot, heading one-hot, reward (1 on the last step).

    returns an array shaped (steps, 54).

    """
    obs = np.zeros((len(route), N_OBSERVED))  # shape (steps, 54)
    for step, tower in enumerate(route):
        obs[step, TOWERS.index(tower)] = 1
        if step > 0:
            previous = route[step - 1]
            move = (ord(tower[0]) - ord(previous[0]), int(tower[1:]) - int(previous[1:]))
            obs[step, len(TOWERS) + HEADINGS.index(move)] = 1
    obs[-1, -1] = 1  # the reward is delivered on the last step
    return obs


def make_grid(k, n_cells=10):
    """
    k = the bank's sharpness
    n_cells = the cell budget, the same for the bank and both controls

    the bank is computed on the dense rates from bank.rates() (post() needs them to be accurate), and then
    n_cells log-spaced cells are kept. neighbouring kept cells still overlap a lot: at k = 4 a cell is wider than
    its own tau*, so cells only cross at half height when they are ~3x apart.

    sets up the cells shared by every trial.

    returns a dict with s (dense rates), keep (indices of the kept bank cells), tau (their preferred lags),
    exact_lags (tau rounded to whole moves, repeats removed) and sigma (the fixed-width control's width, matched
    to the bank's middle cell).

    """
    s = bank.rates(k)
    tau_dense = (k / s)[k:-k]  # the preferred lags post() returns, one per dense cell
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
        "exact_lags": np.unique(np.round(tau)),
        "sigma": bank.control_sigma(k, s, rule="mid"),
    }


def readouts(f, grid, kind):
    """
    f = one trial's features per step, shaped (steps, features)
    grid = from make_grid()
    kind = "bank", "exact" or "fixed"

    exact cells are fixed-width cells with a tiny width at whole-move lags, so each holds the input from exactly
    that many moves ago (or ahead) and nothing else.

    reads out the past and the future of every feature.

    returns (past, future), each shaped (steps, features, cells).

    """
    if kind == "bank":
        past, _ = bank.post(bank.past(f, grid["s"]), grid["s"], grid["k"])
        future, _ = bank.post(bank.future(f, grid["s"]), grid["s"], grid["k"])
        return past[..., grid["keep"]], future[..., grid["keep"]]
    if kind == "exact":
        tiny = 1e-3  # e^(-0.5^2 / (2 tiny^2)) is 0, so only the exact lag counts
        return bank.fixed_past(f, grid["exact_lags"], tiny), bank.fixed_future(f, grid["exact_lags"], tiny)
    assert kind == "fixed"
    return bank.fixed_past(f, grid["tau"], grid["sigma"]), bank.fixed_future(f, grid["tau"], grid["sigma"])


def trial_input(f, grid, kind):
    """
    f and grid are the same as in readouts().
    kind = "bank", "exact", "fixed", or "present" for the present only, with no past or future (the geometry
    baseline of the score, D17)

    the present goes in directly, because every readout is 0 at lag 0 (D10).

    puts together the learner's input for one trial.

    returns an array shaped (steps, features + 2 x features x cells), or (steps, features) for "present".

    """
    if kind == "present":
        return f
    past, future = readouts(f, grid, kind)
    steps = len(f)
    return np.concatenate([f, past.reshape(steps, -1), future.reshape(steps, -1)], axis=1)
