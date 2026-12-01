# exp1: can we even measure widening on real mouse paths?

Mice spend far more time near the reward than far from it, so far tuning curves are built from little data, and
that alone could make cells look wider or hide real widening. So before touching real neurons, we built fake cells
with known widths, ran them along the paths that the mice actually walked, and measured them the way we would
measure real ones.

## pre-registration

This was written before any fake-spike result was looked at, and the original wording is in `LOG.md` at commit
`3f5b3bd` (the rules) and `c703a7d` (the numbers filled in), so what follows is the short version.

**prediction.** In both directions (moves since the last reward and moves until the next reward), widening cells
will grow wider from near to far more than fixed-width cells do.

**fake cells.** Both groups have the same 95 cells, with preferred lags from 2 to 30 moves, packed more densely at
short lags (`bank.rates`, 80 per decade).
- The widening cells are the bank with the post readout, at k = 4.
- The fixed-width cells (the control) are gaussians with one width, matched to the widening cell in the middle of
  the range, which is 9.3 moves (sigma = 3.94).
- No cell responds at lag 0, where the past sums every earlier reward and the future only sees this trial's
  reward (see Decision 6).
- Spikes are poisson per step-visit, with a 1 Hz background and a 10 Hz peak after one isolated reward, and each
  control cell is scaled so that its mean rate matches that of its bank partner.

**data.** The data is the ephys mice on maze_1 and maze_2, in dev sessions only, with all valid trials (see
Decisions 7, 8), where one move is one tower-to-tower step.

**measuring a cell.**
1. The rate at a lag is the spikes / the time spent there, on navigation frames only, with whole-move lags and no
   smoothing.
2. Each session's trials are split into two random halves, where the preferred lag comes from half A and the
   width comes from half B, and this is repeated over 5 splits x 3 spike draws.
3. The background is the 10th percentile of the half B curve.
4. The width is the full width at half height, taken at the first crossing on each side, and if a side hits a lag
   with less than 2 s of data first, the cell is unmeasurable, and the fraction of those cells is reported.
5. Only the lags that every mouse reaches in at least 50 trials, in both directions, are compared, which turned
   out to be all of 2-30, where near is 2 to 7.7 and far is 7.7 to 30 (split at the middle on a log scale).
6. The main number, per mouse and direction, is (far median width - near median width) for the widening cells,
   minus the same for the fixed-width cells.

**deviation.** Day-1 sessions with 4-6 trials can give a half with less than 2 s at every lag, so those cells get
no preferred lag and are left out, and this rule was added after the crash, before any full-run result existed
(`2f74807`).

## result

As built in, the widening cells widen 12.4 moves more than the controls, and on the real paths we get back:

| | mean ± sd over 6 mice | mice above 0 |
|---|---|---|
| future | 7.0 ± 0.3 | 6 / 6 |
| past | 4.6 ± 0.5 | 6 / 6 |

So the measurement tells the two groups apart in both directions and in every mouse, and it underestimates
widening but never invents it. Far cells are measurable 53-62% of the time for the bank and 60-79% of the time for
the control.

![main](runs/main/fig_primary.png)
![width vs lag](runs/main/fig_width_vs_lag.png)

## follow-ups (exploratory, not pre-registered)

- **past clamped to trial start** (one pulse at the trial's first step): the past goes up to 6.5, which is about
  as clean as the future, so the weaker past comes from cells that also respond to the rewards before the last one.
- **fewer cells**: when keeping only 5, 10 or 20 random cells per session, every pick still comes out above 0.
- **sensitivity** (3 splits x 2 draws each): the future separates in every setting, while the continuous past only
  fails at k = 1, where one mouse dips to -0.4, and recovery goes up with k, while a 2 Hz peak costs about 1 move.

![across mice](runs/summary/fig_across_mice.png)
![sensitivity](runs/summary/fig_sensitivity.png)

## files

- `isolated.py` builds the ground truth from one isolated reward, and it writes `runs/isolated/`.
- `recover.py` is the main script, where running it with no arguments gives `runs/main/` and running it with `k=2`
  gives `runs/k=2/`.
- `sweeps.sh` runs every sensitivity setting.
- `summary.py` does the follow-ups, and it writes `runs/summary/`.

Every run folder has `meta.json` (the commit, the time and the settings) and `diff.patch`, while `cells.pkl` is too
big for git, so you rerun to get it. The run folders used to be named by timestamp and were renamed on 2026-11-29,
but the time a run was made is still in its `meta.json`.

To reproduce, commit first and then run:

    pixi run python experiments/exp1/isolated.py
    pixi run python experiments/exp1/recover.py
    pixi run python experiments/exp1/recover.py past=clamped
    bash experiments/exp1/sweeps.sh
    pixi run python experiments/exp1/summary.py
