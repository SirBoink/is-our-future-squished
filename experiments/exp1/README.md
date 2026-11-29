# exp1: can we even measure widening on real mouse paths?

mice spend way more time near reward than far from it, so far tuning curves are built from little data. that alone
could make cells look wider, or hide real widening. so before touching real neurons, we built fake cells with known
widths, ran them along the paths the mice actually walked, and measured them the way we'd measure real ones.

## pre-registration

written before any fake-spike result was looked at. the original wording is in `LOG.md` at commit `3f5b3bd`
(rules) and `c703a7d` (numbers filled in). this is the short version.

**prediction.** in both directions (moves since the last reward, moves until the next reward), widening cells will
grow wider from near to far more than fixed-width cells do.

**fake cells.** both groups have the same 95 cells, with preferred lags from 2 to 30 moves, packed denser at short
lags (`bank.rates`, 80 per decade).
- widening cells: the bank with the post readout, k = 4.
- fixed-width cells (control): gaussians with one width, matched to the widening cell in the middle of the range,
  which is 9.3 moves (sigma = 3.94).
- no cell responds at lag 0. the past sums every earlier reward, and the future only sees this trial's reward (D6).
- spikes are poisson per step-visit, with a 1 Hz background and a 10 Hz peak after one isolated reward. each control
  cell is scaled so its mean rate matches its bank partner's.

**data.** the ephys mice on maze_1 and maze_2, dev sessions only, all valid trials (D7, D8). one move is one
tower-to-tower step.

**measuring a cell.**
1. the rate at a lag is spikes / time spent there, on navigation frames only, with whole-move lags and no smoothing.
2. each session's trials are split into two random halves. the preferred lag comes from half A and the width
   from half B. this is repeated over 5 splits x 3 spike draws.
3. the background is the 10th percentile of the half B curve.
4. the width is the full width at half height, taken at the first crossing on each side. if a side hits a lag
   with less than 2 s of data first, the cell is unmeasurable, and the fraction of those is reported.
5. only lags every mouse reaches in >= 50 trials, in both directions, are compared. that turned out to be all of
   2-30. near is 2 to 7.7 and far is 7.7 to 30 (split at the middle on a log scale).
6. the main number, per mouse and direction: (far median width - near median width) for widening cells, minus the
   same for the fixed-width cells.

**deviation.** day-1 sessions with 4-6 trials can give a half with < 2 s at every lag. those cells get no preferred
lag and are left out. this rule was added after the crash, before any full-run result existed (`2f74807`).

## result

built in, the widening cells widen 12.4 moves more than the controls. on the real paths we get back:

| | mean ± sd over 6 mice | mice above 0 |
|---|---|---|
| future | 7.0 ± 0.3 | 6 / 6 |
| past | 4.6 ± 0.5 | 6 / 6 |

so the measurement tells the two groups apart in both directions, in every mouse. it underestimates widening, it
doesn't invent it. far cells are measurable 53-62% of the time for the bank and 60-79% for the control.

![main](runs/main/fig_primary.png)
![width vs lag](runs/main/fig_width_vs_lag.png)

## follow-ups (exploratory, not pre-registered)

- **past clamped to trial start** (one pulse at the trial's first step): the past goes up to 6.5, about as clean as
  the future. so the weaker past comes from cells also responding to the rewards before the last one.
- **fewer cells.** keeping only 5, 10 or 20 random cells per session, every pick still comes out above 0.
- **sensitivity** (3 splits x 2 draws each). the future separates in every setting. the continuous past only fails
  at k = 1, where one mouse dips to -0.4. recovery goes up with k, and a 2 Hz peak costs about 1 move.

![across mice](runs/summary/fig_across_mice.png)
![sensitivity](runs/summary/fig_sensitivity.png)

## files

- `isolated.py` is the ground truth from one isolated reward, and writes `runs/isolated/`.
- `recover.py` is the main thing. no arguments gives `runs/main/`, and `k=2` gives `runs/k=2/`.
- `sweeps.sh` runs every sensitivity setting.
- `summary.py` does the follow-ups, and writes `runs/summary/`.

every run folder has `meta.json` (commit, time, settings) and `diff.patch`. `cells.pkl` is too big for git, so
rerun to get it. the run folders used to be named by timestamp and were renamed on 2026-11-29. the time a run was
made is still in its `meta.json`.

to reproduce, commit first and then run:

    pixi run python experiments/exp1/isolated.py
    pixi run python experiments/exp1/recover.py
    pixi run python experiments/exp1/recover.py past=clamped
    bash experiments/exp1/sweeps.sh
    pixi run python experiments/exp1/summary.py
