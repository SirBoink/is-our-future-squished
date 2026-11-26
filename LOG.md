# Log

Each entry: Did / Found / Next.

## 2026-11-23
- Did: repo setup (git, pixi env, package `squish`), README, DECISIONS D1–D5.
- Found: light-on is ~25% of trials inside stim days, not separate sessions. m3 maze_1 day 3 has no data.
- Next: `src/squish/data.py` with the lockbox guard.

## 2026-11-25

- Did: finished setup. wrote checks, runner and data loader files.
- Found: N/A
- Next: getting started with building the model 

## 2026-11-26

- Did: built the past bank, the hindsight future bank, the fixed-width control cells, the frames-to-moves
  conversion (`steps.py`) and the width measurement (`measure.py`), each with checks. Ran the
  isolated-reward check (`experiments/exp1_isolated.py`, output in results/exp1/2026-11-26_104746_isolated/).
- Found:
  - Trial length over 8,797 dev trials: median 10 moves, 95% of trials are 31 moves or shorter, longest 266.
    Long trials have many frames, so 15% of navigation frames are more than 30 moves from reward.
  - In 223 trials (2.5%) navigation starts a little after the goal light, because the mouse was still at the
    previous reward port (Doohan's phase labels put those frames in reward consumption).
  - The model's readout (Post inversion, done with finite differences) matches the exact formula within 3%
    for sharpness k up to 8. At k = 12 it breaks down (numerical error), so 8 is the limit.
  - Isolated-reward check (k = 4): the model's cells get wider in proportion to their favourite distance, as
    designed. The fixed-width cells are all 9.3 moves wide, except those whose favourite distance is
    below about 6 moves: they need to fire at distances below 0, which don't exist, so part of their field is
    missing and they measure narrower. So even the fixed-width group widens a bit from near to far.
- Next: count how much data each mouse has at each distance (past and future), fill in the four open numbers
  below, decide how fake spikes are generated, then measure recovered widths and make the figure.

### Experiment 1 (pre-registered)

**The question.** Before measuring whether mFC tuning widens with distance from reward, check whether the
measurement itself can tell widening cells from fixed-width cells on the paths the mice actually walked.
The mice spend much more time near reward than far from it, so far-distance tuning curves are built from
little data and could look wider, or be impossible to measure, for reasons unrelated to the cells.

**Prediction.** In both directions (moves since the last reward, moves until the next reward), the measured
widths of the widening cells will grow more from near to far distances than the measured widths of the
fixed-width cells.

**Our 'fake' cells.**
- Widening cells: the model's bank with the Post readout, sharpness k = 4 (a cell that likes 10 moves
  responds at least half as strongly as its peak from about 5 to 17 moves). k = 1, 2, 8 are run as extras only.
- Fixed-width cells (control): bell-shaped (Gaussian) tuning, the same width for every cell. The width is
  matched to the widening cell in the middle of the range (favourite distance about 8 moves), which gives 9.3 moves
  (sigma = 3.94). Matching the average width of all widening cells (12.5 moves) is run as an extra only.
- Both groups have the same 95 cells, with favourite distances from 2 to 30 moves, packed more densely at
  short distances (`bank.rates`, 80 per decade).
- No cell responds at 0 moves: the model's maths gives zero there, and the reward move mixes frames from just
  before and just after the poke.
- Past: every earlier reward adds to the response, not only the most recent one. Future: only this trial's
  reward, and nothing after it (D6).

**The data.** Ephys mice, maze_1 and maze_2 (development sessions only), all valid trials (D7, D8). A move is
one tower-to-tower step from `steps.session_steps`.

**How each cell is measured.** The same rules apply to every group, and they are also run on the noise-free
firing rates as a baseline.
1. Firing rate at a distance = spikes while the mouse was at that distance / time spent there. Only frames
   where the mouse is heading to the goal (navigation phase, D6). Distances are whole moves.
2. No smoothing, because smoothing makes narrow fields look wider.
3. The trials of each session are randomly split into two halves. Each cell's favourite distance (peak) comes
   from the first half; its width is measured on the second half. Repeated over R random splits and D sets
   of random spikes.
4. Background level (baseline) = the 10th percentile of the cell's second-half curve, over distances with
   enough data. It comes from the data, not the true simulated value, because real neurons won't
   tell us theirs.
5. Width = full width at half height. Start at the favourite distance and walk outward on each side; the edge is the
   first point where firing drops below halfway between the firing at the favourite distance and the background
   (first crossing, linearly interpolated between the two neighbouring moves). Later bounces back above halfway
   are ignored, so noise can only make a field look narrower, not wider. The firing at the favourite distance
   comes from the second-half curve, at the distance found on the first half. If it is not above background, the
   width is unmeasurable.
6. Distances with less than X seconds of data in that half are marked as missing. If a side reaches a missing
   distance (or the end of the curve) before firing drops below halfway, the width is recorded as unmeasurable.
   The fraction of unmeasurable cells is reported for every group.
7. Only distances where every mouse has at least N trials, in both directions, are compared. They are split
   at their middle (on a log scale) into a near half and a far half.
8. Main result, for each mouse and each direction: (median width of far cells − median width of near cells) for
   the widening cells, minus the same for the fixed-width cells, with its spread across splits and spike sets.
   Each mouse is reported separately, since the six mice are the real sample size.
9. X, N, R and D are set tomorrow from how much data there is and how long things take to run, before
   any fake-spike results are looked at. How the fake spikes are generated is also decided before that run.

**Filled in from coverage and runtime (before the full run).**
- N = 50 trials per mouse. Every mouse reaches lag 30 in >= 73 trials in both directions, so the comparison
  range is the whole cell range, 2-30 moves. Near = preferred lag 2 to 7.7, far = 7.7 to 30.
- X = 2 s of navigation time per lag, per half of a session's trials.
- R = 5 random splits, D = 3 spike draws per split (about 5 min).
- Fake spikes: background 1 Hz for every cell. A widening cell fires 1 + 10 Hz at its favourite distance after one
  isolated reward. Each fixed-width cell is scaled so its average rate over the session equals that of the
  widening cell with the same favourite distance. Spike counts are Poisson, per step-visit (same as per frame).
  Cells are simulated and measured per session, since real neurons are recorded per session.
- A pilot (1 split, 2 draws) was run in a sandbox before this commit. Changed after it: splits/draws (runtime),
  the measurable fraction now counts spike runs only, one wiring check added, legend position.
- Found during the full run: day-1 sessions with 4-6 trials can produce a random half with < X s at every lag.
  Those cells get no preferred lag and are left out of near/far (count printed by the script). Rule added after
  the crash, before any full-run results existed.

### Experiment 1, follow-ups (exploratory, added after the main result; not pre-registered)
- Across mice: main result with each mouse as one data point (mean, SD, mice above 0, future minus past).
- Realistic cell counts: main number recomputed from the main run keeping 5, 10 or 20 random cells per session
  (real dev sessions: median 46 single units, all regions), 50 random picks each.
- Past clamped to the trial start (`past=clamped`): one pulse at the trial's first step, earlier rewards ignored,
  lag = moves since trial start. Tests whether the weaker past result comes from responses to earlier rewards.
- Sensitivity (3 splits x 2 draws each): k = 1, 2, 8; width rule "mean" for every k; firing rates peak 2/5/20 Hz,
  background 5 Hz, and background 0.5 Hz with peak 2 Hz (real single units: median 2.8 Hz, 80% within 0.4-11 Hz).
- The main setting is rerun once with the refactored script (adds truth.json); it must reproduce primary.csv of
  results/exp1/2026-11-26_113623_recover exactly.
