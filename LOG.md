# log

what i did, what i found, what's next. experiment details live in each `experiments/expN/README.md`.

## 2026-11-23
- did: repo setup (git, pixi env, package `squish`), README, DECISIONS D1–D5.
- found: light-on is ~25% of trials inside stim days, not separate sessions. m3 maze_1 day 3 has no data.
- next: `data.py` with the lockbox guard.

## 2026-11-25
- did: finished setup. wrote the checks, the runner and the data loader.
- next: start building the model.

## 2026-11-26
- did: built the past bank, the hindsight future bank, the fixed-width controls, frames to moves (`steps.py`) and
  the width measurement (`measure.py`), each with checks. pre-registered and ran exp1, plus follow-ups.
- found:
  - over 8,797 dev trials the median trial is 10 moves, 95% are 31 moves or shorter, and the longest is 266.
    long trials have a lot of frames, so 15% of navigation frames are more than 30 moves from reward.
  - in 223 trials (2.5%) navigation starts a little after the goal light, because the mouse was still at the
    previous reward port (doohan's phase labels put those frames in reward consumption).
  - the post readout matches the exact formula within 3% up to k = 8. it breaks down at k = 12, so 8 is the limit.
  - fixed-width cells with a preferred lag below about 6 moves lose part of their field to lag 0, so they measure
    narrower. that means even the control widens a bit from near to far.
  - exp1: the measurement tells widening from fixed-width cells in both directions, in all 6 mice. see `experiments/exp1/README.md`.
- next: test 2 on real mFC neurons. the open decisions (unit criteria, region, expert) have to be fixed first.

## 2026-11-29
- did: renamed the project to iofs (is our future squished?). put each experiment in its own folder with its
  code, runs and readme. runs are named by setting now, not by time, and they're tracked in git.

## 2026-12-01
- did: built the test 0 agents (`agents.py`) and the base model: observations and readouts (`features.py`), the
  normalisation and the competitive learner (`learner.py`), stacked levels with onset/offset feedback
  (`levels.py`), and the test 0 score (`score.py`), each with checks. decisions D9 to D17.
- found:
  - random library segments almost never lie on the way to a real goal (B used them on 0% of moves), so
    segments are cut from the session's own trials. B's share of moves inside segments goes 12, 21, 35, 52% for
    5, 10, 20, 40 segments.
  - spacing cells by their width leaves only 3 cells at k = 4, so it's a budget of 10 cells instead (D15).
  - first look (one maze_1 session, 58 trials x 5, K = 30, 3 seeds, nothing tuned): AMI on agent B is ~0.48 for
    the present only, ~0.49 for exact lags, ~0.73 for fixed width, ~0.70 for the bank. not a result yet.
- next: a no-labels score for agent A, then the settings in order (cells, learner, feedback, B's settings).
