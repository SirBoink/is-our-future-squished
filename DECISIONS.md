# Decisions

Numbered and dated. Old entries are never edited. To change one, add a new entry
("Supersedes D2"); the only edit allowed on the old entry is the line "Superseded by Dn".

## D1 (2026-11-23) Lockbox: rooms maze
- All rooms_maze sessions, all 6 ephys mice, including the rooms maze layout.
- Sealed until the model and analyses are frozen (D5), then opened once.
- Reason:  Test 8 (do rooms emerge?) needs the rooms maze unseen. Simulating on its layout
during development would tune the model toward it. The split is by maze, not by mouse,
so every mouse appears on both sides (only 6 mice; the mouse is the unit of inference).

## D2 (2026-11-23) Lockbox: all opto stim days
- Both groups (opsin and control), light-on and light-off trials.
- Reason:  light-off trials on stim days are the Test 7 baseline and may carry after-effects
of the previous light-on trial.

## D3 (2026-11-23) The rooms lockbox also covers the neural Tests 2, 4, 5, 9, 10

## D4 (2026-11-23) Splits inside development
- CV folds grouped by trial, never random time bins.
- Held-out goals = Doohan's predefined goal subsets.
- Held-out days for Test 6 = the last 2 days on each maze.
- Test 0 thresholds are set on simulated agents on mazes 1 and 2 only.
- Reason:  none of these involve my own choice of what to hold out, and neighbouring time
bins share information.

## D5 (2026-11-23) Freeze protocol
- Before the lockbox is opened: write FREEZE.md (model, analyses, thresholds), tag the
commit, and email it to those concerned. Then run the lockbox once.

## D6 (2026-11-25) Trial boundaries for the banks
- Past bank: continuous over the whole session (navigation, reward consumption,
ITI, across trials).
- Future bank (hindsight): cut at `time.reward` (goal poke). Nothing after reward
enters a trial's future.
- Analysis samples: navigation phase only (`trial_phase == "navigation"`, cue to reward).
- Sensitivity check, Test 1/H2 only: future bank run across trials. Never for neural tests.
- Neural tests using the hindsight bank include shortest-path distance-to-goal as a
competing regressor.
- Reason:  the mouse knows its own past. The next goal is random and only cued at trial
start (Doohan l.89-94), so a future running past reward holds a route the mouse could
not know. Cutting makes far-lag activity fade near the goal, mimicking future path
distance, which is indistinguishable from shortest-path distance in mFC (Fig S8a);
the competing regressor absorbs this. ERC is a distinct neural event (Fig S4c-f).

## D7 (2026-11-25) Trial inclusion
- All trials enter discovery and neural analyses. No efficiency filter.
- Efficiency = excess steps, computed as in Doohan's performance_metrics.py. Used as a
covariate and to stratify results.
- Robustness check: excess steps == 0 only.
- Reason:  on maze_1, 18% of trials are optimal on day 1 vs ~45% on days 12-13, so a filter
drops early days and confounds learning. Habit is the largest strategy weight on
mazes 1-2 even in experts (Fig S1h); a filter removes the reuse H2 looks for.
- The expert definition (Open) is fixed together with this.

## D8 (2026-11-25) Data definitions
- Steps = tower-to-tower moves from `frames.trajectories` `maze_position.simple`
(bridges removed, repeats collapsed). Not `<tower>_in` events: those are reward-port pokes.
- Phase boundaries from `frames.trialInfo.trial_phase` / `time.end_reward_consumption`.
Never `time.ITI_start` (controller timer; precedes ERC in 26% of ephys trials).
- `trials.errors` is not used as an efficiency measure: it counts wrong reward-port
pokes, and is defined differently in ephys (distinct ports) and opto (poke bouts).
- Trials with reward < cue or ERC < reward are dropped (2 ephys, 11 opto dev trials).
- Reason:  verified against Doohan's preprocessing code and task files on the drive.

## Open (must be decided before the first neural result)
- Expert definition (7 vs 8 days)
- Unit inclusion criteria
- Brain region