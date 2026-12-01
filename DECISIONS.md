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
Superseded by D9 (past bank line only)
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

## D9 (2026-11-30) Past bank clamped at trial start (supersedes D6, past bank line only)
- Past bank: reset to zero at each trial's cue, so it starts from the trial's start tower and
only holds this trial's moves. The rest of D6 still holds.
- Continuous past (D6's old rule) is a later variant, not the default.
- exp1 stays as it was run. Its past=clamped run already used this rule.
- Reason:  the test 0 agents (`src/iofs/agents.py`) only produce cue-to-reward routes, with no
reward consumption or ITI movement. With a clamped past, agents and mice give the model the
same kind of input, so test 0 thresholds carry over to the mice. It also starts the model
simple, one trial at a time.

## D10 (2026-11-30) Model input
- Current observation per step is one flat vector of 54: tower one-hot (49) + heading
one-hot (4) + reward (1).
- Reward = 1 on the step the reward is delivered, 0 otherwise.
- The current observation goes straight into the learner, next to the bank readouts.
- Reason:  the post readout is 0 at lag 0, so without the direct input the learner would never
see the present.

## D11 (2026-11-30) Controls for the bank readout
- Exact-lag cells (delay line: each cell holds the input from exactly j moves ago or ahead) and
fixed-width cells are the controls.
- Each control goes through the same normalisation and the same learner as the bank, on the same
set of preferred lags.
- Reason:  the claim is that compressed, widening cells help find segments. That only means
something if the same pipeline on exact or fixed-width lags does worse.

## D12 (2026-11-30) Normalisation of the learner input
- Every cell is z-scored, with mean and sd fit on training trials only.
- Then each moment x(t) is scaled to unit length.
- Same rule for the bank and every control.
- Reason:  raw cells let near lags dominate (~15x energy at k = 4), peak-normalised cells let far
lags dominate (~15x), z-scoring makes every lag count equally. Unit length makes every moment
count equally, so the winner is picked by pattern and near-reward moments (future emptying) aren't
ignored. Fitting on training trials keeps held-out data out of the input.

## D13 (2026-11-30) Levels
- A level is one competitive Hebbian layer. Train it until it stops changing, freeze it, run it
over all steps, then feed its hidden activity back as new features (own banks, own readout) for
the next level.
- No live recurrence while a level is learning.
- Aim for 2 levels. Go to 3 only if level 2 still looks like tiles (one unit per position inside a
segment). Stop when a new level just copies the one below.
- Reason:  a live loop gives a moving target, and a unit that wins makes "it just fired" part of
its next input, so it keeps winning. Fixing the stopping rule now keeps the number of levels from
being picked by the result.

## D14 (2026-11-30) Test 0 agents
- Both agents run on the real maze_1 / maze_2 graphs with real dev sessions' start and goal
towers (`src/iofs/agents.py`).
- Agent A, no segments: a shortest route every trial, ties between equally good moves broken at
random.
- Agent B, segments: a library of one-way segments cut from shortest routes of the session's own
trials. A segment that fits (doesn't pass the goal, stays within shortest + slack) is run whole
with no replanning inside, otherwise one shortest-route step (glue). Each move is labelled with
its segment or glue.
- Pass: the learner recovers B's library and finds nothing beyond maze geometry in A.
- Reason:  whether mice use segments is the question, so their data can't validate the method.
A and B have known answers. Segments are cut from the session's own trials because random maze
paths almost never lie on the way to a real goal (B used them on 0% of moves).

## D15 (2026-12-01) Cell budget
- The bank is computed on the dense rates from `bank.rates()`, then 10 log-spaced cells are kept
per feature (tau* 2 to 30), for every k (`features.make_grid`).
- The controls use the same 10 lags. Exact-lag cells use them rounded to whole moves
(2, 3, 4, 5, 7, 9, 12, 16, 22, 30).
- Robustness check: 5 and 20 cells, reported, never used to re-pick.
- Reason:  80 rates per decade (95 cells per feature) is only there for post()'s accuracy and
gives ~10k redundant dims. Spacing cells by their width (neighbours crossing at half height)
leaves only 3 cells at k = 4, because a cell is wider than its own tau*, and exact lags on 3
cells would lose by construction. With an equal budget, exact lags leave gaps at far lags and
compressed cells don't, which is the comparison the claim is about.

## D16 (2026-12-01) Dead units in the learner
- Units start on K different random input moments.
- A unit that wins no moment in a pass is restarted on the moments that fit their own winner
worst (lowest cosine). No conscience penalty for now. It can be compared later.
- Reason:  this is the default empty-cluster fix in MATLAB's and scikit-learn's k-means, and it
has no settings. DeSieno's conscience (1988) pushes every unit toward winning 1/K of the time,
which bends moment types that aren't equally common (glue was ~75% of agent B's moves), and it
adds two settings to tune. It only touches dead units, so the learning rule itself stays local
Hebbian. On agent data no unit was left dead at K = 10, 30, 100.

## D17 (2026-12-01) Test 0 score
- Each of agent B's steps is labelled by the move that brought the mouse there: its segment, or
glue (`score.step_labels`).
- On steps inside segments: AMI (Vinh, Epps & Bailey 2010), homogeneity and completeness
(Rosenberg & Hirschberg 2007). On all steps: homogeneity for inside vs glue (`score.score`).
- Baselines: the same learner on the present only (geometry), the exact-lag and fixed-width
controls (D11), and shuffled units for the chance floor (`score.shuffled`).
- Kinds are compared at the same K and the same seeds.
- What counts as "clearly above" is set on agents only, before any mouse data (D4).
- Reason:  AMI is the standard chance-corrected way to score a clustering against known labels.
Homogeneity and completeness tell apart a level that tiles segments (one unit per position)
from one that holds whole segments. Glue moves are all sorts of moves, so glue is only scored
as inside vs outside, not for which. Towers alone already say a lot about segments, so the
present-only learner is the baseline that matters.

## Open (must be decided before the first neural result)
- Expert definition (7 vs 8 days)
- Unit inclusion criteria
- Brain region
- A score for agent A without labels (does the learner find segment-like structure where there
is none). Needed for the D14 pass rule.