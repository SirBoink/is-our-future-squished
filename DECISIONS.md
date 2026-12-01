# Decisions

These are numbered and dated, and once a committed run has used an entry, its content is never changed again. To
change a decision, add a new entry ("Supersedes Decision 2"), where the only edit allowed on the old entry is the
line "Superseded by Decision n", while an entry that no run has used yet can still be reworded. 

Additional Note: On 2026-12-01 the wording of every entry was rewritten once to make it easier to read, without 
changing what any entry decides.

<br>

## D1 · Lockbox: rooms maze
`2026-11-23`

- The lockbox holds all the rooms_maze sessions, from all 6 ephys mice, including the layout of the rooms maze.
- It stays sealed until the model and the analyses are frozen (see Decision 5), and then it is opened once.

**Reason.** Test 8 (do rooms emerge?) needs the rooms maze to be unseen, because simulating on its layout during
development would tune the model towards it. The split is by maze and not by mouse, so every mouse appears on both
sides, because there are only 6 mice and the mouse is the unit of inference.

<br>

## D2 · Lockbox: all opto stim days
`2026-11-23`

- The lockbox also holds all the opto stim days, for both groups (opsin and control), with both their light-on and
  their light-off trials.

**Reason.** The light-off trials on stim days are the Test 7 baseline, and they may carry after-effects of the
light-on trial before them.

<br>

## D3 · The rooms lockbox also covers the neural Tests 2, 4, 5, 9, 10
`2026-11-23`

- The rooms maze sessions are kept out of the neural tests 2, 4, 5, 9 and 10 too, and not only out of Test 8.

<br>

## D4 · Splits inside development
`2026-11-23`

- Cross-validation folds are grouped by trial, and never made of random time bins.
- The held-out goals are doohan's predefined goal subsets.
- The held-out days for Test 6 are the last 2 days on each maze.
- The test 0 thresholds are set on simulated agents on mazes 1 and 2 only.

**Reason.** None of these splits involve my own choice of what to hold out, and neighbouring time bins share
information, so they can't be split at random.

<br>

## D5 · Freeze protocol
`2026-11-23`

- Before the lockbox is opened, I write FREEZE.md (with the model, the analyses and the thresholds), tag the
  commit, and email it to those concerned, and only then is the lockbox run, once.

<br>

## D6 · Trial boundaries for the banks
`2026-11-25` · Superseded by Decision 9 (past bank line only)

- The past bank is continuous over the whole session, through navigation, reward consumption and the ITI, and
  across trials.
- The future bank (hindsight) is cut at `time.reward`, which is the goal poke, so nothing after the reward enters
  a trial's future.
- The analysis samples come from the navigation phase only (`trial_phase == "navigation"`, from cue to reward).
- As a sensitivity check, for Test 1/H2 only, the future bank is also run across trials, but never for the neural
  tests.
- Neural tests that use the hindsight bank include the shortest-path distance to the goal as a competing
  regressor.

**Reason.** The mouse knows its own past, but the next goal is random and only cued at the start of the trial
(doohan l.89-94), so a future that runs past the reward would hold a route that the mouse could not know. Cutting
it makes far-lag activity fade near the goal, which mimics the future path distance, and that is indistinguishable
from the shortest-path distance in mFC (Fig S8a), so the competing regressor absorbs it. ERC is a distinct neural
event (Fig S4c-f).

<br>

## D7 · Trial inclusion
`2026-11-25`

- All trials enter the discovery and neural analyses, with no efficiency filter.
- Efficiency is the number of excess steps, computed as in doohan's performance_metrics.py, and it is used as a
  covariate and to stratify the results.
- As a robustness check, the analyses are also run on trials with 0 excess steps only.
- The expert definition (see Open) is fixed together with this decision.

**Reason.** On maze_1, 18% of trials are optimal on day 1 against about 45% on days 12-13, so a filter would drop
the early days and confound learning. Habit is the largest strategy weight on mazes 1-2 even in experts (Fig S1h),
so a filter would also remove the reuse that H2 looks for.

<br>

## D8 · Data definitions
`2026-11-25`

- Steps are the tower-to-tower moves from `maze_position.simple` in `frames.trajectories`, with the bridges removed
  and repeats collapsed, and they are not the `<tower>_in` events, because those are reward-port pokes.
- The phase boundaries come from `frames.trialInfo.trial_phase` and `time.end_reward_consumption`, and never from
  `time.ITI_start`, which is a controller timer that comes before ERC in 26% of ephys trials.
- `trials.errors` is not used as an efficiency measure, because it counts wrong reward-port pokes, and it is
  defined differently in ephys (distinct ports) and in opto (poke bouts).
- Trials with reward < cue or ERC < reward are dropped, which is 2 ephys and 11 opto dev trials.

**Reason.** All of this was verified against doohan's preprocessing code and the task files on the drive.

<br>

## D9 · Past bank clamped at trial start
`2026-11-30` · Supersedes Decision 6, past bank line only

- The past bank is reset to zero at each trial's cue, so it starts from the trial's start tower and only holds
  this trial's steps, while the rest of Decision 6 still holds.
- The continuous past (Decision 6's old rule) is a later variant, and not the default.
- exp1 stays as it was run, and its past=clamped run already used this rule.

**Reason.** The test 0 agents (`src/iofs/agents.py`) only produce routes from cue to reward, with no reward
consumption and no movement in the ITI, so with a clamped past the agents and the mice give the model the same
kind of input, and the test 0 thresholds carry over to the mice. It also starts the model simple, one trial at a
time.

<br>

## D10 · Model input
`2026-11-30`

- The current observation at every step is one flat vector of 54 numbers, which is the tower one-hot (49), the
  heading one-hot (4) and the reward (1).
- The reward is 1 on the step where the reward is delivered, and 0 otherwise.
- The current observation goes straight into the learner, next to the bank readouts.

**Reason.** The post readout is 0 at lag 0, so without the direct input the learner would never see the present.

<br>

## D11 · Controls for the bank readout
`2026-11-30`

- The controls are exact-lag cells, which are a delay line where each cell holds the input from exactly j steps
  ago or ahead, and fixed-width cells.
- Each control goes through the same normalisation and the same learner as the bank, on the same set of preferred
  lags.

**Reason.** The claim is that compressed, widening cells help to find segments, and that only means something if
the same pipeline on exact or fixed-width lags does worse.

<br>

## D12 · Normalisation of the learner input
`2026-12-01`

- Each moment x(t) is scaled to unit length, with no per-cell z-score.
- The same rule is used for the bank and for every control.

**Reason.** A per-cell z-score makes every cell count the same, which erases what makes the bank a log-compressed
code, with tall, sharp cells for the near past and future and low, broad ones far away. The far cells mostly carry
trial context (where the mouse came from 20 steps ago), which changes on every trial, so with the z-score each run
of a segment looked different. On agent B (strong setting, one session, 2 seeds) the z-scored bank split a segment
of about 6 steps over about 17 units, with the same unit sequence in 25% of runs, while without it there were
about 5 units, with the same sequence in 84% of runs. Fixed-width cells have no such shape, and they got slightly
worse without the z-score. Unit length stays, so that every moment counts the same and the winner is picked by
pattern, not by size. The z-scored setting stays in `experiments/test0/segments.py` as a control.

<br>

## D13 · Levels
`2026-11-30`

- A level is one competitive hebbian layer, which is trained until it stops changing, then frozen, then run over
  all steps, and its hidden activity is then fed back as new features (with their own banks and their own
  readout) for the next level.
- There is no live recurrence while a level is learning.
- The aim is 2 levels, going to 3 only if level 2 still looks like tiles (one unit per position inside a
  segment), and stopping when a new level just copies the one below it.

**Reason.** A live loop gives a moving target, and a unit that wins makes "it just fired" part of its own next
input, so it keeps winning. Fixing the stopping rule now keeps the number of levels from being picked by the
result.

<br>

## D14 · Test 0 agents
`2026-12-01`

- The navigation is doohan et al.'s mixture-of-strategies model run forward (`src/iofs/agents.py`), where at
  every tower each neighbour gets four values:
  - vector, which is the cosine to the goal
  - structure, which is +1 or -1 for the shortest-path distance going down or up
  - habit, which is the share of steps the mouse took from here, given the tower it came from, in its other dev
    sessions on the same maze
  - backtrack, which is -1 for turning straight back

  and the next tower is drawn from a softmax of the weighted sum, where the 4 weights are fitted by maximum
  likelihood to one real dev session, whose starts and goals the agents replay.
- Both agents carry a library of segments (with lengths drawn from a range, e.g. 2 to 12 steps) that are cut at
  random from routes of this plain model, and when the next step is the first step of a segment, the rest of it is
  run with probability commit, with no replanning.
- Agent B keeps one library for the whole session, so its segments repeat, while agent A gets a new library on
  every trial, so nothing repeats, and each of B's steps is labelled with its segment or as a primitive.
- The knobs are the library size, the length range and commit.
- The test passes if the learner recovers B's library and finds nothing beyond maze geometry and one-step habits
  in A.
- A known limit is that the plain model takes more extra steps than the mice (on one maze_1 session 12.2 vs 7.9 on
  average, with the same share of shortest routes), and commit adds more, because doohan's model was fitted to
  explain single choices, not to generate whole trials.

**Reason.** Whether mice use segments is the question itself, so their data can't validate the method. The
navigation is the published model of these mice's choices, so both agents behave like them, including their
one-step habits, which alone can make repeated pieces of route. A and B commit equally often to equally long
segments that ignore the goal equally, so they also wander equally (checked in `check/test_agents.py`), and they
only differ in reuse, while nothing about what a segment looks like is fixed beyond that.

<br>

## D15 · Cell budget
`2026-12-01` · Superseded by Decision 18 (exact-lag line only)

- The bank is computed on the dense rates from `bank.rates()`, and then 10 log-spaced cells are kept per feature
  (tau* 2 to 30), for every k (`features.make_grid`).
- The controls use the same 10 lags, where the exact-lag cells use them rounded to whole steps (2, 3, 4, 5, 7, 9,
  12, 16, 22, 30).
- As a robustness check, 5 and 20 cells are reported, but never used to re-pick.

**Reason.** 80 rates per decade (95 cells per feature) is only there for the accuracy of post(), and it gives about
10k redundant dims. Spacing cells by their width (with neighbours crossing at half height) leaves only 3 cells at
k = 4, because a cell is wider than its own tau*, and exact lags on 3 cells would lose by construction. With an
equal budget, exact lags leave gaps at far lags while compressed cells don't, which is the comparison that the
claim is about.

<br>

## D16 · Dead units in the learner
`2026-12-01`

- Units start on K different random input moments.
- A unit that wins no moment in a pass is restarted on the moments that fit their own winner worst (the lowest
  cosine), and there is no conscience penalty for now, although it can be compared later.

**Reason.** This is the default empty-cluster fix in MATLAB's and scikit-learn's k-means, and it has no settings.
DeSieno's conscience (1988) pushes every unit towards winning 1/K of the time, which bends moment types that aren't
equally common (primitives were about 75% of agent B's steps), and it adds two settings to tune. The fix only
touches dead units, so the learning rule itself stays local and hebbian, and on agent data no unit was left dead at
K = 10, 30 or 100.

<br>

## D17 · Test 0 score
`2026-12-01`

- Each of agent B's steps is labelled by the step that brought the mouse there, which is its segment or primitive
  (`score.step_labels`).
- On the steps inside segments the scores are AMI (Vinh, Epps & Bailey 2010), homogeneity and completeness
  (Rosenberg & Hirschberg 2007), and on all steps the score is the homogeneity of inside vs primitive
  (`score.score`).
- Per segment (`score.per_segment`), the score is the unit that wins most of its steps, with its recall and
  precision, reported by segment length and by where the segment lies.
- Per segment over all its runs (`score.segment_codes`), the score is how many distinct units win and the share of
  runs with its most common unit sequence.
- The baselines are the same learner on the present only (geometry), the exact-lag and fixed-width controls (see
  Decision 11), and shuffled units for the chance floor (`score.shuffled`).
- Kinds are compared at the same K and with the same seeds.
- What counts as "clearly above" is set on agents only, before any mouse data (see Decision 4).

**Reason.** AMI is the standard chance-corrected way to score a clustering against known labels, while
homogeneity and completeness tell apart a level that tiles segments (one unit per position) from one that holds
whole segments. Primitive steps are all sorts of steps, so primitives are only scored as inside vs outside, not for
which one they are, and because towers alone already say a lot about segments, the present-only learner is the
baseline that matters.

<br>

## D18 · Lag 1 in the exact-lag control
`2026-12-01` · Supersedes Decision 15, exact-lag line only

- The exact-lag cells are lag 1 plus the 10 lags rounded to whole steps (1, 2, 3, 4, 5, 7, 9, 12, 16, 22, 30),
  while the bank and the fixed-width cells stay at 10.

**Reason.** The bank's tau* = 2 cell responds at lag 1 at 46% of its peak, so without lag 1 the exact control would
miss the tower just before and just after, which the bank sees. On agent B it only moved AMI from 0.49 to 0.51, so
it isn't why exact lags score like the present alone, and the reason is exact timing, because a segment run one
step later shares almost no exact-lag cells, while wide cells still overlap, so width is what lets the learner
match similar pieces of route.

<br>

## D19 · Score without labels
`2026-12-01`

- The score is run consistency (`score.consistency`), where a run is a span of towers where one unit keeps
  winning, and for every unit we take its most common run (of 2 towers or more), so the score is the fraction of
  all towers that sit in a repeat of their unit's most common run.
- It is compared at the same K, against agent A on the same start and goal towers, and the same score is what gets
  used on the mice, against agent A on that session's start and goal towers.

**Reason.** It needs no labels, because a unit holding a segment wins in runs that are that segment, on the same
towers each time, while a unit that only knows the current tower scores 0. A first try, "the next 3 towers after
each win", was dropped, because a unit holding a whole segment wins at every position inside it, and the next 3
towers differ by position.

<br>

## D20 · Links between units, and chunks
`2026-12-01`

- Every level learns two sets of links between its units from its frozen winners (`levels.transition_links`),
  which are forward[i, j], the share of i's handovers that went to j, and backward[j, i], the share of j's
  takeovers that came from i, where a unit that keeps winning for a few steps is one event, so no unit links to
  itself.
- A trial is cut into chunks wherever a handover has a forward or backward link below 0.5 (`levels.chunks`), and
  steps where one unit keeps winning are never cut apart.
- Chunks are scored against B's segments (`score.runs_found`), with false finds counted on both agents
  (`score.false_finds_per_100_steps`).
- It's the same at every level, so nothing favours segments showing up at one level in particular.

**Reason.** A winner-take-all unit fires for moments that look alike, and the start and end of a segment don't look
alike, so stacking levels alone re-learns the pieces. What a segment does have is a fixed order, where inside it i
hands over to j nearly every time, in both directions, while at its edges it doesn't, and cutting where that breaks
is how Saffran et al. (1996) find word boundaries from transitional probabilities. The two shares are the fixed
points of Grossberg's outstar (forward) and instar (backward) rules, so learning stays local and hebbian. Counting
every step instead of every handover would add a self-link for each repeat, and it would cap a unit that holds for
3 steps at a 1/3 link to whatever always follows it. 0.3 and 0.7 were looked at on agents only (see Decision 4),
and 0.5 is the one used.

<br>

## Open Decisions (must be decided before the first neural test)

- Expert definition (7 vs 8 days)
- Unit inclusion criteria
- Brain region
