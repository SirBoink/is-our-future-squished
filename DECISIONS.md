# Decisions

Numbered and dated. Old entries are never edited. To change one, add a new entry
("Supersedes D2"); the only edit allowed on the old entry is the line "Superseded by Dn".

## D1 (2026-11-23) Lockbox: rooms maze
- All rooms_maze sessions, all 6 ephys mice, including the rooms maze layout.
- Sealed until the model and analyses are frozen (D5), then opened once.
- Why: Test 8 (do rooms emerge?) needs the rooms maze unseen. Simulating on its layout
during development would tune the model toward it. The split is by maze, not by mouse,
so every mouse appears on both sides (only 6 mice; the mouse is the unit of inference).

## D2 (2026-11-23) Lockbox: all opto stim days
- Both groups (opsin and control), light-on and light-off trials.
- Why: light-off trials on stim days are the Test 7 baseline and may carry after-effects
of the previous light-on trial.

## D3 (2026-11-23) The rooms lockbox also covers the neural Tests 2, 4, 5, 9, 10

## D4 (2026-11-23) Splits inside development
- CV folds grouped by trial, never random time bins.
- Held-out goals = Doohan's predefined goal subsets.
- Held-out days for Test 6 = the last 2 days on each maze.
- Test 0 thresholds are set on simulated agents on mazes 1 and 2 only.
- Why: none of these involve my own choice of what to hold out, and neighbouring time
bins share information.

## D5 (2026-11-23) Freeze protocol
- Before the lockbox is opened: write FREEZE.md (model, analyses, thresholds), tag the
commit, and email it to those concerned. Then run the lockbox once.

## Open (must be decided before the first neural result)
- Expert definition (7 vs 8 days)
- Unit inclusion criteria
- Brain region