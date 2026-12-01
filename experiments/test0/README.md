# test 0: does the model find segments where we know they are?

Whether mice use segments is the very question we're asking, so their (Doohan's) data can't check the method, which is why
test 0 builds two simulated mice from doohan et al.'s own fitted mixture-of-strategies model of these mice (see
Decision 14). Agent B reuses one library of segments, while agent A gets a new library on every trial, and nothing
else differs between them, so the model should find B's segments and should find no more in A than the maze
layout and one-step habits already give.

This test is not pre-registered, because it is development on agents (see Decision 4), and the thresholds for the
mice get set here.

## files

- `segments.py` runs the agents at three strengths of segment, feeds every input to the learner (the present only,
  exact lags, fixed width, the bank, and the old z-scored setting from Decision 12), stacks three levels, and
  scores them with every metric (see Decisions 17, 19, 20), and it writes `runs/segments/`.
- `mice.py` compares the real mice with doohan et al.'s model in all the dev sessions on mazes 1 and 2, by their
  extra steps, their share of shortest routes, and how often multi-step pieces of route come back in another
  trial, and it writes `runs/mice/`.

Both scripts take `key=value` settings, like `seeds=10`, and the run folder is named after them.

## reproduce

Commit first, so that every run folder gets a `meta.json` with the commit and a `diff.patch`, and then run

    pixi run python experiments/test0/mice.py
    pixi run python experiments/test0/segments.py
