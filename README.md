# iofs

is our future squished?

This is a bachelor thesis in computational neuroscience, which starts from the fact that time cells squish the
past, so that they are sharp for what happened recently and blurry for what happened long ago, and asks whether
the medial frontal cortex (mFC) does the same for the future. The data comes from doohan et al. (2026), who
recorded mice walking to rewards in a maze.

## experiments

- `experiments/exp1/` checks whether we can even measure widening tuning on real mouse paths, and the answer is
  yes, in both directions and in all six mice, where the measurement underestimates widening but never invents it.
- `experiments/test0/` checks whether the model finds segments in simulated mice where we know the segments are,
  and it is still in progress.

## setup

    pixi install
    pixi run check

## data

The data is not in git, and the loader expects a local copy at `dataset_doohan/` in the repo root with the
original layout, which holds only the files that `data.py` loads (`FILES` and `session_info.json`) and
`experiment_info/`, 15.3 GB in all:

    rsync -a -m --info=progress2 \
      --include='/*/data_*/experiment_info/***' --include='*/' \
      --include={trials.htsv,events.htsv,frames.trajectories.htsv,frames.trialInfo.htsv,spikes.times.npy,spikes.clusters.npy,clusters.metrics.htsv,session_info.json} \
      --exclude='*' \
      "<path to>/doohan_et_al_2026/" dataset_doohan/

Part of the data is a sealed lockbox, which is the rooms maze and all the opto stim days (see Decisions 1, 2 in
DECISIONS.md), and the loader refuses to open it unless it is called with `unlock=True`.

## layout

    src/iofs/      shared analysis code
    experiments/   one folder per experiment, with its code, runs and readme
    check/         pytest checks
    DECISIONS.md   numbered decisions, which are frozen once a committed run uses them, and then only superseded

Every run writes `experiments/<experiment>/runs/<tag>/` with `meta.json` (the commit and the settings) and
`diff.patch`, so commit first and then run.
