# iofs

is our future squished?

bachelor thesis, comp neuro. time cells squish the past: sharp for recent, blurry for long ago.
does mFC do the same for the future? data from doohan et al. (2026), mice walking to rewards in a maze.

## experiments

- `experiments/exp1/` can we even measure widening tuning on real mouse paths? yes, in both directions and all six mice.
  it underestimates widening, it doesn't invent it.

## setup

    pixi install
    pixi run check

## data

not in git. the loader expects a local copy at `dataset_doohan/` in the repo root, with the original layout.
it holds only the files `data.py` loads (`FILES` + `session_info.json`) and `experiment_info/`, 15.3 GB:

    rsync -a -m --info=progress2 \
      --include='/*/data_*/experiment_info/***' --include='*/' \
      --include={trials.htsv,events.htsv,frames.trajectories.htsv,frames.trialInfo.htsv,spikes.times.npy,spikes.clusters.npy,clusters.metrics.htsv,session_info.json} \
      --exclude='*' \
      "<path to>/doohan_et_al_2026/" dataset_doohan/

part of the data is a sealed lockbox: the rooms maze and all opto stim days (DECISIONS.md, D1–D2).
the loader refuses it unless called with `unlock=True`.

## layout

    src/iofs/      shared analysis code
    experiments/   one folder per experiment (code, runs, readme)
    check/         pytest checks
    LOG.md         what i did, found, next
    DECISIONS.md   numbered decisions, never edited, only superseded

every run writes `experiments/expN/runs/<tag>/` with `meta.json` (commit, settings) and `diff.patch`. commit first, then run.
