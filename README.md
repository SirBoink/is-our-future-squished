# squish 

Bachelor thesis in computational neuroscience, on the Doohan et. al. (2026) dataset. 

## Setup 

pixi install 


pixi run python -c "import squish" 


## data 

the dataset is not in this repo 

data loader expects it at: `/mnt/Enclosure/oxford thesis proj/doohan_dataset/doohan_et_al_2026/`

Part of the data is a sealed lockbox. the rooms maze and all opto stim days (see DECISIONS.md, D1–D2).

The loader will refuse lockbox data unless called with `unlock=True`.


## Layout

    src/squish/    analysis code (importable package)
    experiments/   one script per test, written as `# %%` cells (like jupytext)
    checks/        pytest checks (run with `pixi run check`)
    results/       generated output, not tracked
    LOG.md         what I did, what I found, what comes next (newest first) ; day to day bookkeeping
    DECISIONS.md   numbered decisions, never edited, only superseded