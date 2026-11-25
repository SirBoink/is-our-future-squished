"""
Camera frames to tower steps (D8). One step per tower-to-tower move, from maze_position.simple.

Bridge frames are attributed to the last tower entered. Tower -> bridge -> same tower is not considered a step.

"""
import numpy as np
import pandas as pd


def tower_steps(pos):
    """
    pos: per-frame maze_position.simple labels ("C2" or bridge "C2-D2").

    Returns (step per frame, -1 before the first tower; tower per step).

    """
    pos = pd.Series(pos)
    tower = pos.where(~pos.str.contains("-")).ffill()
    new = tower.ne(tower.shift()) & tower.notna()
    return new.cumsum().to_numpy() - 1, tower[new].to_numpy()


def session_steps(d):
    """
    One loaded session (data.session) -> (frames, trials, towers).

    frames: per frame time, step, trial, nav, past_lag (steps since the most recent reward),
    future_lag (steps until this trial's reward, nav frames only). NaN where undefined.
    trials: valid trials (D8 order filter) with cue_step and reward_step.
    Dropped trials lose their reward pulse and their nav frames.

    """
    tr, fi, T = d["frames.trajectories.htsv"], d["frames.trialInfo.htsv"], d["trials.htsv"]
    assert len(tr) == len(fi)
    step, towers = tower_steps(tr["maze_position", "simple"])
    t = tr["time"].to_numpy()
    cue, rew, erc = (T["time", c].to_numpy() for c in ["cue", "reward", "end_reward_consumption"])
    ok = (rew >= cue) & (erc >= rew)
    assert cue[ok].min() >= t[0]

    def at(x):
        return step[np.searchsorted(t, x, side="right") - 1]

    trials = pd.DataFrame({"trial": T["trial"][ok].to_numpy(), "goal": T["goal"][ok].to_numpy(),
                           "cue_step": at(cue[ok]), "reward_step": at(rew[ok]), "reward_time": rew[ok]})
    frames = pd.DataFrame({"time": t, "step": step, "trial": fi["trial"].to_numpy(),
                           "nav": (fi["trial_phase"] == "navigation").to_numpy() & fi["trial"].isin(trials.trial).to_numpy()})
    last = np.searchsorted(trials.reward_time, t, side="right") - 1
    frames["past_lag"] = np.where(last >= 0, step - trials.reward_step.to_numpy()[last], np.nan)
    frames["future_lag"] = (frames.trial.map(trials.set_index("trial").reward_step) - step).where(frames.nav)
    return frames, trials, towers