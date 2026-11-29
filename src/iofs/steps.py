"""
turns camera frames into tower steps (D8). one step is one tower-to-tower move, read from maze_position.simple.

frames on a bridge count for the last tower the mouse entered. going tower -> bridge -> same tower is not a step.

"""
import numpy as np
import pandas as pd


def tower_steps(pos):
    """
    pos = the maze_position.simple label of every frame, a tower like "C2" or a bridge like "C2-D2"

    numbers the steps along a path.

    returns (the step of every frame, which is -1 before the first tower, and the tower of every step).

    """
    pos = pd.Series(pos)
    tower = pos.where(~pos.str.contains("-")).ffill()
    new = tower.ne(tower.shift()) & tower.notna()
    return new.cumsum().to_numpy() - 1, tower[new].to_numpy()


def session_steps(d):
    """
    d = one loaded session (data.session)

    trials where reward < cue or ERC < reward are dropped (D8), and they lose their reward pulse and their nav frames.

    puts steps, trials and lags together for one session.

    returns (frames, trials, towers). frames has time, step, trial, nav, past_lag (steps since the most recent
    reward) and future_lag (steps until this trial's reward, nav frames only), with NaN where a lag is undefined.
    trials has the valid trials with their cue_step and reward_step. towers is the tower of every step.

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
