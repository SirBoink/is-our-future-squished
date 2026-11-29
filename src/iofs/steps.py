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
    on_bridge = pos.str.contains("-")
    tower = pos.where(~on_bridge).ffill()  # bridge frames take the last tower entered
    new_step = tower.ne(tower.shift()) & tower.notna()  # True on the first frame at a new tower
    step = new_step.cumsum().to_numpy() - 1
    return step, tower[new_step].to_numpy()


def session_steps(d):
    """
    d = one loaded session (data.session)

    trials where reward < cue or ERC < reward are dropped (D8), and they lose their reward pulse and their nav frames.

    puts steps, trials and lags together for one session.

    returns (frames, trials, towers). frames has time, step, trial, nav, past_lag (steps since the most recent
    reward) and future_lag (steps until this trial's reward, nav frames only), with NaN where a lag is undefined.
    trials has the valid trials with their cue_step and reward_step. towers is the tower of every step.

    """
    trajectories = d["frames.trajectories.htsv"]  # one row per camera frame
    trial_info = d["frames.trialInfo.htsv"]  # one row per camera frame
    trials_table = d["trials.htsv"]  # one row per trial
    assert len(trajectories) == len(trial_info)

    step, towers = tower_steps(trajectories["maze_position", "simple"])  # step has shape (frames,)
    frame_times = trajectories["time"].to_numpy()

    # event times, one per trial
    cue = trials_table["time", "cue"].to_numpy()
    reward = trials_table["time", "reward"].to_numpy()
    end_of_consumption = trials_table["time", "end_reward_consumption"].to_numpy()
    valid = (reward >= cue) & (end_of_consumption >= reward)
    assert cue[valid].min() >= frame_times[0]

    def step_at(times):
        """
        times = event times (s)

        returns the step the mouse was on at each time (the step of the last frame at or before it).

        """
        last_frame = np.searchsorted(frame_times, times, side="right") - 1
        return step[last_frame]

    trials = pd.DataFrame({
        "trial": trials_table["trial"][valid].to_numpy(),
        "goal": trials_table["goal"][valid].to_numpy(),
        "cue_step": step_at(cue[valid]),
        "reward_step": step_at(reward[valid]),
        "reward_time": reward[valid],
    })

    is_navigation = (trial_info["trial_phase"] == "navigation").to_numpy()
    in_valid_trial = trial_info["trial"].isin(trials.trial).to_numpy()
    frames = pd.DataFrame({
        "time": frame_times,
        "step": step,
        "trial": trial_info["trial"].to_numpy(),
        "nav": is_navigation & in_valid_trial,
    })

    # past lag: steps since the most recent reward, NaN before the first reward
    last_reward = np.searchsorted(trials.reward_time, frame_times, side="right") - 1  # index into trials, -1 if none
    steps_since_reward = step - trials.reward_step.to_numpy()[last_reward]
    frames["past_lag"] = np.where(last_reward >= 0, steps_since_reward, np.nan)

    # future lag: steps until this trial's reward, nav frames only
    reward_step_of_trial = trials.set_index("trial").reward_step
    steps_until_reward = frames.trial.map(reward_step_of_trial) - step
    frames["future_lag"] = steps_until_reward.where(frames.nav)
    return frames, trials, towers
