"""
turns camera frames into tower steps (see Decision 8), where one step is going from one tower to the next, read
from maze_position.simple.

Frames on a bridge count for the last tower the mouse entered, so going tower -> bridge -> the same tower is not a
step.

"""
import numpy as np
import pandas as pd


def tower_steps(pos):
    """
    pos = the maze_position.simple label of every frame, a tower like "C2" or a bridge like "C2-D2"

    It numbers the steps along a path.

    returns (the step of every frame, which is -1 before the first tower, the tower of every step).

    """
    pos = pd.Series(pos)
    on_bridge = pos.str.contains("-")
    # bridge frames take the last tower the mouse entered
    tower = pos.where(~on_bridge).ffill()
    # True on the first frame at a new tower
    new_step = tower.ne(tower.shift()) & tower.notna()
    step = new_step.cumsum().to_numpy() - 1
    return step, tower[new_step].to_numpy()


def step_at(times, frame_times, step):
    """
    times = event times (s)
    frame_times = the time of every frame (s)
    step = the step of every frame, from tower_steps()

    It finds the step the mouse was on at each time, which is the step of the last frame at or before it.

    returns an array of steps, one per time.

    """
    last_frame = np.searchsorted(frame_times, times, side="right") - 1
    return step[last_frame]


def session_steps(d):
    """
    d = one loaded session (data.session)

    Trials where reward < cue or ERC < reward are dropped (see Decision 8), and they lose their reward pulse and
    their navigation frames.

    It puts the steps, trials and lags of one session together.

    returns (frames, trials, towers), where frames has time, step, trial, nav, past_lag (steps since the most
    recent reward) and future_lag (steps until this trial's reward, on navigation frames only), with NaN where a
    lag is undefined, trials has the valid trials with their cue_step and reward_step, and towers is the tower of
    every step.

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

    trials = pd.DataFrame({
        "trial": trials_table["trial"][valid].to_numpy(),
        "goal": trials_table["goal"][valid].to_numpy(),
        "cue_step": step_at(cue[valid], frame_times, step),
        "reward_step": step_at(reward[valid], frame_times, step),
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

    # the past lag is the number of steps since the most recent reward, and NaN before the first reward
    # last_reward is an index into trials, and -1 if there was no reward yet
    last_reward = np.searchsorted(trials.reward_time, frame_times, side="right") - 1
    steps_since_reward = step - trials.reward_step.to_numpy()[last_reward]
    frames["past_lag"] = np.where(last_reward >= 0, steps_since_reward, np.nan)

    # the future lag is the number of steps until this trial's reward, on navigation frames only
    reward_step_of_trial = trials.set_index("trial").reward_step
    steps_until_reward = frames.trial.map(reward_step_of_trial) - step
    frames["future_lag"] = steps_until_reward.where(frames.nav)
    return frames, trials, towers


def session_routes(session):
    """
    session = one loaded session (data.session)

    It uses the same valid trials as session_steps().

    It cuts the steps into one route per trial, from the cue step to the reward step.

    returns (routes, goals), where routes has one list of towers per trial and goals has the goal tower of each.

    """
    _, trials, towers = session_steps(session)
    routes = []
    for cue_step, reward_step in zip(trials.cue_step, trials.reward_step):
        routes.append(list(towers[cue_step:reward_step + 1]))
    return routes, list(trials.goal)
