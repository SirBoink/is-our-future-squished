"""
loads the doohan et al. (2026) sessions from the local copy in dataset_doohan/.

Lockbox sessions, which are the rooms_maze sessions and the opto stim days, raise a PermissionError unless you
call session(..., unlock=True) (see Decisions 1, 2).

load_file() is adapted from GridMaze/core/get_sessions.py,
Copyright 2026 PETER T. DOOHAN and contributors, BSD licence: see LICENSE-GridMaze.

"""
import json
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

# the local copy of the files below (see README)
ROOT = Path(__file__).resolve().parents[2] / "dataset_doohan"
DATA = {
    "ephys": ROOT / "ephys_dataset/data_ephys/processed_data",
    "opto": ROOT / "opto_dataset/data_opto/processed_data",
}
# lfp.*, UnitMatch/, frames.tracking.htsv and anatomy/ are skipped on purpose
FILES = ["trials.htsv", "events.htsv", "frames.trajectories.htsv", "frames.trialInfo.htsv",
         "spikes.times.npy", "spikes.clusters.npy", "clusters.metrics.htsv"]
# these three files are enough to get the mouse's path
PATH_FILES = ["trials.htsv", "frames.trajectories.htsv", "frames.trialInfo.htsv"]


def sessions(dataset):
    """
    dataset = "ephys" or "opto"

    The lockbox is included here, because session() is what guards it.

    It lists every session folder of a dataset.

    returns a sorted list of paths.

    """
    base = DATA[dataset]
    if not base.exists():
        raise FileNotFoundError(f"{base} not found. Copy the dataset into dataset_doohan/ (see README).")
    return sorted(base.glob("*/*.maze"))


def dev_sessions(dataset, mazes=("maze_1", "maze_2")):
    """
    dataset = "ephys" or "opto"
    mazes = which mazes to keep

    m3 maze_1 day 3 has a folder but no files, so it's left out.

    It lists the development sessions, which are the sessions outside the lockbox that are on the given mazes and
    have data.

    returns a list of (folder, session info), sorted by folder.

    """
    out = []
    for folder in sessions(dataset):
        info = load_file(folder / "session_info.json")
        if is_lockbox(info) or info["maze_name"] not in mazes:
            continue
        if not (folder / "trials.htsv").exists():
            continue
        out.append((folder, info))
    return out


def is_lockbox(info):
    """
    info = the session's session_info.json as a dict

    It tells whether a session is in the lockbox (see Decisions 1, 2).

    returns True or False.

    """
    return info["maze_name"] == "rooms_maze" or info.get("stim") is True


def session(path, unlock=False, files=FILES):
    """
    path = the session folder
    unlock = True to open a lockbox session
    files = the files to load

    Opto sessions have no spike files, so files that are missing are skipped.

    It loads one session.

    returns a dict of filename -> data, which always has session_info.json in it.

    """
    info = load_file(path / "session_info.json")
    if is_lockbox(info) and not unlock:
        raise PermissionError(f"{path} is in the lockbox (see Decisions 1, 2). "
                              f"unlock=True only after FREEZE.md exists.")
    out = {"session_info.json": info}
    for filename in files:
        if (path / filename).exists():
            out[filename] = load_file(path / filename)
    return out


def maze_graph(info):
    """
    info = the session's session_info.json as a dict

    It builds the maze as a graph of towers joined by corridors.

    returns a networkx Graph.

    """
    # each corridor is a pair of towers, like ("C2", "D2")
    corridors = []
    # in the file a corridor is written like "C2-D2"
    for corridor in info["maze_structure"]:
        corridors.append(corridor.split("-"))
    return nx.Graph(corridors)


def load_file(filepath):
    """
    filepath = a .json, .htsv or .npy file

    .htsv columns like "a.b" become a MultiIndex.

    It reads one file of the dataset.

    returns a dict, a DataFrame or an array.

    """
    name = filepath.name
    if name.endswith(".json"):
        with open(filepath) as f:
            return json.load(f)
    if name.endswith(".htsv"):
        table = pd.read_csv(filepath, sep="\t")
        if any("." in column for column in table.columns):
            # "time.cue" becomes ("time", "cue"), and shorter names are padded with "" so that every tuple has
            # the same length
            parts = [tuple(column.split(".")) for column in table.columns]
            depth = max(len(p) for p in parts)
            padded = []
            for p in parts:
                padded.append(p + ("",) * (depth - len(p)))
            table.columns = pd.MultiIndex.from_tuples(padded)
        return table
    if name.endswith(".npy"):
        return np.load(filepath)
    raise ValueError(f"File {name} not recognised")
