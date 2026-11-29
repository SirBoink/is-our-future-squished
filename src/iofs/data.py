"""
loads doohan et al. (2026) sessions from the local copy in dataset_doohan/.

lockbox sessions (rooms_maze and the opto stim days) raise a PermissionError unless you call
session(..., unlock=True).

_load() is adapted from GridMaze/core/get_sessions.py,
Copyright 2026 PETER T. DOOHAN and contributors, BSD licence: see LICENSE-GridMaze.

"""
import json
from pathlib import Path
import networkx as nx
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2] / "dataset_doohan"  # local copy of the files below, see README
DATA = {
    "ephys": ROOT / "ephys_dataset/data_ephys/processed_data",
    "opto": ROOT / "opto_dataset/data_opto/processed_data",
}
# lfp.*, UnitMatch/, frames.tracking.htsv and anatomy/ are skipped on purpose
FILES = ["trials.htsv", "events.htsv", "frames.trajectories.htsv", "frames.trialInfo.htsv",
         "spikes.times.npy", "spikes.clusters.npy", "clusters.metrics.htsv"]


def sessions(dataset):
    """
    dataset = "ephys" or "opto"

    the lockbox is included here, because session() is what guards it.

    lists every session folder of a dataset.

    returns a sorted list of paths.

    """
    base = DATA[dataset]
    if not base.exists():
        raise FileNotFoundError(f"{base} not found. Copy the dataset into dataset_doohan/ (see README).")
    return sorted(base.glob("*/*.maze"))


def is_lockbox(info):
    """
    info = the session's session_info.json as a dict

    tells whether a session is in the lockbox (DECISIONS.md D1, D2).

    returns True or False.

    """
    return info["maze_name"] == "rooms_maze" or info.get("stim") is True


def session(path, unlock=False, files=FILES):
    """
    path = the session folder
    unlock = True to open a lockbox session
    files = the files to load

    opto sessions have no spike files, so files that are missing are skipped.

    loads one session.

    returns a dict of filename to data, which always has session_info.json.

    """
    info = _load(path / "session_info.json")
    if is_lockbox(info) and not unlock:
        raise PermissionError(f"{path} is lockbox (DECISIONS.md D1, D2). unlock=True only after FREEZE.md exists.")
    out = {"session_info.json": info}
    for f in files:
        if (path / f).exists():
            out[f] = _load(path / f)
    return out


def maze_graph(info):
    """
    info = the session's session_info.json as a dict

    builds the maze as a graph of towers joined by corridors.

    returns a networkx Graph.

    """
    return nx.Graph(e.split("-") for e in info["maze_structure"])


def _load(filepath):
    """
    filepath = a .json, .htsv or .npy file

    .htsv columns like "a.b" become a MultiIndex.

    reads one file of the dataset.

    returns a dict, a DataFrame or an array.

    """
    name = filepath.name
    if name.endswith(".json"):
        with open(filepath) as f:
            return json.load(f)
    if name.endswith(".htsv"):
        df = pd.read_csv(filepath, sep="\t")
        if any("." in c for c in df.columns):
            tuples = [tuple(c.split(".")) for c in df.columns]
            n = max(len(t) for t in tuples)
            df.columns = pd.MultiIndex.from_tuples([t + ("",) * (n - len(t)) for t in tuples])
        return df
    if name.endswith(".npy"):
        return np.load(filepath)
    raise ValueError(f"File {name} not recognised")
