"""
Load Doohan et al. (2026) sessions.

Lockbox sessions (rooms_maze, opto stim days) raise PermissionError unless session(..., unlock=True).

_load() is adapted from GridMaze/core/get_sessions.py,
Copyright 2026 PETER T. DOOHAN and contributors, BSD licence: see LICENSE-GridMaze.

"""
import json
from pathlib import Path
import networkx as nx
import numpy as np
import pandas as pd

ROOT = Path("/mnt/Enclosure/oxford thesis proj/doohan_dataset/doohan_et_al_2026")
DATA = {
    "ephys": ROOT / "ephys_dataset/data_ephys/processed_data",
    "opto": ROOT / "opto_dataset/data_opto/processed_data",
}
# lfp.*, UnitMatch/, frames.tracking.htsv, anatomy/ deliberately skipped
FILES = ["trials.htsv", "events.htsv", "frames.trajectories.htsv", "frames.trialInfo.htsv",
         "spikes.times.npy", "spikes.clusters.npy", "clusters.metrics.htsv"]


def sessions(dataset):
    """
    All session folders of 'ephys' or 'opto', lockbox included (session() guards it).
    
    """
    base = DATA[dataset]
    if not base.exists():
        raise FileNotFoundError(f"{base} not found. Is the Enclosure drive mounted?")
    return sorted(base.glob("*/*.maze"))


def is_lockbox(info):
    return info["maze_name"] == "rooms_maze" or info.get("stim") is True


def session(path, unlock=False, files=FILES):
    """
    Dict of filename -> data for one session. Opto sessions have no spike files; missing ones are skipped.
    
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
    return nx.Graph(e.split("-") for e in info["maze_structure"])


def _load(filepath):
    """
    .json -> dict, .htsv -> DataFrame (MultiIndex from 'a.b' columns), .npy -> array.
    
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