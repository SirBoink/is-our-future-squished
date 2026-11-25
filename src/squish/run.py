"""
Make a results folder per run: results/<test>/<time>_<tag>/ with meta.json and diff.patch,

Every result can be traced back to the exact code that produced it.

"""
import json
import subprocess
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def _git(*args):
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, check=True).stdout


def start(test, tag, params):
    """
    Create the folder, write meta.json + diff.patch, return the folder Path. params must be JSON-able.

    """
    now = datetime.now()
    out = REPO / "results" / test / f"{now:%Y-%m-%d_%H%M%S}_{tag}"
    out.mkdir(parents=True)
    meta = {
        "commit": _git("rev-parse", "HEAD").strip(),
        "dirty": bool(_git("status", "--porcelain")),
        "time": now.isoformat(timespec="seconds"),
        "params": params,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))

    # shortcut: never-added (untracked) files are missing from the patch; `git add` new scripts before running
    
    (out / "diff.patch").write_text(_git("diff", "HEAD"))
    return out