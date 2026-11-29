"""
makes one folder per run, experiments/<experiment>/runs/<tag>/, with meta.json and diff.patch in it.

meta.json has the commit, the time and the settings, so every result can be traced back to the code that made it.
running the same tag again replaces the old folder. the old one can be rebuilt from its commit, so commit first.

"""
import json
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def _git(*args):
    """
    args = the git arguments, like "rev-parse", "HEAD"

    runs git in the repo.

    returns what git printed.

    """
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, check=True).stdout


def start(experiment, tag, params):
    """
    experiment = the experiment folder name, like "exp1"
    tag = the run's name, like "main" or "k=2"
    params = the run's settings, which must be JSON-able

    an older folder with the same tag is deleted first.

    creates a fresh run folder and writes meta.json and diff.patch into it.

    returns the folder's Path.

    """
    now = datetime.now()
    out = REPO / "experiments" / experiment / "runs" / tag
    meta = {
        "commit": _git("rev-parse", "HEAD").strip(),
        "dirty": bool(_git("status", "--porcelain")),
        "time": now.isoformat(timespec="seconds"),
        "params": params,
    }

    # shortcut: never-added (untracked) files are missing from the patch; `git add` new scripts before running

    diff = _git("diff", "HEAD")  # git is read before the old folder goes, so its deletion doesn't count as a change
    shutil.rmtree(out, ignore_errors=True)  # no stale files from an older run with the same tag
    out.mkdir(parents=True)
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    (out / "diff.patch").write_text(diff)
    return out
