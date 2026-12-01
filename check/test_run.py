"""
checks that run.start writes a run folder that can be traced back to its commit, and that a rerun replaces it.

"""
import json
import shutil

from iofs import run


def test_start():
    out = run.start("_check", "pytest", {"alpha": 0.1})
    try:
        meta = json.loads((out / "meta.json").read_text())
        assert len(meta["commit"]) == 40
        assert meta["params"] == {"alpha": 0.1}
        assert (out / "diff.patch").exists()
        (out / "old.csv").write_text("stale")
        assert run.start("_check", "pytest", {}) == out and not (out / "old.csv").exists()
    finally:
        shutil.rmtree(out.parent.parent)