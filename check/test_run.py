"""
run.start writes a traceable results folder.

"""
import json
import shutil

from squish import run


def test_start():
    out = run.start("_check", "pytest", {"alpha": 0.1})
    try:
        meta = json.loads((out / "meta.json").read_text())
        assert len(meta["commit"]) == 40
        assert meta["params"] == {"alpha": 0.1}
        assert (out / "diff.patch").exists()
    finally:
        shutil.rmtree(out.parent)