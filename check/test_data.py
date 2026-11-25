"""
Lockbox and data loader checks (DECISIONS.md D1, D2). Needs the Enclosure drive to be mounted.

"""
import pytest

from squish import data

pytestmark = pytest.mark.skipif(not data.ROOT.exists(), reason="Enclosure drive not mounted")


def test_lockbox_split():
    """
    Dev = 144 ephys + 210 opto pre-stim; lockbox = 66 rooms + 343 opto stim.

    """
    ok = locked = 0
    for p in data.sessions("ephys") + data.sessions("opto"):
        try:
            data.session(p, files=[])
            ok += 1
        except PermissionError:
            locked += 1
    assert (ok, locked) == (354, 409)


def test_unlock_opens_lockbox():
    rooms = data.sessions("ephys")[0].parent / "2022-07-19.maze"  # m2, rooms_maze
    assert data.session(rooms, unlock=True, files=[])["session_info.json"]["maze_name"] == "rooms_maze"


def test_maze_graph():
    info = data.session(data.sessions("ephys")[0], files=[])["session_info.json"]
    g = data.maze_graph(info)
    assert (g.number_of_nodes(), g.number_of_edges()) == (49, 52)


def test_mazes_match_doohan():
    """
    Every development session's corridors should match Doohan's reference layout.
    Reference: opto maze_info.json, which holds maze_1 and maze_2 only (not rooms-maze).

    """
    ref = data._load(data.ROOT / "opto_dataset/data_opto/experiment_info/maze_info.json")
    for p in data.sessions("ephys") + data.sessions("opto"):
        try:
            info = data.session(p, files=[])["session_info.json"]
        except PermissionError:
            continue
        expected = {frozenset(e.split("-")) for e in ref[info["maze_name"]]["structure"]}
        assert {frozenset(e) for e in data.maze_graph(info).edges} == expected, p

