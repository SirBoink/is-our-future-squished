"""
lockbox and data loader checks (DECISIONS.md D1, D2). these need the local copy in dataset_doohan/ (see README).

"""
import pytest

from iofs import data

pytestmark = pytest.mark.skipif(not data.ROOT.exists(), reason="dataset_doohan/ not found")


def test_lockbox_split():
    """
    dev is 144 ephys + 210 opto pre-stim sessions, and the lockbox is 66 rooms + 343 opto stim sessions.

    """
    ok = locked = 0
    for folder in data.sessions("ephys") + data.sessions("opto"):
        try:
            data.session(folder, files=[])
            ok += 1
        except PermissionError:
            locked += 1
    assert (ok, locked) == (354, 409)


def test_unlock_opens_lockbox():
    rooms = data.sessions("ephys")[0].parent / "2022-07-19.maze"  # m2, rooms_maze
    assert data.session(rooms, unlock=True, files=[])["session_info.json"]["maze_name"] == "rooms_maze"


def test_maze_graph():
    info = data.session(data.sessions("ephys")[0], files=[])["session_info.json"]
    maze = data.maze_graph(info)
    assert (maze.number_of_nodes(), maze.number_of_edges()) == (49, 52)


def test_mazes_match_doohan():
    """
    every development session's corridors should match doohan's reference layout.

    the reference is the opto maze_info.json, which only has maze_1 and maze_2 (not the rooms maze).

    """
    reference = data._load(data.ROOT / "opto_dataset/data_opto/experiment_info/maze_info.json")
    for folder in data.sessions("ephys") + data.sessions("opto"):
        try:
            info = data.session(folder, files=[])["session_info.json"]
        except PermissionError:
            continue
        # corridors as unordered tower pairs, so "C2-D2" and "D2-C2" are the same
        expected = {frozenset(corridor.split("-")) for corridor in reference[info["maze_name"]]["structure"]}
        found = {frozenset(edge) for edge in data.maze_graph(info).edges}
        assert found == expected, folder

