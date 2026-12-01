"""
checks for the lockbox and the data loader (see Decisions 1, 2), which need the local copy in dataset_doohan/
(see README).

"""
import pytest

from iofs import data

pytestmark = pytest.mark.skipif(not data.ROOT.exists(), reason="dataset_doohan/ not found")


def test_lockbox_split():
    """
    The dev set is 144 ephys sessions plus 210 opto pre-stim sessions, and the lockbox is 66 rooms sessions plus
    343 opto stim sessions.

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
    # this session is m2 on the rooms_maze
    rooms = data.sessions("ephys")[0].parent / "2022-07-19.maze"
    assert data.session(rooms, unlock=True, files=[])["session_info.json"]["maze_name"] == "rooms_maze"


def test_maze_graph():
    info = data.session(data.sessions("ephys")[0], files=[])["session_info.json"]
    maze = data.maze_graph(info)
    assert (maze.number_of_nodes(), maze.number_of_edges()) == (49, 52)


def test_mazes_match_doohan():
    """
    Every development session's corridors should match doohan's reference layout.

    The reference is the opto maze_info.json, which only has maze_1 and maze_2 and not the rooms maze.

    """
    reference = data.load_file(data.ROOT / "opto_dataset/data_opto/experiment_info/maze_info.json")
    for folder in data.sessions("ephys") + data.sessions("opto"):
        try:
            info = data.session(folder, files=[])["session_info.json"]
        except PermissionError:
            continue
        # corridors are compared as unordered tower pairs, so "C2-D2" and "D2-C2" are the same corridor
        expected = {frozenset(corridor.split("-")) for corridor in reference[info["maze_name"]]["structure"]}
        found = {frozenset(edge) for edge in data.maze_graph(info).edges}
        assert found == expected, folder

