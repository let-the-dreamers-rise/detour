"""The benchmark that holds the turns of a roll against papyrus that people have traced."""

import json
import shutil

import numpy as np
import pytest
from small_roll import TURNS, axis_at
from test_known_turns import load, papyrus, write

traced_papyrus = load("traced_papyrus")
SCAN, UM = "20260102150214", 10.0
NEAR, APART = 28.0, 24.0  # micrometres


def traced(folder, along, winds, away=0.0, piece=None):
    """A file with points of the roll's sheet, `along` turns from its inner end and `away` voxels off it. The numbers of each piece begin anew."""
    points = papyrus(along, winds, away)
    rows, columns = points.shape[:2]
    piece = np.zeros(columns, int) if piece is None else piece
    way = np.broadcast_to(along + np.array([0, 12, 3])[piece], (rows, columns))
    path = folder / "traced.npz"
    np.savez(path, points=points.reshape(-1, 3), way=way.ravel(), piece=np.tile(piece, rows), scan=SCAN, voxel_um=UM, near_um=NEAR, apart_um=APART)
    return str(path)


@pytest.fixture(params=["in", "out"])
def roll(request, tmp_path):
    """A roll whose turns were numbered right, in the form in which detour-roll writes it."""
    folder = tmp_path / "strip"
    for t in range(TURNS):
        write(folder / "turns" / f"t{t + 7:03d}", papyrus(np.linspace(t, t + 1, 361), request.param), turn=t + 7, coordinates={"volume_uuid": SCAN})
    (folder / "umbilicus.json").write_text(json.dumps({"control_points": [dict(zip("xyz", (*axis_at(z), z))) for z in (0, 767)]}))
    (folder / "roll.json").write_text(json.dumps({"winds": request.param}))
    return request.param, folder


def said(capsys, folder, points):
    assert traced_papyrus.main([str(folder), points]) == 0
    return json.loads(capsys.readouterr().out.removeprefix(str(folder)))


def test_right_turns_are_right(roll, tmp_path, capsys):
    winds, folder = roll
    score = said(capsys, folder, traced(tmp_path, 0.3 + 0.013 * np.arange(700), winds))
    assert score["points"] == 700 * 20
    assert score["covered"] == score["right_where_covered"] == score["at_most_one_off"] == score["right_of_all"] == 1


def test_every_piece_may_begin_with_another_number(roll, tmp_path, capsys):
    winds, folder = roll
    along = 0.3 + 0.013 * np.arange(700)
    assert said(capsys, folder, traced(tmp_path, along, winds, piece=np.arange(700) // 234))["right_of_all"] == 1


def test_a_turn_that_was_counted_twice_is_noticed(roll, tmp_path, capsys):
    winds, folder = roll
    for t in range(TURNS - 1, 5, -1):  # from the seventh turn on every number is one too high
        meta = folder / "turns" / f"t{t + 7:03d}" / "meta.json"
        meta.write_text(json.dumps({**json.loads(meta.read_text()), "turn": t + 8}))
    score = said(capsys, folder, traced(tmp_path, np.arange(0.5, 9.5, 0.01), winds))
    assert score["covered"] == score["at_most_one_off"] == 1
    assert abs(score["right_where_covered"] - 5.5 / 9) < 0.01


def test_papyrus_beside_the_surface_is_not_covered(roll, tmp_path, capsys):
    winds, folder = roll
    along = 0.3 + 0.013 * np.arange(700)
    assert said(capsys, folder, traced(tmp_path, along, winds, away=2.5))["covered"] > 0.9
    assert said(capsys, folder, traced(tmp_path, along, winds, away=2.9)) == {
        "points": 700 * 20,
        "covered": 0.0,
        "right_where_covered": None,
        "at_most_one_off": None,
        "right_of_all": 0.0,
    }


def test_a_missing_turn_is_not_covered(roll, tmp_path, capsys):
    winds, folder = roll
    shutil.rmtree(folder / "turns" / "t010")
    score = said(capsys, folder, traced(tmp_path, np.arange(0.5, 9.5, 0.01), winds))
    assert abs(score["covered"] - 8 / 9) < 0.01
    assert score["right_where_covered"] == 1


def test_another_scan_is_refused(roll, tmp_path):
    winds, folder = roll
    points = traced(tmp_path, np.arange(0.5, 9.5, 0.1), winds)
    meta = folder / "turns" / "t007" / "meta.json"
    meta.write_text(json.dumps({**json.loads(meta.read_text()), "coordinates": {"volume_uuid": "20250728140407"}}))
    with pytest.raises(ValueError, match="20250728140407"):
        traced_papyrus.main([str(folder), points])
