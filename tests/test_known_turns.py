import importlib.util
import json
import os
import sys

import numpy as np
import pytest
import tifffile
from small_roll import TURNS, axis_at, radius

from detour.axis import load_axis


def load(name):
    """One of the programs in `benchmarks`, which are run as they are and belong to no package."""
    spec = importlib.util.spec_from_file_location(name, os.path.join(os.path.dirname(__file__), "..", "benchmarks", f"{name}.py"))
    sys.modules[name] = module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


known_turns = load("known_turns")
HEIGHTS = np.arange(10, 201, 10.0)
AWAY = 1.0  # how far the known papyrus lies from the turns, in voxels. The turns are 9 voxels apart


def papyrus(along, winds, away=0.0, heights=HEIGHTS):
    """Points of the roll's sheet in voxels, given how many turns they are from its inner end, rows x columns x xyz."""
    turn = np.floor(along)
    angle = 1 - (along - turn) if winds == "in" else along - turn
    r = radius(turn, angle, winds) / 2 + away
    cx, cy = axis_at(heights[:, None])
    return np.dstack(np.broadcast_arrays(cx + r * np.cos(2 * np.pi * angle), cy + r * np.sin(2 * np.pi * angle), heights[:, None]))


def write(folder, points, **meta):
    os.makedirs(folder)
    for k, axis in enumerate("xyz"):
        tifffile.imwrite(f"{folder}/{axis}.tif", np.where(np.isfinite(points[..., k]), points[..., k], -1).astype("f4"))
    with open(f"{folder}/meta.json", "w") as f:
        json.dump(meta, f)
    return str(folder)


@pytest.fixture(params=["in", "out"])
def roll(request, tmp_path):
    """A roll whose turns were numbered right, a known sheet of it that goes round six times, and its axis."""
    with open(tmp_path / "axis.json", "w") as f:
        json.dump({"control_points": [dict(zip("xyz", (*axis_at(z), z))) for z in (0, 767)]}, f)
    for t in range(TURNS):
        write(tmp_path / "turns" / f"t{t + 7:03d}", papyrus(np.linspace(t, t + 1, 181)[:-1], request.param), turn=t + 7)
    known = papyrus(2.3 + 0.01 * np.arange(600), request.param, AWAY)
    return request.param, tmp_path, write(tmp_path / "known", known / 2)


def ask(folder, name="turns", *options):
    """What the program prints for the known sheet and marks that `options` name."""
    return known_turns.main([str(folder / name), "--axis", str(folder / "axis.json"), "--voxel-um", "10", *options])


def said(capsys):
    return [json.loads(line[line.index("{") :]) for line in capsys.readouterr().out.splitlines()]


def renumber(folder, first):
    """Every turn from `first` on is given the number of the one after it, as if a sheet had been counted twice."""
    for name in sorted(os.listdir(folder / "turns")):
        path = folder / "turns" / name / "meta.json"
        meta = json.loads(path.read_text())
        path.write_text(json.dumps({"turn": meta["turn"] + (meta["turn"] >= first)}))


def test_right_numbers_are_right(roll, capsys):
    _, folder, sheet = roll
    assert ask(folder, "turns", "--sheet", sheet, "--scale", "2") == 0
    (score,) = said(capsys)
    assert score["points"] == 600 * len(HEIGHTS)
    assert score["found"] > 0.99  # there is no surface between the last column of a turn and the first one of the next
    assert score["right_of_all"] == score["found"]


def test_a_sheet_that_was_counted_twice_is_noticed(roll, capsys):
    _, folder, sheet = roll
    renumber(folder, first=7 + 6)
    ask(folder, "turns", "--sheet", sheet, "--scale", "2")
    (score,) = said(capsys)
    assert score["found"] > 0.99
    assert abs(score["right_of_all"] - 3.7 / 6) < 0.01  # of the six times round, 3.7 lie below the place where the count slips


def test_only_what_lies_near_is_found(roll, capsys):
    _, folder, sheet = roll
    ask(folder, "turns", "--sheet", sheet, "--scale", "2", "--near", str(10 * AWAY - 1))
    assert said(capsys)[0]["found"] < 0.01


def test_one_strip_scores_like_its_turns(roll, capsys):
    winds, folder, sheet = roll
    write(folder / "strip", papyrus(np.arange(0, TURNS, 1 / 180), winds) / 4)
    ask(folder, "strip", "--sheet", sheet, "--scale", "2", "--turns-scale", "4")
    (score,) = said(capsys)
    assert score["found"] > 0.99 and score["right_of_all"] > 0.99


def test_marks_on_neighbouring_turns(roll, capsys):
    winds, folder, _ = roll
    at = np.array([2.4, 3.45, 4.5, 5.55, 6.6])  # one mark on every turn, further round each time
    turns = papyrus(at, winds, AWAY, HEIGHTS[3:4])[0] / 2
    same = papyrus(np.array([4.2, 4.3, 4.4]), winds, AWAY, HEIGHTS[5:6])[0] / 2
    collections = {
        "1": {"points": {str(k): {"p": p.tolist(), "wind_a": k + 1.0} for k, p in enumerate(turns)}},
        "2": {"points": {str(k): {"p": p.tolist(), "wind_a": None} for k, p in enumerate(same)}},
    }
    marks = folder / "marks.json"
    marks.write_text(json.dumps({"collections": collections}))
    ask(folder, "turns", "--marks", str(marks), "--scale", "2")
    assert said(capsys) == [{"pairs": 6, "answered": 1.0, "right_of_all": 1.0}]
    renumber(folder, first=7 + 5)
    ask(folder, "turns", "--marks", str(marks), "--scale", "2")
    assert said(capsys) == [{"pairs": 6, "answered": 1.0, "right_of_all": round(5 / 6, 4)}]


def test_a_sheet_at_other_heights_is_refused(roll):
    _, folder, sheet = roll
    with pytest.raises(ValueError, match="heights"):
        ask(folder, "turns", "--sheet", sheet, "--scale", "2", "--z0", "400")
    assert load_axis(str(folder / "axis.json")).at(np.array([400.0])).shape == (1, 2)
