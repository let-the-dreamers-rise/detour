import csv
import hashlib
import json
import os
import shutil
import zipfile

import numpy as np
import pytest
import tifffile
from small_roll import TURNS, axis_at
from test_known_turns import papyrus, write

from detour import share, where
from detour.numbered import surface

SCAN, UM, FIRST = "20260102150214", 10.0, 7
HEIGHTS, COLUMNS = np.arange(10, 201, 2.0), 358  # an even number of rows and of columns: the last ones have to go along too
FOLDED = f"t{FIRST:03d}"  # the innermost turn, folded so sharply that every other point does not tell where the others are


@pytest.fixture(params=["in", "out"])
def roll(request, tmp_path):
    """The folder of a numbered roll of ten turns, the third of them with a hole and with a part that was filled in."""
    folder, winds = tmp_path / "roll", request.param
    for t in range(TURNS):
        points = papyrus(np.linspace(t, t + 1, COLUMNS + 1)[:-1], winds, heights=HEIGHTS)
        filled = np.zeros(points.shape[:2], "u1")
        if t == 0:
            points[:, 101::4, :2] += 8
        if t == 2:
            points[20:40, 100:140], filled[60:, :50] = np.nan, 255
        about = {"name": f"t{t + FIRST:03d}", "turn": t + FIRST, "scale": [0.5, 0.5], "area_vx2": 1.0, "area_cm2": 1.0}
        write(folder / "turns" / about["name"], points, **about)
        tifffile.imwrite(folder / "turns" / about["name"] / "filled.tif", filled)
    files = {
        "umbilicus": {"control_points": [dict(zip("xyz", (*axis_at(z), z))) for z in (0, 767)]},
        "spiral-inputs": {"volume_uuid": SCAN, "scroll": {"name": "PHerc0139", "voxel_size_um": UM}, "winding_inference": "windings"},
        "abs_winding": {"coordinates": {"volume_uuid": SCAN, "scale_factor": 1.0}, "collections": {}},
        "roll": {"scan": "https://bucket/scan.zarr", "heights": [10, 200], "area_cm2": 12.3, "area_cm2_filled": 0.5, "judge": str(tmp_path / "judge.npz")},
    }
    for name, held in files.items():
        (folder / f"{name}.json").write_text(json.dumps(held))
    (folder / "turns.csv").write_text("turn,area_cm2\n7,1.0\n")
    return winds, tmp_path


def give(folder, *options):
    assert share.give([str(folder / "roll"), "-o", str(folder / "site"), "--workers", "2", *options]) == 0
    return json.loads((folder / "site" / "index.json").read_text())


def get(folder, *options, name="PHerc0139", out="got"):
    return share.get([name, "-o", str(folder / out), "--site", str(folder / "site"), "--workers", "2", *options])


def inside(folder, name="PHerc0139"):
    """What all zip files of a scroll hold, by the paths in them."""
    held = {}
    for path in sorted((folder / "site").glob(f"{name}_*.zip")):
        with zipfile.ZipFile(path) as z:
            held |= {k: z.read(k) for k in z.namelist()}
    return held


@pytest.mark.parametrize("n", (1, 2, 3, 8, 9))
def test_the_last_row_goes_along_too(n):
    assert share.sent(n).tolist() == sorted({*range(0, n, 2), n - 1}) and share.sent(n, 1).tolist() == list(range(n))


def test_points_between_follow_the_curve():
    at = np.arange(12.0)
    curve = np.stack([at**3 - 5 * at**2, at], -1)  # an even number of rows, so that the last two lie next to each other
    kept = share.sent(12)
    back = share.filled_in(curve[kept], kept, 12)
    exact, straight = [3, 5, 7], [1, 9]  # the first and the last gap have no neighbour beyond, or one at another distance
    assert np.allclose(back[[*kept, *exact]], curve[[*kept, *exact]])
    assert np.allclose(back[straight], (curve[[k - 1 for k in straight]] + curve[[k + 1 for k in straight]]) / 2)
    holed = curve[kept]
    holed[2] = np.nan  # the point at 4
    back = share.filled_in(holed, kept, 12)
    assert np.isnan(back[3:6]).all() and np.isfinite(np.delete(back, [3, 4, 5], 0)).all()
    assert np.allclose(back[7], (curve[6] + curve[8]) / 2)  # next to a hole it follows the line


def test_a_roll_comes_back_as_it_was(roll, capsys):
    _, folder = roll
    give(folder, "--note", "Made up for a test.")
    assert get(folder) == 0
    said = capsys.readouterr().out
    assert "10 turns, 12 cm2 of papyrus, 0 cm2 of it filled in" in said and "Made up for a test." in said and "to load" not in said
    for t in range(FIRST, FIRST + TURNS):
        was, now = (folder / k / "turns" / f"t{t:03d}" for k in ("roll", "got"))
        a, b = surface(str(was)), surface(str(now))
        assert a.shape == b.shape
        off = np.linalg.norm(a - b, axis=-1)
        assert np.nanmax(off) < 1.0 and np.nanmedian(off) < 0.4  # half a voxel of rounding, and next to nothing for the curve
        lost = np.isfinite(a[..., 0]) & np.isnan(b[..., 0])
        assert not lost.any() or (t == FIRST + 2 and lost.sum() <= 2 * (20 + 40) + 4)  # a hole grows by a point all round at most
        about = json.loads((now / "meta.json").read_text())
        assert about["turn"] == t and about["name"] == f"t{t:03d}" and about["scale"] == [0.5, 0.5] and "whole" not in about
        assert about["area_cm2"] == pytest.approx(share.surface_area(a, 2) * (UM * 1e-4) ** 2, rel=0.02)
        marks = [tifffile.imread(k / "filled.tif") > 0 for k in (was, now)]
        assert (marks[0] == marks[1])[np.isfinite(b[..., 0])].mean() > 0.98 and (not marks[0].any() or not (marks[0] & ~marks[1]).any())
    for name in ("umbilicus.json", "abs_winding.json", "turns.csv"):
        assert (folder / "got" / name).read_text() == (folder / "roll" / name).read_text()
    assert not (folder / "got" / "loading.json").exists()


def test_the_other_commands_take_it_like_the_roll_itself(roll):
    winds, folder = roll
    piece = write(folder / "piece", papyrus(4.25 + 0.01 * np.arange(141), winds, 1.0, HEIGHTS))
    give(folder)
    assert get(folder) == 0
    tables = []
    for name in ("roll", "got"):
        assert where.main([str(folder / name), piece, "--near", "30", "-o", str(folder / f"out_{name}")]) == 0
        with open(folder / f"out_{name}" / "where.csv") as f:
            tables.append(next(csv.DictReader(f)))
    assert float(tables[0]["on_one_sheet"]) == float(tables[1]["on_one_sheet"]) == 1
    for key in ("from_turn", "to_turn"):
        assert float(tables[1][key]) == pytest.approx(float(tables[0][key]), abs=0.005)
    assert float(tables[1]["from_turn"]) == pytest.approx(FIRST + 4.25, abs=0.02)


def test_a_sharply_folded_turn_goes_whole(roll):
    _, folder = roll
    give(folder)
    how = {path.split("/")[2]: json.loads(raw)["whole"] for path, raw in inside(folder).items() if path.endswith("meta.json")}
    assert how.pop(FOLDED) == {"every": 1, "rows": len(HEIGHTS), "columns": COLUMNS}
    assert len(how) == TURNS - 1 and all(k == {"every": 2, "rows": len(HEIGHTS), "columns": COLUMNS} for k in how.values())


def test_what_goes_along(roll):
    _, folder = roll
    about = give(folder, "--note", "Nobody has checked these numbers.")["PHerc0139"]
    held = inside(folder)
    assert {path.split("/")[0] for path in held} == {"PHerc0139"} and len(held) == 5 * TURNS + 6
    text = held["PHerc0139/README.txt"].decode()
    assert all(k in text for k in ("https://bucket/scan.zarr", "Nobody has checked these numbers.", "CC BY-NC 4.0", "detour-get PHerc0139"))
    assert str(folder) not in b"".join(held.values()).decode("latin-1")  # no place on the computer on which the roll was numbered
    assert json.loads(held["PHerc0139/roll.json"])["judge"] == "judge.npz" and "winding_inference" not in json.loads(held["PHerc0139/spiral-inputs.json"])
    (part,) = about["files"]
    raw = (folder / "site" / part["name"]).read_bytes()
    assert part["name"] == "PHerc0139_t007-t016.zip" and part["bytes"] == len(raw) and part["sha256"] == hashlib.sha256(raw).hexdigest()
    with zipfile.ZipFile(folder / "site" / part["name"]) as z:
        assert {k.external_attr >> 16 for k in z.infolist()} == {0o644}  # else unzip would write files that nobody may open
    was = {k: (folder / "site" / k).read_bytes() for k in os.listdir(folder / "site")}
    give(folder, "--note", "Nobody has checked these numbers.")
    assert was == {k: (folder / "site" / k).read_bytes() for k in os.listdir(folder / "site")}  # the same roll makes the same files


def test_large_scrolls_come_in_several_files_and_go_on_where_they_were(roll, monkeypatch, capsys):
    _, folder = roll
    size = sum(map(len, inside(folder).values())) if give(folder) else 0
    shutil.rmtree(folder / "site")
    monkeypatch.setattr(share, "LARGE", size / 3)
    parts = give(folder)["PHerc0139"]["files"]
    assert len(parts) > 2 and sorted(turn for part in parts for turn in part["turns"]) == sorted(os.listdir(folder / "roll" / "turns"))
    assert all(part["bytes"] <= size / 3 for part in parts)
    write_turn, last = share.whole_turn, parts[-1]["turns"][-1]

    def stopped(files, to, um):
        if to.endswith(last):
            raise OSError("no more room")
        write_turn(files, to, um)

    monkeypatch.setattr(share, "whole_turn", stopped)
    assert get(folder) == 1 and "no more room" in capsys.readouterr().err
    assert where.main([str(folder / "got"), "--at", "1", "2", "3"]) == 1 and "no folder that detour-roll has finished" in capsys.readouterr().err
    monkeypatch.setattr(share, "whole_turn", write_turn)
    assert get(folder) == 0
    loaded = [line.split()[1].rstrip(",") for line in capsys.readouterr().err.splitlines() if line.startswith("loading")]
    assert loaded == [parts[0]["name"], parts[-1]["name"]]  # the first one holds what lies beside the turns
    assert sorted(os.listdir(folder / "got" / "turns")) == sorted(os.listdir(folder / "roll" / "turns"))


def test_a_second_scroll_joins_the_list(roll, monkeypatch, capsys):
    _, folder = roll
    give(folder, "--note", "The first one.")
    index = give(folder, "--name", "PHerc0211", "--note", "The second one.")
    assert list(index) == ["PHerc0139", "PHerc0211"]
    capsys.readouterr()
    assert share.get(["--site", str(folder / "site")]) == 0
    said = capsys.readouterr().out
    assert said.index("PHerc0139: 10 turns") < said.index("The first one.") < said.index("PHerc0211: 10 turns") < said.index("The second one.")
    assert said.count("0 MB to load") == 2
    monkeypatch.chdir(folder)
    assert share.get(["PHerc. 211", "--site", "site"]) == 0  # however it is spelled
    assert "The second one." in (folder / "PHerc0211" / "README.txt").read_text()


def test_what_it_refuses(roll, capsys):
    _, folder = roll

    def refused(why, **how):
        assert get(folder, **how) == 1
        assert why in capsys.readouterr().err

    refused("holds no index.json")
    give(folder)
    refused("There are: PHerc0139.", name="PHerc0332")
    (folder / "mine").mkdir()
    (folder / "mine" / "notes.txt").write_text("mine")
    refused("holds something already", out="mine")
    assert (folder / "mine" / "notes.txt").read_text() == "mine" and os.listdir(folder / "mine") == ["notes.txt"]
    path = next((folder / "site").glob("*.zip"))
    raw = path.read_bytes()
    path.write_bytes(raw[:-1] + b"x")
    refused("is not the file that index.json speaks of")
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("PHerc0139/../../outside.txt", "out")
    index = json.loads((folder / "site" / "index.json").read_text())
    index["PHerc0139"]["files"][0]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    (folder / "site" / "index.json").write_text(json.dumps(index))
    refused("which is no part of a numbered scroll", out="again")
    assert not list(folder.rglob("outside.txt"))
    assert share.give([str(folder), "-o", str(folder / "site")]) == 1 and "no folder that detour-roll has finished" in capsys.readouterr().err
    assert share.give([str(folder / "roll"), "-o", str(folder / "site"), "--name", "../up"]) == 1 and "may hold letters" in capsys.readouterr().err
    assert share.get(["PHerc0139", "--site", str(folder / "site"), "--workers", "0"]) == 1 and "at least 1" in capsys.readouterr().err
