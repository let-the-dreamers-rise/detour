import csv
import json
import re

import numpy as np
import pytest
import tifffile
from small_roll import CORE, PITCH, TURNS, axis_at
from test_known_turns import AWAY, HEIGHTS, papyrus, write

from detour import numbered, where

SCAN = "20260102150214"
FIRST = 7  # number of the innermost turn
UM = 100.0  # size of a voxel. The turns are 9 voxels apart


@pytest.fixture(params=["in", "out"])
def roll(request, tmp_path):
    """What `detour-roll` writes for a roll whose turns were numbered right, and a function that writes pieces of its sheet."""
    folder, winds = tmp_path / "roll", request.param
    for t in range(TURNS):
        write(folder / "turns" / f"t{t + FIRST:03d}", papyrus(np.linspace(t, t + 1, 181)[:-1], winds), turn=t + FIRST)
    files = {
        "umbilicus": {"control_points": [dict(zip("xyz", (*axis_at(z), z))) for z in (0, 767)]},
        "spiral-inputs": {"volume_uuid": SCAN, "scroll": {"voxel_size_um": UM}},
        "abs_winding": {"coordinates": {"volume_uuid": SCAN, "scale_factor": 1.0}, "collections": {}},
        "roll": {"scan": "address of the scan", "heights": [int(HEIGHTS[0]), int(HEIGHTS[-1])]},
    }
    for name, held in files.items():
        (folder / f"{name}.json").write_text(json.dumps(held))

    def cut(folder, along, change=lambda points: points, heights=HEIGHTS, **meta):
        """A piece `along` the sheet, in turns from its inner end."""
        return write(tmp_path / folder, change(papyrus(along, winds, AWAY, heights)), **meta)

    return winds, tmp_path, cut


def ask(folder, *options, near="300"):
    """The table that the command writes, by the pieces' names."""
    assert where.main([str(folder / "roll"), *options, "--near", near, "-o", str(folder / "out")]) == 0
    with open(folder / "out" / "where.csv") as f:
        return {row["piece"]: row for row in csv.DictReader(f)}


def numbers(row, *names):
    return [float(row[name]) for name in names]


SHORT, LONG = 4.25 + 0.01 * np.arange(41), 2.3 + 0.01 * np.arange(601)
WAYS = {
    "as written": lambda p: p,
    "turned": lambda p: p.transpose(1, 0, 2),
    "mirrored": lambda p: p[:, ::-1],
    "upside down": lambda p: p[::-1],
}


@pytest.mark.parametrize("way", WAYS)
def test_a_piece_gets_its_turns_however_its_grid_lies(roll, way, capsys):
    _, folder, cut = roll
    table = ask(folder, cut("short", SHORT, WAYS[way]), cut("long", LONG, WAYS[way]))
    assert numbers(table["short"], "from_turn", "to_turn") == pytest.approx([FIRST + 4.25, FIRST + 4.65], abs=0.01)
    assert numbers(table["long"], "from_turn", "to_turn") == pytest.approx([FIRST + 2.3, FIRST + 8.3], abs=0.01)
    for row in table.values():
        assert numbers(row, "on_one_sheet", "elsewhere", "no_turn_near", "beyond") == [1, 0, 0, 0] and row["by_turns"] == ""
    said = capsys.readouterr().out
    assert re.search(r"short: \d\.\d cm2\n    100% on one sheet, turn 11\.2[56] to 11\.6[56]\n", said) and "elsewhere" not in said


def test_holes_do_not_part_a_piece(roll):
    _, folder, cut = roll

    def torn(points):
        points = points.copy()
        points[:, 250:290] = np.nan  # no point is left between the two halves
        points[5:9, 100:140] = np.nan
        return points

    row = ask(folder, cut("torn", LONG, torn))["torn"]
    assert numbers(row, "from_turn", "to_turn", "on_one_sheet") == pytest.approx([FIRST + 2.3, FIRST + 8.3, 1], abs=0.01)


@pytest.mark.parametrize("by", [1, -2])
def test_it_says_where_a_piece_leaves_its_sheet(roll, by, capsys):
    winds, folder, cut = roll
    slid = SHORT + by * (np.arange(41) >= 30)
    row = ask(folder, cut("slid", slid))["slid"]
    assert numbers(row, "on_one_sheet", "elsewhere", "by_turns") == pytest.approx([30 / 41, 11 / 41, by], abs=1e-3)
    assert numbers(row, "from_turn", "to_turn") == pytest.approx([FIRST + 4.25, FIRST + 4.54], abs=0.01), "of the part on that sheet"
    leaves = numbers(row, "leaves_x", "leaves_y", "leaves_z")
    assert np.linalg.norm(papyrus(slid[30:31], winds, AWAY)[:, 0] - leaves, axis=1).min() < 0.01
    assert f"27% elsewhere, mostly {abs(by)} turn{'s' * (by < -1)} further {'out' if by > 0 else 'in'}. It leaves the sheet near" in capsys.readouterr().out


def test_a_sheet_that_was_counted_twice_shows_too(roll):
    _, folder, cut = roll
    for t in range(FIRST + 5, FIRST + TURNS):
        meta = folder / "roll" / "turns" / f"t{t:03d}" / "meta.json"
        meta.write_text(json.dumps({"turn": t + 1}))
    row = ask(folder, cut("long", LONG))["long"]
    assert numbers(row, "on_one_sheet", "elsewhere", "by_turns") == pytest.approx([331 / 601, 270 / 601, -1], abs=0.01)


def test_the_same_papyrus_twice(roll, capsys):
    _, folder, cut = roll
    table = ask(folder, cut("a", SHORT), cut("b", SHORT + 0.2), cut("c", SHORT + 1))
    assert [table[k]["same_as"] for k in "abc"] == ["b", "a", ""]
    assert numbers(table["a"], "same_share") + numbers(table["b"], "same_share") == pytest.approx([0.5, 0.5], abs=0.04)
    said = capsys.readouterr().out
    assert "% the same papyrus as b" in said and "same papyrus as c" not in said


def test_places_without_a_turn_and_heights_without_numbers(roll, capsys):
    _, folder, cut = roll
    far = papyrus(TURNS - 1 + 0.01 * np.arange(41), "in", 30.0)
    table = ask(
        folder,
        cut("half", SHORT, lambda p: np.where(np.arange(len(p))[:, None, None] % 2, p, far), heights=HEIGHTS),
        cut("above", SHORT + 1, heights=HEIGHTS + 100),
        write(folder / "away", far),
        cut("higher", SHORT, heights=HEIGHTS + 400),
        near="200",
    )
    assert numbers(table["half"], "on_one_sheet", "no_turn_near") == [0.5, 0.5]
    assert numbers(table["above"], "on_one_sheet", "beyond") == [1, 0.5]
    assert numbers(table["away"], "no_turn_near") == [1] and numbers(table["higher"], "beyond") == [1]
    assert not table["away"]["from_turn"] and not table["higher"]["from_turn"]
    half, above, away, higher = re.split(r"\n(?! )", capsys.readouterr().out.strip())
    assert re.search(r"cm2\n    50% on one sheet, .*\n    50% with no turn near$", half)
    assert "50% of it at heights that were numbered. Of that part\n    100% on one sheet" in above
    assert away.endswith("cm2, no numbered turn near") and higher.endswith("cm2, at heights that were not numbered")


def test_the_marks_carry_the_fitter_s_numbers(roll):
    winds, folder, cut = roll
    ask(folder, cut("long", LONG), cut("slid", SHORT + (np.arange(41) >= 30)))
    marks = json.loads((folder / "out" / "abs_winding.json").read_text())
    assert marks["coordinates"] == {"volume_uuid": SCAN, "scale_factor": 1.0}
    long, slid = ([[*m["p"], m["wind_a"]] for m in c["points"].values()] for c in marks["collections"].values())
    x, y, z, number = np.array(long).T
    dx, dy = np.array([x, y]) - axis_at(z)
    round_it = (np.arctan2(dy, dx) / (2 * np.pi) if winds == "out" else 0.5 - np.arctan2(dy, dx) / (2 * np.pi)) % 1
    along = (2 * (np.hypot(dx, dy) - AWAY) - CORE) / PITCH  # turns from the inner end, by how far out the point lies
    wrong = number + round_it - along
    assert np.ptp(wrong) < 0.25, "the radius of the fitter's spiral grows evenly with number and angle"
    assert np.median(wrong) == pytest.approx(FIRST + (1 if winds == "out" else 0.5), abs=0.1)
    assert 6 * where.MARKS * 6 < len(long) < 6 * where.MARKS * 9
    slid = np.array(slid)
    ends = papyrus(SHORT[[0, 29]], winds, AWAY)
    apart = np.linalg.norm(slid[:, None, None, :2] - ends[None, ..., :2], axis=-1)
    assert apart.min() > 7, "marks keep away from the edges and from where the piece leaves its sheet"


def test_pieces_in_a_folder_and_of_another_size(roll):
    _, folder, cut = roll
    cut("pieces/one", SHORT, name="w041")
    cut("pieces/two", SHORT + 1, lambda p: p / 2, coordinates={"volume_uuid": SCAN, "scale_factor": 0.5})
    cut("w043/mesh/x.tifxyz", SHORT + 2)
    table = ask(folder, str(folder / "pieces"), str(folder / "w043" / "mesh"))
    assert [float(table[name]["from_turn"]) for name in ("w041", "two", "w043")] == pytest.approx(FIRST + 4.25 + np.arange(3), abs=0.01)
    areas = [float(row["area_cm2"]) for row in table.values()]
    assert areas == sorted(areas) and areas[0] > 0.5 * areas[2]
    cut("small", SHORT, lambda p: p / 2)
    assert float(ask(folder, str(folder / "small"), "--scale", "2")["small"]["from_turn"]) == pytest.approx(FIRST + 4.25, abs=0.01)


def test_a_piece_whose_files_are_packed_as_the_team_s_newer_ones(roll):
    _, folder, cut = roll
    plain, packed = cut("plain", SHORT), cut("packed", SHORT)
    for axis in "xyz":
        tifffile.imwrite(f"{packed}/{axis}.tif", tifffile.imread(f"{plain}/{axis}.tif"), compression="lzw", predictor=3, tile=(16, 16))
    plain, packed = (ask(folder, piece) for piece in (plain, packed))
    assert packed == {"packed": plain["plain"] | {"piece": "packed"}}


def test_a_piece_on_the_web(roll, monkeypatch):
    _, folder, cut = roll
    here = cut("20260108-on-20260102150214-2.399um.tifxyz", SHORT)

    def download(url):
        with open(url.replace("https://bucket", str(folder)), "rb") as f:
            return f.read()

    monkeypatch.setattr(numbered, "download", download)
    assert ask(folder, here.replace(str(folder), "https://bucket")) == ask(folder, here)


def test_the_published_pieces_are_taken_by_themselves(roll, monkeypatch, capsys):
    _, folder, cut = roll
    pieces, asked = [cut(f"{name}/mesh/x.tifxyz", SHORT + k) for k, name in enumerate(("w041", "w042", "mine"))], []
    monkeypatch.setattr(where, "published", lambda scan: asked.append(scan) or pieces[:2])
    assert list(ask(folder, "--published")) == ["w041", "w042"]
    assert list(ask(folder, pieces[2], "--published")) == ["mine", "w041", "w042"]
    assert asked == ["address of the scan"] * 2
    monkeypatch.setattr(where, "published", lambda scan: [])
    assert where.main([str(folder / "roll"), pieces[2], "--published"]) == 1
    assert "holds no published surface in the voxels of address of the scan" in capsys.readouterr().err


def test_single_points(roll, capsys):
    winds, folder, _ = roll
    x, y, z = papyrus(np.array([5.5]), winds, AWAY)[3, 0]
    assert where.main([str(folder / "roll"), "--near", "300", "--at", str(x), str(y), str(z), "--at", "150", "146", "100"]) == 0
    on, off = capsys.readouterr().out.splitlines()
    assert re.search(r"turn 12\.5[01], \d+ µm from its surface", on) and off.endswith("no turn within 300 µm")


def test_what_it_refuses(roll, capsys):
    _, folder, cut = roll
    other = cut("other", SHORT, coordinates={"volume_uuid": "20250728140407", "scale_factor": 1.0})
    named = cut("20260108-on-20250728140407-9.362um.tifxyz", SHORT)
    (folder / "nothing").mkdir()
    for piece, why in ((other, "scan 20250728140407"), (named, "scan 20250728140407"), (str(folder / "nothing"), "holds no tifxyz surface")):
        assert where.main([str(folder / "roll"), piece]) == 1
        assert why in capsys.readouterr().err
    assert where.main([str(folder / "roll"), cut("higher", SHORT, heights=HEIGHTS + 400)]) == 1
    assert f"has numbered, {HEIGHTS[0]:.0f} to {HEIGHTS[-1]:.0f}" in capsys.readouterr().err
    assert where.main([str(folder), "--at", "1", "2", "3"]) == 1
    assert "is no folder that detour-roll has finished" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        where.main([str(folder / "roll")])
