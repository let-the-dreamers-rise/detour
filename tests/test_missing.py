import csv
import json
import os
import re

import numpy as np
import pytest
import tifffile
from small_roll import CORE, PITCH, axis_at
from test_known_turns import papyrus

from detour import where
from detour.axis import load_axis
from detour.missing import BESIDE, CLOSE, EVERY, GAPS, OVERLAP, missing_in_words, spans
from detour.numbered import Turns, surface
from detour.tifxyz import write_surface

SCAN, UM = "20260102150214", 100.0  # a voxel is a tenth of a millimetre, and the turns are nine of them apart
STEP = 0.75  # voxels between two points of a turn, as `detour-roll` writes it
HEIGHTS = np.arange(10, 110, STEP)
TURNS = range(3, 7)
FIRST = 40  # how much larger the turns' numbers are than theirs in the artificial roll


def spaced(begin, end, winds, step=STEP, away=0.0, heights=HEIGHTS):
    """The papyrus between two places, in turns from its inner end, with its columns `step` voxels apart and in the order in which it runs outwards."""
    long = (CORE + PITCH * (begin + end + 1) / 2) / 2 * 2 * np.pi * (end - begin)
    return papyrus(np.linspace(begin, end - 1e-9, round(long / step) + 1), winds, away, heights)


@pytest.fixture(params=["in", "out"])
def roll(request, tmp_path):
    """What `detour-roll` writes for four turns of a roll, and a function that writes a piece of their papyrus."""
    folder, winds = tmp_path / "roll", request.param
    for t in TURNS:
        points = spaced(t, t + 1, winds)[:, :: 1 if winds == "out" else -1]
        filled = np.arange(len(points))[:, None] < 20
        name = os.path.join(folder, "turns", f"t{t + FIRST:03d}")
        write_surface(points, name, STEP, "roll", f"{SCAN}-map-L0-th0.5.zarr", 1.0, UM, filled=filled & np.isfinite(points[..., 0]), turn=t + FIRST)
    files = {
        "umbilicus": {"control_points": [dict(zip("xyz", (*axis_at(z), z))) for z in (0, 767)]},
        "spiral-inputs": {"volume_uuid": SCAN, "scroll": {"voxel_size_um": UM}},
        "abs_winding": {"coordinates": {"volume_uuid": SCAN, "scale_factor": 1.0}, "collections": {}},
        "roll": {"heights": [HEIGHTS[0], HEIGHTS[-1]]},
    }
    for name, held in files.items():
        (folder / f"{name}.json").write_text(json.dumps(held))

    def cut(name, *ends, change=lambda points: points, heights=HEIGHTS):
        """A piece that runs between each two of `ends` and leaps from there to the next two."""
        points = np.concatenate([spaced(a, b, winds, 2.0, 1.0, heights) for a, b in zip(ends[::2], ends[1::2])], 1)
        write_surface(change(points), str(tmp_path / name), 2.0, "somebody", "map", 1.0)
        return str(tmp_path / name)

    return tmp_path, cut


def with_empty_rows(turn, above, below):
    """Adds rows that hold nothing to the files of a turn, as some have whose outermost rows held only single points."""
    for path in turn.glob("*.tif"):
        page = tifffile.imread(path)
        tifffile.imwrite(path, np.pad(page, ((above, below), (0, 0)), constant_values=0 if path.stem == "filled" else -1))


def ask(folder, *pieces, out="out"):
    """The table that the command writes, by the numbers that the turns have in the artificial roll."""
    assert where.main([str(folder / "roll"), *pieces, "--near", "300", "-o", str(folder / out), "--missing"]) == 0
    with open(folder / out / "missing.csv") as f:
        table = {int(row.pop("turn")) - FIRST: row for row in csv.DictReader(f)}
    return {t: {k: v if k in ("pieces", "surface") else float(v or "nan") for k, v in row.items()} for t, row in table.items()}


def shares(table):
    return [row["missing_cm2"] / row["area_cm2"] for row in table.values()]


def test_the_papyrus_between_two_pieces(roll, capsys):
    folder, cut = roll
    table = ask(folder, cut("a", 3, 4.4), cut("b", 4.7, 7))
    assert shares(table) == pytest.approx([0, 0.3, 0, 0], abs=0.01) and [row["pieces"] for row in table.values()] == ["a", "a;b", "b", "b"]
    gap = table[4]
    assert [gap["from_turn"], gap["to_turn"]] == pytest.approx([FIRST + 4.4, FIRST + 4.7], abs=0.01)
    assert [gap["from_z"], gap["to_z"]] == pytest.approx([HEIGHTS[0], HEIGHTS[-1]], abs=EVERY * STEP)
    assert gap["filled_cm2"] == pytest.approx(gap["missing_cm2"] * 20 / len(HEIGHTS), rel=0.02)
    assert os.listdir(folder / "out" / "missing") == ["t044"] and gap["surface"] == str(folder / "out" / "missing" / "t044")
    assert not any(table[t]["surface"] for t in (3, 5, 6))
    said = capsys.readouterr().out
    assert re.search(r"Missing: \d\.\d of \d\d\.\d cm2 lie on none of these pieces\n +turn 44\.(39|40|41) to 44\.(69|70|71): \d\.\d cm2, beside a, b$", said.strip())


def test_its_surface_is_cut_from_the_turn_and_reaches_onto_the_pieces(roll):
    folder, cut = roll
    row = ask(folder, cut("a", 3, 4.4), cut("b", 4.7, 7))[4]
    turns = Turns(str(folder / "roll" / "turns"), load_axis(str(folder / "roll" / "umbilicus.json")), 1.0, (0, np.inf))
    part, marks = surface(row["surface"]), tifffile.imread(f"{row['surface']}/filled.tif")
    seen = np.isfinite(part[..., 0])
    _, place, off, turn = turns.look_up(part[seen], 1.0)
    assert off.max() < 0.01 and (turn == 4 + FIRST).all()
    beside = OVERLAP / UM / (STEP * tifffile.imread(folder / "roll" / "turns" / "t044" / "x.tif").shape[1])  # as a share of the turn
    assert [place.min(), place.max()] == pytest.approx([row["from_turn"] - beside, row["to_turn"] + beside], abs=0.01)
    z = part[..., 2]
    assert [z[seen].min(), z[seen].max()] == pytest.approx([HEIGHTS[0], HEIGHTS[-1]], abs=STEP)
    clear = seen & (abs(z - HEIGHTS[20]) > STEP)
    np.testing.assert_array_equal(marks[clear] == 255, z[clear] < HEIGHTS[20])
    with open(f"{row['surface']}/meta.json") as f:
        meta = json.load(f)
    assert meta["coordinates"] == {"volume_uuid": SCAN, "scale_factor": 1.0} and meta["turn"] == 4 + FIRST and meta["scale"] == [1 / STEP] * 2
    assert meta["missing_cm2"] == pytest.approx(row["missing_cm2"], abs=1e-3) and meta["true_to_size"] > 0.99
    assert meta["area_cm2"] == pytest.approx((place.max() - place.min()) * row["area_cm2"], rel=0.02)


def test_a_turn_with_empty_rows_at_its_edge(roll):
    folder, cut = roll
    pieces, told = (cut("a", 3, 4.4), cut("b", 4.7, 7)), ("missing_cm2", "filled_cm2", "from_turn", "to_turn", "from_z", "to_z")
    before = ask(folder, *pieces)[4]
    with_empty_rows(folder / "roll" / "turns" / "t044", 3 * EVERY, 2 * EVERY)
    row = ask(folder, *pieces, out="again")[4]
    assert [row[name] for name in told] == [before[name] for name in told]
    z, marks = surface(row["surface"])[..., 2], tifffile.imread(f"{row['surface']}/filled.tif")
    clear = np.isfinite(z) & (abs(z - HEIGHTS[20]) > STEP)
    np.testing.assert_array_equal(marks[clear] == 255, z[clear] < HEIGHTS[20])


def test_with_the_missing_part_nothing_is_missing(roll, capsys):
    folder, cut = roll
    pieces = cut("a", 3, 4.4), cut("b", 4.7, 7)
    ask(folder, *pieces)
    assert sum(shares(ask(folder, *pieces, str(folder / "out" / "missing"), out="again"))) == 0
    assert re.search(r"\nNothing is missing: these pieces cover all \d\d\.\d cm2 of the numbered turns\.$", capsys.readouterr().out.strip())
    assert not (folder / "again" / "missing").exists()


def test_the_piece_that_covers_most_of_a_turn_is_named_first(roll):
    folder, cut = roll
    table = ask(folder, cut("least", 4, 4.015), cut("less", 3.5, 4.3), cut("most", 4.35, 5.5))
    assert table[4]["pieces"] == "most;less", "a piece that covers less than a tenth of a square centimetre is not named"
    alone = ask(folder, cut("least", 4, 4.1, heights=HEIGHTS[HEIGHTS < 28]), out="alone")[4]
    assert 0.03 < alone["area_cm2"] - alone["missing_cm2"] < 0.1 and alone["pieces"] == "least", "unless no other piece is there"


def test_a_piece_covers_the_turn_that_it_slid_onto(roll, capsys):
    folder, cut = roll
    table = ask(folder, cut("slid", 3, 4.5, 5.5, 7))
    assert shares(table) == pytest.approx([0, 0.5, 0.5, 0], abs=0.01)
    assert [table[4]["from_turn"], table[4]["to_turn"]] == pytest.approx([FIRST + 4.5, FIRST + 5], abs=0.01)
    assert [table[5]["from_turn"], table[5]["to_turn"]] == pytest.approx([FIRST + 5, FIRST + 5.5], abs=0.01)
    whole = table[4]["missing_cm2"] + table[5]["missing_cm2"]
    said = re.findall(r"\n +turn (\S+) to (\S+): (\S+) cm2, beside slid\b", capsys.readouterr().out)
    assert len(said) == 1, "a gap that goes on from turn to turn is one gap"
    assert [float(v) for v in said[0]] == pytest.approx([FIRST + 4.5, FIRST + 5.5, whole], abs=0.06)


def test_turns_and_heights_that_no_piece_reaches(roll, capsys):
    folder, cut = roll
    table = ask(folder, cut("low", 4, 5, heights=HEIGHTS[HEIGHTS < 60]))  # its first and last points lie on the edges of other turns
    assert shares(table) == pytest.approx([1, 0.5, 1, 1], abs=EVERY / len(HEIGHTS))
    assert [table[4]["from_z"], table[4]["to_z"]] == pytest.approx([60, HEIGHTS[-1]], abs=EVERY * STEP)
    assert [os.path.relpath(row["surface"], folder) for row in table.values()] == [
        os.path.join(*("out", "missing") if t == 4 else ("roll", "turns"), f"t{t + FIRST:03d}") for t in TURNS
    ]
    assert os.listdir(folder / "out" / "missing") == ["t044"], "a whole turn is not written again"
    assert "\n    none lies on turns 43, 45 to 46\n" in capsys.readouterr().out


def test_small_holes_and_slits_do_not_count(roll):
    folder, cut = roll

    def torn(points):
        points = points.copy()
        points[:, 300 : 300 + int(2 * CLOSE / UM / 2) - 1] = np.nan  # as wide as may be
        points[100:125, 500:510] = np.nan  # wide enough, but not large enough: 2 by 1.9 mm
        points[30:97, 700:725] = np.nan  # 5 by 5 mm. Rows are closer to each other than columns
        return points

    table = ask(folder, cut("torn", 3, 7, change=torn))
    assert sum(row["missing_cm2"] for row in table.values()) == pytest.approx(0.26, abs=0.03) and sum(s > 0 for s in shares(table)) == 1


def test_what_it_needs(roll):
    folder, cut = roll
    for wrong in ([cut("a", 3, 4), "--missing"], ["--at", "1", "2", "3", "-o", str(folder / "out"), "--missing"]):
        with pytest.raises(SystemExit):
            where.main([str(folder / "roll"), *wrong])


def test_many_gaps_and_many_pieces_are_told_in_few_words():
    def row(turn, missing, *pieces, begin=0.2, end=0.6):
        return {"turn": turn, "area_cm2": 9.0, "missing_cm2": missing, "from_turn": turn + begin, "to_turn": turn + end, "surface": "s", "pieces": pieces}

    names = [f"p{k}" for k in range(BESIDE + 2)]
    rows = [row(2, 1.0, "z", end=1.01), row(3, 4.0, *names, begin=0), *(row(t, 0.1 * t, "z") for t in range(5, 6 + GAPS)), row(30, 9.0), row(31, 9.0)]
    said = missing_in_words(rows).split("\n    ")
    assert said[1:3] == ["none lies on turns 30 to 31", f"turn 2.20 to 3.60: 5.0 cm2, beside {', '.join(names[:BESIDE])} and 3 more"]
    assert said[3:] == [*(f"turn {t}.20 to {t}.60: {0.1 * t:.1f} cm2, beside z" for t in range(5 + GAPS, 6, -1)), "2 smaller gaps"]


def test_spans():
    assert [spans(n) for n in ([5], [5, 6], [1, 2, 3, 7, 9, 10])] == ["5", "5 to 6", "1 to 3, 7, 9 to 10"]
