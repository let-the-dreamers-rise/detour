"""`detour-book` on an artificial roll with writing on it: pieces of its papyrus and pictures of their ink are put together again."""

import csv
import json
import os
import re

import imagecodecs
import numpy as np
import pytest
import tifffile
from small_roll import CORE, PITCH, axis_at
from test_known_turns import papyrus
from test_missing import FIRST, HEIGHTS, SCAN, STEP, UM

from detour import book
from detour.tifxyz import write_surface

TURNS = range(1, 9)  # the papyrus of the roll, in turns from its inner end: 392 mm of it, 10 mm high
TALL = np.ptp(HEIGHTS) * UM / 1000
APART, WIDE, LINE, LETTER = 48.0, 36.0, 1.25, 1.2  # millimetres from one column to the next, from one line and one letter to the next, and how wide a column is
BEGINS = np.arange(9.0, 392, APART)
SURE = np.random.default_rng(4).uniform(0.5, 1, (40, 40, 40))  # how black each letter is, by column, line and place in the line


def along_mm(place):
    """Millimetres from the left end of the unrolled papyrus, which was the outside of the roll, to a place given in turns from its inner end."""

    def from_inside(place):
        return np.pi * (CORE * place + PITCH * place**2 / 2) * UM / 1000

    return from_inside(TURNS.stop) - from_inside(np.asarray(place))


def place_at(mm):
    """The other way round."""
    places = np.linspace(TURNS.stop, TURNS.start, 8001)
    return np.interp(mm, along_mm(places), places)


def even(outer, inner, step):
    """Places between two others, about `step` voxels apart, in the order in which they are read."""
    ends = along_mm(outer), along_mm(inner)
    return place_at(np.linspace(*ends, round((ends[1] - ends[0]) * 1000 / UM / step) + 1))


def writing(place, down):
    """The ink at places along the papyrus, given in turns, and `down` millimetres from its upper edge: 1 to 255, rows x columns."""
    x = along_mm(place) - BEGINS[0]
    column = np.floor(x / APART).astype(int)
    x, (line, letter) = x - column * APART, (np.floor(a / one).astype(int) for a, one in ((down, LINE), (x - column * APART, LETTER)))
    bump = np.outer(np.sin(np.pi * down / LINE) ** 2, np.where((x < WIDE) & (column >= 0), np.sin(np.pi * x / LETTER) ** 2, 0))
    return np.rint(1 + 254 * bump * SURE[np.maximum(column, 0), line[:, None] + 1, letter]).astype(np.uint8)


def blots(place, down):
    """Worn papyrus without any writing."""
    x = along_mm(place)
    return np.rint(40 + 30 * np.outer(np.sin(1.7 * down), np.sin(0.9 * x) + np.sin(2.3 * x))).clip(1, 255).astype(np.uint8)


WAYS = {
    "as written": lambda a: a,
    "turned": lambda a: a.swapaxes(0, 1),
    "mirrored": lambda a: a[:, ::-1],
    "upside down": lambda a: a[::-1],
}


@pytest.fixture(params=["in", "out"])
def roll(request, tmp_path, monkeypatch):
    """What `detour-roll` writes for a roll, a function that writes a piece of its papyrus with a picture of the ink, and what the catalog holds."""
    folder, winds, catalog = tmp_path / "roll", request.param, {}
    for t in TURNS:
        points = papyrus(even(t + 1, t, STEP) - 1e-9, winds, heights=HEIGHTS[:: 1 if winds == "in" else -1])
        write_surface(points, os.path.join(folder, "turns", f"t{t + FIRST:03d}"), STEP, "roll", f"{SCAN}-map-L0-th0.5.zarr", 1.0, UM, turn=t + FIRST)
    files = {
        "umbilicus": {"control_points": [dict(zip("xyz", (*axis_at(z), z))) for z in (0, 767)]},
        "spiral-inputs": {"volume_uuid": SCAN, "scroll": {"voxel_size_um": UM}},
        "roll": {"scan": "s3://bucket/PHerc0001/volumes/scan.zarr"},
    }
    for name, held in files.items():
        (folder / f"{name}.json").write_text(json.dumps(held))
    monkeypatch.setattr(book, "published_ink", lambda scan, wide: catalog if scan == files["roll"]["scan"] else {})

    def cut(name, *ends, published=False, ink=writing, way=lambda a: a, high=TALL, finer=2.5):
        """A piece that runs between each two of `ends` and leaps from there to the next two, `high` millimetres from the upper edge on."""
        down = np.linspace(0, high, round(high / 0.2) + 1)  # millimetres
        heights = down * 1000 / UM

        def pixels(nodes):
            """Where the pixels of a picture lie between the points of its surface. A published one runs on to where the next point would be."""
            return np.linspace(0, nodes, round(nodes * finer), endpoint=False) if published else np.linspace(0, nodes - 1, round((nodes - 1) * finer) + 1)

        columns = np.concatenate([even(b, a, 2.0) for a, b in zip(ends[-2::-2], ends[::-2])])
        points = papyrus(columns, winds, 1.0, HEIGHTS[0] + heights if winds == "in" else HEIGHTS[-1] - heights)
        where, down = np.interp(pixels(len(columns)), np.arange(len(columns)), columns), pixels(len(down)) * down[1]
        surface, drawn = str(tmp_path / "pieces" / name), str(tmp_path / "ink" / f"{name}.{'jpg' if published else 'tif'}")
        write_surface(way(points), surface, 2.0, "somebody", "map", 1.0)
        os.makedirs(tmp_path / "ink", exist_ok=True)
        page = np.ascontiguousarray(way(ink(where, down)))
        if published:
            catalog[surface] = drawn
            with open(drawn, "wb") as f:
                f.write(imagecodecs.jpeg_encode(page, 97))
        else:
            tifffile.imwrite(drawn, page)

    return tmp_path, cut


def ask(folder, *options, out="book"):
    """What the command writes: the tables, and of every turn the ink, whose reading it is and what is really written there."""
    assert book.main([str(folder / "roll"), "--near", "300", "-o", str(folder / out), *options]) == 0
    tables = []
    for name in ("columns", "readings"):
        with open(folder / out / f"{name}.csv") as f:
            tables.append(list(csv.DictReader(f)))
    turns = {}
    for name in sorted(os.listdir(folder / out / "turns")):
        if not name.endswith("-reading.tif"):
            t = int(name[1:-4]) - FIRST
            ink, whose = (tifffile.imread(folder / out / "turns" / file) for file in (name, name.replace(".tif", "-reading.tif")))
            place = place_at(np.linspace(along_mm(t + 1), along_mm(t), ink.shape[1], endpoint=False))
            turns[t] = ink, whose, place, writing(place, np.arange(ink.shape[0]) / ink.shape[0] * TALL)
    return *tables, turns


def own(folder):
    return "--read", str(folder / "pieces"), str(folder / "ink")


def test_everything_that_was_read_is_in_its_place(roll):
    folder, cut = roll
    cut("published", 3.4, 6.6, published=True)
    cut("inner", 2.2, 3.7)
    cut("outer", 6.3, 7.2, 8.0, 8.5, high=6.0)
    _, readings, turns = ask(folder, "--published", *own(folder))
    assert [(row["name"], row["published"]) for row in readings] == [("published", "True"), ("inner", "False"), ("outer", "False")]
    assert sorted(turns) == [2, 3, 4, 5, 6, 7, 8]
    for ink, whose, place, right in turns.values():
        down = np.arange(ink.shape[0])[:, None] / ink.shape[0] * TALL
        first, second, third = (place > 3.4) & (place < 6.6), (place > 2.2) & (place < 3.4), (place > 6.6) & (place < 7.2) | (place > 8) & (place < 8.5)
        expected = np.where(first, 2, np.where(second, 3, np.where(third & (down < 6), 4, 1)))
        edge = 0.03  # a surface ends at one of its points
        sure = np.all([np.abs(place - end) > edge for end in (2.2, 3.4, 6.6, 7.2, 8.0, 8.5)], 0) & ((np.abs(down - 6) > 0.3) | ~third)
        assert (whose == expected)[np.broadcast_to(sure, whose.shape)].mean() > 0.999
        assert (ink > 0).sum() == (whose > 1).sum() and not ink[whose < 2].any()
        off = np.abs(ink.astype(int) - right)[(whose > 1) & sure]
        assert off.mean() < 4 and np.percentile(off, 99) < 20


@pytest.mark.parametrize("way", [*WAYS][1:])
def test_a_piece_lies_right_however_its_grid_lies(roll, way):
    folder, cut = roll
    cut("piece", 3.2, 5.7, way=WAYS[way])
    _, _, turns = ask(folder, *own(folder))
    for ink, whose, _, right in turns.values():
        off = np.abs(ink.astype(int) - right)[whose > 1]
        assert len(off) > 0.1 * whose.size and off.mean() < 4 and np.percentile(off, 99) < 20


def test_the_columns_are_the_pages(roll, capsys):
    folder, cut = roll
    cut("most", 1, 4.3, published=True)
    cut("rest", 4.6, 9)
    columns, readings, turns = ask(folder, "--published", *own(folder))
    assert [row["column"] for row in columns] == [str(k + 1) for k in range(len(BEGINS))]
    begins = place_at(BEGINS)
    lead = book.LEAD * 1.5 / along_mm(8.5)  # no column begins further from its page's edge than this many turns
    assert float(columns[0]["from_turn"]) - FIRST == TURNS.stop and float(columns[-1]["to_turn"]) - FIRST == pytest.approx(TURNS.start, abs=1e-3)
    for k, row in enumerate(columns):
        assert k == 0 or -0.01 < float(row["from_turn"]) - FIRST - begins[k] < 0.05 + lead
        picture = imagecodecs.imread(folder / "book" / row["file"])
        assert picture.shape[:2] == (max(ink.shape[0] for ink, *_ in turns.values()), pytest.approx(float(row["width_mm"]) / 1000 / (UM * STEP / book.FINE) * 1e6, rel=0.01))
    assert float(columns[1]["width_mm"]) == pytest.approx(APART, rel=0.05)
    area = {name: sum(float(row[name]) for row in columns) for name in ("papyrus_cm2", "published_cm2", "elsewhere_cm2", "unread_cm2")}
    assert area["papyrus_cm2"] == pytest.approx(area["published_cm2"] + area["elsewhere_cm2"] + area["unread_cm2"], abs=0.02)
    whole = [along_mm(a) - along_mm(b) for a, b in ((1, 4.3), (4.6, 9), (4.3, 4.6))]
    assert [area[name] for name in ("published_cm2", "elsewhere_cm2", "unread_cm2")] == pytest.approx([mm * TALL / 100 for mm in whole], rel=0.05, abs=0.3)
    assert [float(row["area_cm2"]) for row in readings] == pytest.approx([area["published_cm2"], area["elsewhere_cm2"]], rel=0.005)
    raw = (folder / "book" / "book.pdf").read_bytes()
    assert int(re.search(rb"/Count (\d+)", raw)[1]) == 1 + len(columns) and b"(Column 8) Tj" in raw and b"PHerc. 0001" in raw
    assert f"{len(columns)} columns of writing, one every 4.8 cm" in capsys.readouterr().out


def test_the_page_of_a_column_shows_it(roll):
    folder, cut = roll
    cut("all", 1, 9)
    columns, _, _ = ask(folder, *own(folder))
    borders = np.arange(TURNS.stop, TURNS.start - 1, -1)
    turn_ends = -borders - FIRST, along_mm(borders)  # between them, turns are counted in even steps
    for row in columns[1:-1]:
        picture = imagecodecs.imread(folder / "book" / row["file"]).astype(float).mean(-1)
        ends = np.interp([-float(row[name]) for name in ("from_turn", "to_turn")], *turn_ends)
        place = place_at(np.linspace(*ends, picture.shape[1]))
        right = book.BLACK[writing(place, np.arange(picture.shape[0]) / picture.shape[0] * TALL)]
        assert np.corrcoef(right.ravel()[::7], picture.ravel()[::7])[0, 1] < -0.97
        blank = along_mm(place) - ends[0] < book.LEAD - 1.5
        assert picture[:, blank].min() > 180 > picture[:, ~blank].min() + 100


def test_without_columns_every_turn_is_a_page(roll, capsys):
    folder, cut = roll
    cut("inner", 2.1, 3.9, ink=blots)
    cut("outer", 6.1, 6.9, ink=blots)
    columns, _, turns = ask(folder, *own(folder))
    assert [int(row["column"]) - FIRST for row in columns] == sorted(turns, reverse=True) == [6, 5, 4, 3, 2]
    assert [row["file"] for row in columns] == [f"pages/t{t + FIRST:03d}.jpg" if t in (2, 3, 6) else "" for t in (6, 5, 4, 3, 2)]
    assert sorted(os.listdir(folder / "book" / "pages")) == [f"t{t + FIRST:03d}.jpg" for t in (2, 3, 6)]
    assert "No even row of columns" in capsys.readouterr().out


def test_the_published_reading_goes_first(roll):
    folder, cut = roll
    cut("a", 3, 6, ink=blots)
    cut("b", 4.2, 4.8, published=True)
    _, readings, turns = ask(folder, "--published", *own(folder))
    _, whose, place, _ = turns[4]
    assert set(np.unique(whose[:, (place > 4.25) & (place < 4.75)])) == {2} and set(np.unique(whose[:, (place < 4.15) | (place > 4.85)])) == {3}
    assert [row["turns"] for row in readings] == [str(FIRST + 4), ";".join(str(FIRST + t) for t in (3, 4, 5))]


def spoil(folder, name, change):
    path = folder / name
    path.write_text(json.dumps(json.loads(path.read_text()) | change))


def move(surface):
    """Moves a surface out of the roll."""
    for axis in "xy":
        path = surface / f"{axis}.tif"
        tifffile.imwrite(path, tifffile.imread(path) + 500)


@pytest.mark.parametrize(
    "said, spoiled",
    [
        ("does not have the shape", lambda folder: tifffile.imwrite(folder / "ink" / "piece.tif", np.ones((50, 60), np.uint8))),
        ("no picture in shades of grey", lambda folder: tifffile.imwrite(folder / "ink" / "piece.tif", np.ones((50, 60, 3), np.uint8))),
        ("holds no picture that is named like", lambda folder: os.rename(folder / "ink" / "piece.tif", folder / "ink" / "other.tif")),
        ("Nothing that was read lies on the turns", lambda folder: move(folder / "pieces" / "piece")),
        ("in the voxels of scan 20250101000000", lambda folder: spoil(folder, "pieces/piece/meta.json", {"coordinates": {"volume_uuid": "20250101000000"}})),
        ("roll.json", lambda folder: os.remove(folder / "roll" / "roll.json")),
    ],
)
def test_what_does_not_fit_is_refused(roll, said, spoiled, capsys):
    folder, cut = roll
    cut("piece", 3, 4)
    spoiled(folder)
    assert book.main([str(folder / "roll"), "-o", str(folder / "book"), *own(folder)]) != 0
    assert re.search(said, capsys.readouterr().err)


def test_nothing_to_read_is_refused(roll, capsys):
    folder, _ = roll
    assert book.main([str(folder / "roll"), "-o", str(folder / "book"), "--published"]) == 1
    assert "holds no picture of ink" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        book.main([str(folder / "roll"), "-o", str(folder / "book")])
    assert "--published" in capsys.readouterr().err
