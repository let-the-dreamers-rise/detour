"""`detour-book` on an artificial roll with writing on it: pieces of its papyrus and pictures of their ink are put together again."""

import csv
import json
import os
import re

import imagecodecs
import numpy as np
import pytest
import tifffile
from scipy.spatial import cKDTree
from small_roll import CORE, PITCH, axis_at
from test_known_turns import papyrus
from test_missing import FIRST, HEIGHTS, SCAN, STEP, UM, with_empty_rows

from detour import book
from detour.lettering import letters
from detour.numbered import surface
from detour.tifxyz import surface_area, write_surface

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


def written(place, down):
    """The ink at places on the papyrus, each given in turns along it and in millimetres from its upper edge: 1 to 255."""
    x = along_mm(place) - BEGINS[0]
    column = np.floor(x / APART).astype(int)
    x, (line, letter) = x - column * APART, (np.floor(a / one).astype(int) for a, one in ((down, LINE), (x - column * APART, LETTER)))
    bump = np.sin(np.pi * down / LINE) ** 2 * np.where((x < WIDE) & (column >= 0), np.sin(np.pi * x / LETTER) ** 2, 0)
    return np.rint(1 + 254 * bump * SURE[np.maximum(column, 0), line + 1, letter]).astype(np.uint8)


def writing(place, down):
    """The ink at all of these places along the papyrus in all of these heights, rows x columns."""
    return written(place, down[:, None])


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


def page_of(folder, row):
    """The points of a page's surface and its picture, less what stands at its foot."""
    points = surface(str(folder / "book" / row["surface"]))
    picture = imagecodecs.imread(folder / "book" / row["file"])
    rows, columns = ((n - 1) * book.FINE + 1 for n in points.shape[:2])
    assert picture.shape[0] > rows and picture.shape[1] >= columns and (picture[: rows - 8, columns + 8 :] > 250).all()
    return points, picture[:rows, :columns]


def test_the_columns_are_the_pages(roll, capsys):
    folder, cut = roll
    cut("most", 1, 4.3, published=True)
    cut("rest", 4.6, 9)
    columns, readings, _ = ask(folder, "--published", *own(folder))
    names = [f"column_{k + 1:02d}" for k in range(len(BEGINS))]
    assert [(row["column"], row["surface"], row["file"]) for row in columns] == [(str(int(name[-2:])), f"pages/{name}.tifxyz", f"pages/{name}.jpg") for name in names]
    begins = place_at(BEGINS)
    lead = book.LEAD * 1.5 / along_mm(8.5)  # no column begins further from its page's edge than this many turns
    assert float(columns[0]["from_turn"]) - FIRST == TURNS.stop and float(columns[-1]["to_turn"]) - FIRST == pytest.approx(TURNS.start, abs=1e-3)
    for k, row in enumerate(columns):
        assert k == 0 or -0.01 < float(row["from_turn"]) - FIRST - begins[k] < 0.05 + lead
        points, _ = page_of(folder, row)
        assert (np.array(points.shape[:2]) - 1) * STEP * UM / 1000 == pytest.approx([TALL, float(row["width_mm"])], abs=0.2)
    assert float(columns[1]["width_mm"]) == pytest.approx(APART, rel=0.05)
    area = {name: sum(float(row[name]) for row in columns) for name in ("papyrus_cm2", "published_cm2", "elsewhere_cm2", "unread_cm2")}
    assert area["papyrus_cm2"] == pytest.approx(area["published_cm2"] + area["elsewhere_cm2"] + area["unread_cm2"], abs=0.02)
    whole = [along_mm(a) - along_mm(b) for a, b in ((1, 4.3), (4.6, 9), (4.3, 4.6))]
    assert [area[name] for name in ("published_cm2", "elsewhere_cm2", "unread_cm2")] == pytest.approx([mm * TALL / 100 for mm in whole], rel=0.05, abs=0.3)
    assert [float(row["area_cm2"]) for row in readings] == pytest.approx([area["published_cm2"], area["elsewhere_cm2"]], rel=0.005)
    raw = (folder / "book" / "book.pdf").read_bytes()
    assert int(re.search(rb"/Count (\d+)", raw)[1]) == 1 + len(columns) and b"(Column 8) Tj" in raw and b"PHerc. 0001" in raw
    assert f"{len(columns)} columns of writing, one every 4.8 cm" in capsys.readouterr().out


def test_every_page_is_a_flat_surface_and_its_picture_fits(roll):
    folder, cut = roll
    cut("all", 1, 9)
    marked = folder / "roll" / "turns" / f"t{FIRST + 4:03d}"
    z = tifffile.imread(marked / "z.tif")
    marks, winds, top = np.zeros(z.shape, np.uint8), "in" if z[0, 0] < z[-1, 0] else "out", z[0, 0]
    marks[:, : z.shape[1] // 2] = 255
    tifffile.imwrite(marked / "filled.tif", marks)
    with_empty_rows(marked, 10, 5)  # its ink and its marks still lie where its points do
    columns, _, _ = ask(folder, *own(folder))
    places = np.linspace(TURNS.start, TURNS.stop - 1e-9, 60_000)
    tree = cKDTree(papyrus(places, winds, heights=np.zeros(1))[0, :, :2])
    area, filled, before = 0, 0, None
    for row in columns:
        points, picture = page_of(folder, row)
        there, z = np.isfinite(points[..., 0]), points[..., 2]
        middle = np.array(axis_at(z[there])).T - np.array(axis_at(0.0))
        place = places[tree.query(points[there][:, :2] - middle)[1]]  # the roll leans a little
        down = np.abs(z[there] - top) * UM / 1000
        ink = picture[:: book.FINE, :: book.FINE].astype(float).mean(-1)[there]
        assert np.corrcoef(book.BLACK[written(place, down)], ink)[0, 1] < -0.985
        with open(folder / "book" / row["surface"] / "meta.json") as f:
            meta = json.load(f)
        assert (meta["name"], meta["column"], meta["scale"]) == (f"column_{int(row['column']):02d}", int(row["column"]), [1 / STEP] * 2)
        assert meta["coordinates"] == {"volume_uuid": SCAN, "scale_factor": 1.0} and meta["target_volume"] == f"{SCAN}-map-L0-th0.5.zarr"
        assert meta["true_to_size"] > 0.99 and float(row["true_to_size"]) == pytest.approx(meta["true_to_size"], abs=1e-3)
        area, filled = area + meta["area_cm2"], filled + (tifffile.imread(folder / "book" / row["surface"] / "filled.tif") > 0).sum() * (STEP * UM * 1e-4) ** 2
        ends = np.nanmean(points[:, np.flatnonzero(there.mean(0) > 0.5)[[0, -1]]], 0)  # a corner may stand out by a point
        assert before is None or np.linalg.norm(ends[0] - before) < 3 * STEP  # the pages follow each other without a gap
        before = ends[1]
    turns = [surface_area(surface(str(folder / "roll" / "turns" / f"t{t + FIRST:03d}"))) * (UM * 1e-4) ** 2 for t in TURNS]
    # every page ends up to a step early on each side, which is 2% of so low a roll
    assert sum(turns) * 0.975 < area < sum(turns) and filled == pytest.approx(turns[3] / 2, rel=0.03)


def test_every_bar_is_a_centimetre_long(roll):
    folder, cut = roll
    cut("all", 1, 9)
    columns, _, _ = ask(folder, *own(folder))
    raw = (folder / "book" / "book.pdf").read_bytes()
    bars = [(float(wide), float(bar)) for wide, bar in re.findall(rb"q ([\d.]+) 0 0 [\d. ]+ cm /P1 Do Q\n[\d. ]+ rg [\d.]+ [\d.]+ ([\d.]+) 2.00 re f", raw)]
    assert len(bars) == len(columns)
    pixel = STEP / book.FINE * UM / 1000
    for (wide, bar), row in zip(bars, columns):
        points, _ = page_of(folder, row)
        assert 10 * wide / bar == pytest.approx((points.shape[1] - 1) * STEP * UM / 1000, rel=0.01)
        foot = imagecodecs.imread(folder / "book" / row["file"])[(points.shape[0] - 1) * book.FINE + 1 :, :, 0]
        assert (foot[len(foot) // 2] < 128).argmin() * pixel == pytest.approx(10, abs=0.05)
    whole = imagecodecs.imread(folder / "book" / "banner.jpg")[..., 0]
    foot = whole[2 * book.NUMBERS + round(TALL / pixel) // book.MANY :]
    assert (foot[len(foot) // 2] < 128).argmin() * pixel * book.MANY == pytest.approx(10, abs=0.3)


@pytest.mark.parametrize("roll", ["in"], indirect=True)
@pytest.mark.parametrize("row, rows", [(120.0, 3), (150.0, 3), (500.0, 1)])
def test_no_short_row_is_left_over(roll, monkeypatch, row, rows):
    folder, cut = roll
    cut("all", 1, 9)
    monkeypatch.setattr(book, "ROW", row)
    ask(folder, *own(folder))
    first = (folder / "book" / "book.pdf").read_bytes().split(b"(Column 1) Tj")[0]
    wide = [float(mm) for mm in re.findall(rb"q ([\d.]+) 0 0 [\d. ]+ cm /P\d+ Do Q", first)]
    mm = float(along_mm(TURNS.start))
    assert len(wide) == rows and sum(wide) / (book.PAPER[0] - 2 * book.EDGE) == pytest.approx(mm / max(row, mm / rows), rel=0.01)


def test_the_banner_names_every_column(roll):
    folder, cut = roll
    cut("all", 1, 9)
    columns, _, _ = ask(folder, *own(folder))
    band = imagecodecs.imread(folder / "book" / "banner.jpg")[: 2 * book.NUMBERS, :, 0]
    small = STEP / book.FINE * UM / 1000 * book.MANY
    ends = np.cumsum([0, *(float(row["width_mm"]) / small for row in columns)])
    for row, left, right in zip(columns, ends, ends[1:]):
        number = letters(row["column"], book.NUMBERS)[: book.NUMBERS]
        there = 255 - band[book.NUMBERS // 4 :][: book.NUMBERS, round(left) + 4 : round(right) - 2].astype(int)
        first, last = np.flatnonzero((there > 128).any(0))[[0, -1]]
        assert abs((there[:, first : first + number.shape[1]] > 128) != (number > 0.5)).mean() < 0.05 and last - first <= number.shape[1]
        assert first + round(left) + 4 + number.shape[1] / 2 == pytest.approx((left + right) / 2, abs=3)
        assert band[-4, max(round(left) - 2, 0) : round(left) + 3].min() < 100  # the mark where it begins


def test_without_columns_every_turn_is_a_page(roll, capsys):
    folder, cut = roll
    cut("inner", 2.1, 3.9, ink=blots)
    cut("outer", 6.1, 6.9, ink=blots)
    columns, _, turns = ask(folder, *own(folder))
    assert [int(row["column"]) - FIRST for row in columns] == sorted(turns, reverse=True) == [6, 5, 4, 3, 2]
    assert [row["file"] for row in columns] == [f"pages/turn_{t + FIRST}.jpg" if t in (2, 3, 6) else "" for t in (6, 5, 4, 3, 2)]
    files = {f"turn_{t + FIRST}.tifxyz" for t in range(2, 7)} | {f"turn_{t + FIRST}.jpg" for t in (2, 3, 6)}
    assert set(os.listdir(folder / "book" / "pages")) == files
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
