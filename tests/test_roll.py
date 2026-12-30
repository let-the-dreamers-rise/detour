import csv
import glob
import json
import os
import re
import shutil

import imagecodecs
import numpy as np
import pytest
import tifffile
from small_roll import (
    PITCH,
    SHAPE,
    TURNS,
    axis_at,
    radius,
    round_the_core,
    write_scroll,
)

from detour import catalog, roll, sense, slabs, turns
from detour.axis import load_axis
from detour.barcode import PLACES, place
from detour.cut import COLOURS
from detour.lines import UNIT
from detour.mend import Mender, mended
from detour.rays import RAYS


@pytest.fixture(scope="module", params=["in", "out"])
def counted(request, tmp_path_factory):
    """A run of the command on such a roll, in three slabs."""
    folder = str(tmp_path_factory.mktemp(request.param))
    args = [*write_scroll(folder, request.param), "-o", f"{folder}/out", "--workers", "2"]
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(slabs, "ROWS", 64)
        patch.setattr(slabs, "PART", 32)
        assert roll.main(args) == 0
    return request.param, args, f"{folder}/out"


def surface(folder):
    """Points of a written surface in voxels, rows x columns x xyz, NaN where it has none."""
    p = np.dstack([tifffile.imread(f"{folder}/{c}.tif") for c in "xyz"]).astype(float)
    return np.where(p[..., :1] > 0, p, np.nan)


def seen_from_the_axis(points):
    """Radius in units and angle in turns of every point."""
    cx, cy = axis_at(points[..., 2])
    x, y = points[..., 0] - cx, points[..., 1] - cy
    return 2 * np.hypot(x, y), np.arctan2(y, x) / (2 * np.pi) % 1


def table(out):
    with open(f"{out}/turns.csv") as f:
        return [{k: float(v) if v else None for k, v in row.items()} for row in csv.DictReader(f)]


def test_every_turn_lies_on_its_own_papyrus(counted):
    winds, _, out = counted
    folders = sorted(os.listdir(f"{out}/turns"))
    assert len(folders) == TURNS
    first = int(folders[0][1:])
    for name in folders:
        r, a = seen_from_the_axis(surface(f"{out}/turns/{name}"))
        off = r - radius(int(name[1:]) - first, a, winds)
        near_the_seam = np.minimum(a, 1 - a) < 0.015  # turns begin and end at a ray, and that bends a little
        assert np.nanmax(np.abs(off[~near_the_seam])) < 2.5
        assert np.isfinite(r).mean() > 0.97


def test_the_area_is_that_of_the_papyrus(counted):
    winds, _, out = counted
    a, step = np.linspace(0, 1, 721), slabs.SPACE * UNIT * 1e-4
    for k, row in enumerate(table(out)):
        r = radius(k, a, winds) * UNIT * 1e-4
        length = np.hypot(r[1:] * np.cos(np.pi / 360) - r[:-1], r[1:] * np.sin(np.pi / 360)).sum()
        high = (len(surface(f"{out}/turns/t{row['turn']:03.0f}")) - 1) // 2 * 2 * step  # every second row is measured
        assert high > 1.3
        # the last two columns may lie before the end of the turn, and two more are ragged at the end of the strip
        assert (length - 4 * step) * high < row["area_cm2"] * 1.005 < length * high * 1.01
        with open(f"{out}/turns/t{row['turn']:03.0f}/meta.json") as f:
            assert json.load(f)["area_cm2"] == pytest.approx(row["area_cm2"], abs=1e-3)


def test_the_other_heights_confirm_every_turn_but_the_last(counted):
    winds, _, out = counted
    rows = table(out)
    assert all(row["confirmed_cm2"] == row["area_cm2"] for row in rows[:-1])
    with open(f"{out}/roll.json") as f:
        found = json.load(f)
    assert found["winds"] == winds and found["turns"] == TURNS and len(found["slabs"]) == 3
    assert all(slab["confirmed"] > 0.9 for slab in found["slabs"])
    assert found["area_cm2_of_largest_piece"] > 0.99 * found["area_cm2"]
    assert sum(r["area_cm2"] for r in rows[:-1]) <= found["area_cm2_confirmed"] + 0.01 <= found["area_cm2"] + 0.02


def again(counted, folder, monkeypatch, change, without=(), more=()):
    """The run once more in another folder, from its finished steps after `change` had its way with that folder; returns its table."""
    _, args, out = counted
    monkeypatch.setattr(slabs, "ROWS", 64)
    monkeypatch.setattr(slabs, "PART", 32)
    new = f"{folder}/out"
    shutil.copytree(f"{out}/work", f"{new}/work", ignore=shutil.ignore_patterns(*without))
    change(f"{new}/work")
    assert roll.main([*(new if v == out else v for v in args), *more]) == 0
    return table(new)


def test_surfaces_are_written_smooth(counted, tmp_path, monkeypatch):
    winds, _, out = counted
    monkeypatch.setattr(roll, "smoothed", lambda points, *_: points)
    rows = again(counted, tmp_path, monkeypatch, lambda work: None)

    def off(folder, turn):
        """How far the points lie outside of their papyrus, in units."""
        r, a = seen_from_the_axis(surface(f"{folder}/turns/t{turn:03.0f}"))
        return (r - radius(turn - rows[0]["turn"], a, winds))[8:-8, 8:-8]  # points nearer to an edge stay where they were

    for row in rows[1:-1]:
        rough, smooth = off(tmp_path / "out", row["turn"]), off(out, row["turn"])
        assert np.nanstd(np.diff(smooth, axis=0)) < 0.5 * np.nanstd(np.diff(rough, axis=0))
        assert np.nanmean(np.abs(smooth)) < np.nanmean(np.abs(rough)) + 0.02


def changed(path, **changes):
    """Changes some arrays of a file: `changes` holds a function for each."""
    with np.load(path) as f:
        arrays = dict(f)
    np.savez(path, **arrays | {k: change(arrays[k]) for k, change in changes.items()})


def first_turn(out):
    return min(int(name[1:]) for name in os.listdir(f"{out}/turns"))


def confirmed_shares(rows, first):
    return {int(r["turn"]) - first: r["confirmed_cm2"] / r["area_cm2"] for r in rows}


def test_filled_points_are_marked_and_get_no_turn_numbers(counted, tmp_path, monkeypatch):
    """In the slab in the middle the map shows nothing of one turn between two rays, where numbered points would lie."""
    _, _, out = counted
    name, holed, z = f"t{first_turn(out) + 4:03d}", (330, 390), []

    def hole(work):
        with np.load(f"{work}/turns.npz") as f, np.load(f"{work}/slab_01.npz") as g:
            turn, patch, count = f["turn_1"], g["patch"], g["count"]
            z.extend(g["heights"][[0, -1]] / 2)
        ray = np.repeat(np.arange(count.size) % RAYS, count.ravel())
        gone = (np.where(patch >= 0, turn[patch], -1) == int(name[1:])) & (holed[0] <= ray) & (ray < holed[1])
        changed(f"{work}/slab_01.npz", patch=lambda v: np.where(gone, -1, v))

    def in_the_hole(points, wider):
        a = seen_from_the_axis(points)[1] * RAYS  # rays bend, so this is the number of the ray to within 6
        return (holed[0] - wider < a) & (a < holed[1] + wider) & (z[0] - wider < points[..., 2]) & (points[..., 2] < z[1] + wider)

    rows = again(counted, tmp_path, monkeypatch, hole, ("sheets*",))
    new = tmp_path / "out"
    for row in rows:
        folder = new / f"turns/t{row['turn']:03.0f}"
        filled, points = tifffile.imread(folder / "filled.tif") > 0, surface(folder)
        assert filled.shape == points.shape[:2]
        if folder.name == name:
            assert in_the_hole(points[filled], 6).all() and filled[in_the_hole(points, -6)].all()
            assert row["filled_cm2"] == pytest.approx(row["area_cm2"] * 60 / RAYS / 3, rel=0.2)
        elif row is not rows[0]:
            assert not filled.any() and row["filled_cm2"] == 0
    with open(new / "roll.json") as f:
        assert json.load(f)["area_cm2_filled"] == pytest.approx(sum(row["filled_cm2"] for row in rows), abs=0.02)
    assert (tifffile.imread(new / "strip/filled.tif") > 0).any()
    with open(new / "abs_winding.json") as f:
        marks = next(m for m in json.load(f)["collections"].values() if m["name"] == name)["points"].values()
    assert len(marks) > 20 and not in_the_hole(np.array([m["p"] for m in marks]), -6).any()
    met = []
    for shard in sorted((new / "windings").glob("rows_*")):
        at, step, first, t, level = (
            np.load(shard / f"{k}.npy") for k in ("ray_origin_zyx", "ray_step_zyx", "crossing_offsets", "crossing_t", "crossing_level")
        )
        ray = np.repeat(np.arange(len(at)), np.diff(first))
        met.append((at[ray] + step[ray] * t[:, None])[level == int(name[1:])])
    met = np.concatenate(met)[:, ::-1]
    assert len(met) > 0.9 * 3 * 16 * (RAYS / 4) * 23 / 24 and not in_the_hole(met, -6).any()


def test_a_slab_that_counts_wrong_is_not_confirmed(counted, tmp_path, monkeypatch):
    """In the slab in the middle, all turns from the fifth on get the number of the next one, though each slab alone counts right."""
    first = first_turn(counted[2])

    def raised(turn):
        return turn + (turn >= first + 5)

    rows = again(counted, tmp_path, monkeypatch, lambda work: changed(f"{work}/turns.npz", turn_1=raised), ("sheets*", "mended*"), ["--no-mend"])
    share = confirmed_shares(rows, first)
    assert all(share[k] == 1 for k in range(3))  # close to the wrong turns, less is recognised
    assert all(share[k] == pytest.approx(2 / 3, abs=0.02) for k in range(7, TURNS - 1))
    with open(tmp_path / "out/roll.json") as f:
        assert json.load(f)["mended"] is None


def test_a_slab_that_counts_wrong_is_put_right_by_the_others(counted, tmp_path, monkeypatch, capsys):
    """The same mistake, but now the other heights may mend it: then all is as if it had never been there."""
    first = first_turn(counted[2])

    def raised(turn):
        return turn + (turn >= first + 5)

    rows = again(counted, tmp_path, monkeypatch, lambda work: changed(f"{work}/turns.npz", turn_1=raised), ("sheets*", "mended*"))
    assert rows == table(counted[2])
    with open(tmp_path / "out/roll.json") as f:
        report = json.load(f)
    about, (low, high) = report["mended"], report["slabs"][1]["z"]
    (area,) = about["patches"]
    assert area["added"] == -1 and first + 5 <= area["turns"][0] <= first + 6 and first + TURNS - 3 <= area["turns"][1] < first + TURNS
    assert low - 1 <= area["z"][0] < area["z"][1] <= high + 1 and area["z"][1] - area["z"][0] > 0.7 * (high - low) and area["share"] > 0.9
    assert 0.1 < about["renumbered"] < 0.25 and about["raised"] == 0
    assert about["agreement"][1] > about["agreement"][0] + 100 and about["torn"][1] == 0 < about["torn"][0]
    said = capsys.readouterr().out.strip().splitlines()
    assert said[1].startswith(f"All heights were compared, and {about['renumbered']:.1%} of the papyrus got another number")
    assert said[2].startswith(f"From z {area['z'][0]:.0f} to {area['z'][1]:.0f}, turns ") and "1 lower than before" in said[2] and len(said) == 3


def test_sheets_refuse_numbers_that_would_tear_them(counted):
    """Whatever the heights say. Here the new numbers are wrong on some turns of a part of the circle in one slab, or the old ones are."""

    def file(name):
        with np.load(f"{counted[2]}/work/{name}.npz") as f:
            return dict(f)

    pieces = {k: slabs.Slab.of(file(f"slab_0{k}")) for k in range(3)}
    right = {k: file("turns")[f"turn_{k}"].astype(int) for k in pieces}
    borders = {k: tuple(file(f"border_0{k}")[name] for name in "abw") for k in (0, 1)}
    mender = Mender(pieces.get, right, dict.fromkeys(pieces), borders, int(file("seam")["seam"]), threads=2)

    def wrong(k, first, last, added, ray=300):
        ring = pieces[k].ring
        there = (right[k] >= first) & (right[k] <= last) & (ray < ring.col) & (ring.col < ray + 400)
        assert there.any()
        return {k: right[k] + added * there}

    def same(turns):
        return all(np.array_equal(turns[k], right[k]) for k in right)

    assert same(mender.confirmed(right | wrong(1, 3, 6, 1)))
    assert same(mender.confirmed(right | wrong(0, 4, 4, -1) | wrong(2, 2, 5, 2)))
    mender.turns = right | wrong(1, 3, 6, 1)
    assert same(mender.confirmed(right))
    assert same(mender.confirmed(right | wrong(2, 2, 5, -1, ray=900)))  # one area is put right, and another one stays right


def test_a_mistake_that_all_slabs_share_is_not_confirmed(counted, tmp_path, monkeypatch):
    """Counted together, slabs can agree on a wrong count. What each shows alone tells where: at the turns beside the mistake."""
    first = first_turn(counted[2])

    def raised(turn):
        return turn + (turn >= first + 4)

    rows = again(counted, tmp_path, monkeypatch, lambda work: changed(f"{work}/turns.npz", **{f"turn_{k}": raised for k in range(3)}), ("sheets*",))
    share = confirmed_shares(rows, first)
    assert share[3] == share[5] == 0
    assert all(share[k] == 1 for k in [0, 1, *range(7, TURNS)])  # less is recognised close to the mistake


def test_a_slab_with_other_numbers_is_named(counted, tmp_path, monkeypatch, capsys):
    """By its innermost turn, by its borders, across which no sheet keeps its number, and by its papyrus. Within it every sheet is followed well."""
    _, args, out = counted
    with open(f"{out}/roll.json") as f:
        report = json.load(f)
    found, first = report["slabs"], first_turn(out)
    assert [(s["innermost_turn"], s["outermost_turn"]) for s in found] == [(first, first + TURNS - 1)] * 3
    assert min(s["keep_their_number"] for s in found) > 0.99 and report["torn_apart"] == []
    assert report["heights_compared"] == 3 and report["at_odds"] == []
    assert report["mended"]["renumbered"] == report["mended"]["raised"] == 0 and report["mended"]["patches"] == []

    monkeypatch.setattr(slabs, "ROWS", 64)
    monkeypatch.setattr(slabs, "PART", 32)
    shutil.copytree(out, tmp_path / "off")
    together = roll.Count.together

    def slipped(count):
        turns = together(count)
        return turns | {"turn_1": np.where(turns["turn_1"] >= 0, turns["turn_1"] + 6, -1)}

    monkeypatch.setattr(roll.Count, "together", slipped)
    assert roll.main([*args[: args.index("-o")], "-o", str(tmp_path / "off"), "--workers", "2"]) == 0
    said = capsys.readouterr().out.strip().splitlines()
    low, high = found[1]["z"]
    assert len(said) == 5 and said[1].startswith(f"From z {low:.0f} to {high:.0f} the innermost turn is {first + 6}, at other heights {first}.")
    assert said[1].endswith("probably numbered 6 too high.")
    assert said[2].startswith(f"Between z {found[0]['z'][1]:.0f} and {low:.0f} most sheets don't keep their number")
    assert said[3].startswith(f"Between z {high:.0f} and {found[2]['z'][0]:.0f} most sheets don't keep their number")
    assert said[4].startswith(f"From z {low:.0f} to {high:.0f}, turns ") and said[4].endswith("at other heights. So they are probably numbered 6 too high.")


def test_a_cut_through_every_slab_shows_the_turns_in_their_colours(counted):
    winds, _, out = counted
    first, colours = first_turn(out), np.array([list(bytes.fromhex(c)) for c in COLOURS], float)

    def tint(rgb):
        """What tells one colour from another, whatever their brightness and strength."""
        rgb = rgb - rgb.mean(-1, keepdims=True)
        return rgb / np.linalg.norm(rgb, axis=-1, keepdims=True)

    names = sorted(os.listdir(f"{out}/cuts"))
    assert len(names) == 3
    for name in names:
        with open(f"{out}/cuts/{name}", "rb") as f:
            picture = imagecodecs.jpeg_decode(f.read()).astype(float)
        assert picture.shape == (2 * SHAPE[1], 2 * SHAPE[2], 3)  # two pixels for every voxel of the scan, which is all shown
        (cx, cy), angle = axis_at(int(name[1:-4])), np.arange(0.05, 1, 0.05)
        for k in range(TURNS):
            r = radius(k, angle, winds) / 2
            column, row = (np.rint(2 * v + 0.5).astype(int) for v in (cx + r * np.cos(2 * np.pi * angle), cy + r * np.sin(2 * np.pi * angle)))
            near = np.stack([picture[row + a, column + b] for a in range(-3, 4) for b in range(-3, 4)])  # places x angles x RGB
            seen = np.take_along_axis(near, near.sum(2).argmax(0)[None, :, None], 0)[0]
            assert (tint(colours) @ tint(np.median(seen, 0))).argmax() == (first + k) % 10, (name, k)


def test_the_strip_reads_from_the_outside_to_the_core(counted):
    """Upright writing: the strip begins with the outermost turn, and height grows downwards, or upwards if the roll lay upside down."""
    winds, _, out = counted
    points = surface(f"{out}/strip")
    r, a = seen_from_the_axis(points)
    r, a, z = np.nanmedian(r, 0), a[len(a) // 2], points[..., 2]
    wide = len(r) // 20
    assert np.nanmedian(r[:wide]) > np.nanmedian(r[-wide:]) + 7 * PITCH
    onwards = (np.diff(a) + 0.5) % 1 - 0.5
    assert np.nanmean(onwards > 0 if winds == "in" else onwards < 0) > 0.98
    assert np.nanmedian(np.diff(z, axis=0)) * (1 if winds == "in" else -1) > 0
    assert np.nanmax(np.abs(np.diff(r))) < PITCH / 2  # no jump where one turn goes on as the next


def test_the_spiral_fitter_gets_all_that_it_asks_for(counted):
    winds, _, out = counted
    with open(f"{out}/spiral-inputs.json") as f:
        given = json.load(f)
    facts, first = given["scroll"], first_turn(out)
    assert given["volume_uuid"] == "20260101000000" and facts["base_shape_zyx"] == list(SHAPE)
    assert facts["spiral_outward_sense"] == {"in": "ACW", "out": "CW"}[winds] and facts["num_windings"] == first + TURNS
    assert os.path.exists(f"{out}/{given['winding_inference']}/manifest.json")
    with open(f"{out}/{given['umbilicus']['path']}") as f:
        axis = np.array([[p[k] for k in "xyz"] for p in json.load(f)["control_points"]])
    assert np.allclose(axis[:, :2], np.c_[axis_at(axis[:, 2])])
    begin = {"in": 0.5, "out": 0.0}[winds]  # where round the axis the fitter's windings begin
    r, a = seen_from_the_axis(surface(f"{out}/outer_shell"))
    off = r - radius(TURNS - 1 + ((winds == "in") & (a > begin)), a, winds)
    assert np.nanmax(np.abs(off[np.abs((a - begin + 0.5) % 1 - 0.5) > 0.02])) < 2.5
    assert np.isfinite(r).mean() > 0.97
    with open(f"{out}/abs_winding.json") as f:
        marks = json.load(f)["collections"].values()
    assert len(marks) == TURNS and all(len(m["points"]) > 20 for m in marks)
    p = np.array([[*q["p"], q["wind_a"]] for m in marks for q in m["points"].values()])
    r, a = seen_from_the_axis(p[:, :3])
    assert np.abs(r - radius(p[:, 3] - 1 - first + ((winds == "in") & (a > begin)), a, winds)).max() < 2.5


def test_a_stopped_run_goes_on_and_another_one_is_refused(counted, monkeypatch, capsys):
    _, args, out = counted
    before = table(out)
    monkeypatch.setattr(slabs, "ROWS", 64)
    monkeypatch.setattr(slabs, "PART", 32)

    def read_again(*_, **__):
        raise AssertionError("the map was read again")

    monkeypatch.setattr(slabs, "find_lines", read_again)
    os.remove(f"{out}/work/turns.npz")
    assert roll.main(args) == 0
    assert table(out) == before
    assert roll.main([*args, "--z1", "500"]) == 1
    assert "another heights" in capsys.readouterr().err


def test_a_mend_belongs_to_its_count(counted, tmp_path, monkeypatch):
    """A run goes on with the mend that it has, but that of another count is made anew. What lies outside the roll is not told."""
    first, before, made = first_turn(counted[2]), table(counted[2]), []

    def seen(*v, **options):
        new, about = mended(*v, **options)
        made.append(about["patches"].copy())
        about["patches"].append({"z": [1.0, 2.0], "turns": [first + TURNS, 99], "added": 1, "places": 50, "share": 1.0})
        return new, about

    monkeypatch.setattr(roll, "mended", seen)
    assert again(counted, tmp_path / "same", monkeypatch, lambda work: None) == before and not made
    other = {"turn_1": lambda turn: turn + (turn >= first + 5)}
    assert again(counted, tmp_path / "other", monkeypatch, lambda work: changed(f"{work}/turns.npz", **other)) == before and len(made) == 1
    with open(tmp_path / "other/out/roll.json") as f:
        told = json.load(f)["mended"]["patches"]
    assert [area["turns"] for area in told] == [area["turns"] for area in made[0]] and len(told) == 1


@pytest.mark.parametrize("kept, count, gone", [("begun", "all slabs", ()), ("begun_01", "slab 2", ("alone_01*", "strip*"))])
def test_a_run_stopped_in_a_long_count_goes_on_from_there(counted, tmp_path, monkeypatch, capsys, kept, count, gone):
    _, args, out = counted
    put, new = roll.Work.put, f"{tmp_path}/out"

    def stop(work, name, **arrays):
        put(work, name, **arrays)
        if name == kept:
            raise KeyboardInterrupt

    def spoil(work):
        """Every tenth patch starts a turn too far out, so that the count of all slabs has something to do."""
        rng = np.random.default_rng(0)
        for path in glob.glob(f"{work}/alone_*.npz"):
            changed(path, turn=lambda v: v + (rng.random(len(v)) < 0.1).astype(v.dtype), flow=np.zeros_like)

    def all_at_once(*wishes, count=slabs.number_in_parts, **options):
        """A slab's count without the small parts that come first, so that the last step, which is kept, has something to do."""
        *wishes, _, link = wishes
        return count(*wishes, [], link, **options)

    monkeypatch.setattr(roll, "AGAIN", 0)
    monkeypatch.setattr(slabs, "number_in_parts", all_at_once)
    monkeypatch.setattr(turns, "_go_on", lambda *v, go_on=turns._go_on: go_on(*v[:-1], 1))  # tells as often as it can
    with monkeypatch.context() as patch, pytest.raises(KeyboardInterrupt):
        patch.setattr(roll.Work, "put", stop)
        again(counted, tmp_path, monkeypatch, spoil, ("turns*", "sheets*", *gone))
    assert os.path.exists(f"{new}/work/{kept}.npz")
    capsys.readouterr()
    assert roll.main([new if v == out else v for v in args]) == 0
    said = capsys.readouterr().err
    assert re.search("going on where (this|its) count was stopped", said)
    left = [float(v) for v in re.findall(rf"{count}: (.*)% of the disagreement left", said)]
    assert left == sorted(left, reverse=True) and 0 < left[0] < 100
    assert not glob.glob(f"{new}/work/begun*")
    assert table(new) == table(out)


def test_a_run_stopped_between_two_slabs_goes_on_after_the_last_one_laid_out(counted, tmp_path, monkeypatch):
    _, args, out = counted
    put, lay, new, laid = roll.Work.put, roll.clean_sheets, f"{tmp_path}/out", []

    def stop(work, name, **arrays):
        put(work, name, **arrays)
        if name == "laid" and arrays["steps"] == 2:
            raise KeyboardInterrupt

    def seen(*v):
        laid.append(1)
        return lay(*v)

    def go_on():
        """How many slabs a run in the same folder lays out."""
        laid.clear()
        assert roll.main([new if v == out else v for v in args]) == 0
        return len(laid)

    with monkeypatch.context() as patch, pytest.raises(KeyboardInterrupt):
        patch.setattr(roll.Work, "put", stop)
        again(counted, tmp_path, monkeypatch, lambda work: None, ("sheets*",))
    monkeypatch.setattr(roll, "clean_sheets", seen)
    assert go_on() == 1 and table(new) == table(out)
    assert np.array_equal(np.load(f"{new}/work/sheets.npy"), np.load(f"{out}/work/sheets.npy"))
    assert go_on() == 0 and table(new) == table(out)
    changed(f"{new}/work/turns.npz", **{f"turn_{k}": lambda v: v + 1 for k in range(3)})
    assert go_on() == 3 and [r["turn"] for r in table(new)] == [r["turn"] + 1 for r in table(out)]


def test_the_way_the_papyrus_winds_is_seen_on_the_sheets(counted):
    winds, _, out = counted
    with open(f"{out}/roll.json") as f:
        found = json.load(f)
    assert found["winds"] == winds and found["winds_from"] == "sheets" and found["followed_once_round"] > 0.9
    with open(f"{out}/spiral-inputs.json") as f:
        assert not {*sense.FLAGS} & json.load(f)["scroll"].keys()  # no catalog knows this scan


def decided(counted, folder, monkeypatch, capsys, flags, seen, *more):
    """What the count makes of what the catalog and the sheets say: whether the command goes through, its messages, roll.json and the facts for the fitter."""
    _, args, out = counted
    new = f"{folder}/out"
    monkeypatch.setattr(slabs, "ROWS", 64)
    monkeypatch.setattr(slabs, "PART", 32)
    if not os.path.exists(new):
        shutil.copytree(f"{out}/work", f"{new}/work", ignore=shutil.ignore_patterns("winding*", "seam*"))
    elif os.path.exists(f"{new}/work/winding.npz"):
        os.remove(f"{new}/work/winding.npz")
    monkeypatch.setattr(roll, "winding_flags", lambda scan: flags)
    monkeypatch.setattr(slabs.Slab, "winding", lambda slab: np.array(seen, float))
    capsys.readouterr()
    failed, said = roll.main([*(new if v == out else v for v in args), *more]), capsys.readouterr().err
    if failed:
        return None, said, None, None
    with open(f"{new}/roll.json") as f, open(f"{new}/spiral-inputs.json") as g:
        return True, said, json.load(f), json.load(g)["scroll"]


def test_the_catalog_goes_before_the_sheets_and_the_user_before_both(counted, tmp_path, monkeypatch, capsys):
    winds, other = counted[0], {"in": "out", "out": "in"}[counted[0]]
    says = {w: dict(zip(sense.FLAGS, (True, w == "out"))) for w in ("in", "out")}
    sees, way = {"in": (90, 10, 1000), "out": (10, 90, 1000)}, {"in": "inwards", "out": "outwards"}

    def ask(*given):
        return decided(counted, tmp_path, monkeypatch, capsys, *given)

    ok, said, found, facts = ask(says[winds], sees[winds])
    assert ok and found["winds"] == winds and found["winds_from"] == "catalog" and found["followed_once_round"] == 0.1
    assert facts["z_direction_is_top_to_bottom"] is True and facts["left_handed_coordinates"] is (winds == "out")
    assert found["z_direction_is_top_to_bottom"] is True and found["top_from"] == "catalog" and "z runs" not in said
    assert "the team's catalog says so" in said and "90% of the sheets" in said and "WARNING" not in said
    _, said, found, _ = ask(says[winds], sees[other])
    assert found["winds"] == winds and f"WARNING: 90% of the sheets that can be followed once round wind {way[other]}" in said
    _, said, found, _ = ask(says[winds], (0, 0, 1000))
    assert found["winds"] == winds and "too few sheets" in said and "WARNING" not in said
    _, said, found, facts = ask(says[other], sees[winds], "--winds", winds)
    assert found["winds"] == winds and found["winds_from"] == "user" and "z_direction_is_top_to_bottom" not in facts
    assert f"WARNING: the team's catalog says that it winds {way[other]}" in said
    assert found["z_direction_is_top_to_bottom"] is None and found["top_from"] is None


@pytest.mark.parametrize("left", [False, True])
def test_the_direction_says_which_end_is_up_where_the_catalog_does_not(counted, tmp_path, monkeypatch, capsys, left):
    winds, down = counted[0], left == (counted[0] == "out")
    seen = {"in": (90, 10, 1000), "out": (10, 90, 1000)}[winds]
    _, said, found, facts = decided(counted, tmp_path, monkeypatch, capsys, {"left_handed_coordinates": left}, seen)
    assert found["winds_from"] == "sheets" and found["top_from"] == "winds" and found["z_direction_is_top_to_bottom"] is down
    assert facts["z_direction_is_top_to_bottom"] is down and facts["left_handed_coordinates"] is left
    assert f"z runs from the {'top' if down else 'bottom'} of the scroll to its {'bottom' if down else 'top'}" in said


def test_a_direction_that_nobody_knows_is_asked_for(counted, tmp_path, monkeypatch, capsys):
    winds, other = counted[0], {"in": "out", "out": "in"}[counted[0]]
    ok, said, *_ = decided(counted, tmp_path, monkeypatch, capsys, {}, (55, 45, 1000))
    assert not ok and "--winds in or --winds out" in said
    ok, _, found, _ = decided(counted, tmp_path, monkeypatch, capsys, {}, (55, 45, 1000), "--winds", winds)
    assert ok and found["winds"] == winds and found["winds_from"] == "user"
    ok, said, *_ = decided(counted, tmp_path, monkeypatch, capsys, {}, (55, 45, 1000), "--winds", other)
    assert not ok and "holds a count of papyrus that winds" in said  # the finished steps are of no use the other way round


def test_a_turn_that_one_slab_loses_is_won_back(counted, tmp_path, monkeypatch, capsys):
    """In the slab in the middle, the evidence is changed so that the strip skips a turn from one place on."""
    winds, args, out = counted
    monkeypatch.setattr(slabs, "ROWS", 64)
    monkeypatch.setattr(slabs, "PART", 32)
    new, seam = str(tmp_path / "out"), -1 if winds == "in" else 1
    shutil.copytree(f"{out}/work", f"{new}/work")
    with np.load(f"{new}/work/slab_01.npz") as f, np.load(f"{new}/work/turns.npz") as g:
        slab, right = dict(f), g["turn_1"].astype(int)
    first = right[slab["inner"]].min()
    lost = (first + 5) * PLACES + 24
    at = place(right, slab["col"], seam)
    a, b = slab["link0"], slab["link1"]
    slab["link2"] = np.where((at[a] < lost) != (at[b] < lost), 0, slab["link2"])
    k = (lost - PLACES <= at[slab["inner"]]) & (at[slab["inner"]] < lost)
    slab["up"][0, k], slab["down"][1:, k] = 0.3, 0
    np.savez(f"{new}/work/slab_01.npz", **slab)
    for name in ("alone_01", "strip", "turns", "sheets"):
        os.remove(f"{new}/work/{name}.{'npy' if name == 'sheets' else 'npz'}")
    assert roll.main([new if v == out else v for v in args]) == 0
    with np.load(f"{new}/work/alone_01.npz") as f, np.load(f"{new}/work/turns.npz") as g:
        alone, again = f["turn"].astype(int), g["turn_1"].astype(int)
    known = right >= first
    inside, outside = known & (at < lost - 2), known & (at > lost + 2)
    gone = alone - right
    assert np.median(gone[outside]) == np.median(gone[inside]) - 1
    lines = np.bincount(slab["patch"][slab["patch"] >= 0], minlength=len(right))
    assert (lines * (again == right))[known].sum() > 0.998 * lines[known].sum()
    said = re.search(r"slab 2: turns that .*: 1 from turn (\d+) on", capsys.readouterr().err)
    assert abs(int(said[1]) - lost / PLACES) < 1.5
    assert len(table(new)) == TURNS


def test_a_slab_with_wrong_evidence_does_not_drag_the_others_along(counted, tmp_path, monkeypatch):
    """The slab in the middle takes every third turn for a part of the one before, all the way round, and its barcode is noise."""
    _, _, out = counted
    with np.load(f"{out}/work/turns.npz") as f:
        right = {k: f[k].astype(int) for k in f.files}
    first = first_turn(out)

    def spoil(work):
        with np.load(f"{work}/slab_01.npz") as f:
            slab = dict(f)
        turn = right["turn_1"][slab["inner"]] - first
        merged = (turn % 3 == 2) & (right["turn_1"][slab["outer"]] - right["turn_1"][slab["inner"]] == 1)
        slab["up"][:, merged], slab["down"][:, merged] = 0, 0
        slab["up"][0, merged] = 5
        slab["readings"] = np.random.default_rng(0).normal(size=slab["readings"].shape).astype("f2")
        np.savez(f"{work}/slab_01.npz", **slab)

    again(counted, tmp_path, monkeypatch, spoil, ("alone_01*", "strip*", "turns*", "sheets*"))
    with np.load(f"{tmp_path}/out/work/alone_01.npz") as f, np.load(f"{tmp_path}/out/work/turns.npz") as g, np.load(f"{out}/work/slab_01.npz") as h:
        alone, found, inner = f["turn"].astype(int), {k: g[k].astype(int) for k in g.files}, h["inner"]
    whole = (right["turn_1"][inner] >= first) & (right["turn_1"][inner] < first + TURNS)  # not the crumbs in the core
    assert np.ptp(alone[inner][whole]) == TURNS - 4  # by its own evidence that slab has three turns too few
    for k in (0, 2):
        with np.load(f"{out}/work/slab_{k:02d}.npz") as f:
            lines = np.bincount(f["patch"][f["patch"] >= 0], minlength=len(right[f"turn_{k}"]))
        off = found[f"turn_{k}"] - right[f"turn_{k}"]
        assert lines[off == np.median(np.repeat(off, lines))].sum() > 0.99 * lines.sum()


def test_one_slab_alone_claims_no_confirmation(counted, tmp_path, monkeypatch, capsys):
    winds, args, _ = counted
    monkeypatch.setattr(slabs, "PART", 32)
    args = [*args[: args.index("-o")], "-o", str(tmp_path / "one"), "--z0", "100", "--z1", "400", "--winds", winds, "--workers", "2"]
    assert roll.main(args) == 0
    assert "confirm" not in capsys.readouterr().out
    assert len(table(tmp_path / "one")) == TURNS
    assert all(row["confirmed_cm2"] is None for row in table(tmp_path / "one"))
    with open(tmp_path / "one/roll.json") as f:
        found = json.load(f)
    assert found["area_cm2_confirmed"] is None and found["slabs"][0]["confirmed"] is None


def test_wrong_inputs_are_named(counted, tmp_path, capsys):
    _, args, _ = counted
    a = dict(zip(("map", "_", "scan", "_", "axis"), args))
    out = ["-o", str(tmp_path / "x")]
    plain = tmp_path / "scan.zarr"
    plain.symlink_to(a["scan"])
    for change, words in (
        ([a["map"], "--scan", str(plain), "--axis", a["axis"], *out], "--voxel-um"),
        ([*args[:5], *out, "--z0", "100", "--z1", "150"], "At least 4.8 mm"),
        ([*args[:5], *out, "--workers", "0"], "--workers"),
        ([a["map"], "--scan", a["map"], "--axis", a["axis"], *out, "--voxel-um", "-1"], "--voxel-um"),
    ):
        assert roll.main(change) == 1
        assert words in capsys.readouterr().err


def begun(command, monkeypatch):
    """What the command would work on: it is stopped before the work begins."""

    def stop(_, inputs):
        begun.inputs = inputs
        raise ValueError("Enough.")

    monkeypatch.setattr(roll, "Work", stop)
    assert roll.main(command) == 1
    return begun.inputs


def test_a_scroll_is_taken_by_its_name(counted, tmp_path, monkeypatch, capsys):
    _, (surface_map, _, scan, *rest), _ = counted
    monkeypatch.setattr(catalog, "scroll_files", {"PHerc0001": (surface_map, scan)}.get)
    inputs = begun(["PHerc0001", *rest], monkeypatch)
    assert (inputs["map"], inputs["scan"]) == (surface_map, scan)
    said = capsys.readouterr().err
    assert surface_map in said and scan in said


def test_so_many_millimetres_are_counted_in_the_middle(counted, monkeypatch, capsys):
    _, args, _ = counted
    middle = load_axis(args[4]).z[[0, -1]].mean()
    low, high = begun([*args, "--mm", "5"], monkeypatch)["heights"]
    blocks = 36 / 2  # voxels by which blocks of eight rows can miss the ends
    assert (low + high) / 2 == pytest.approx(middle, abs=blocks)
    assert high - low == pytest.approx(5000 / (2 * UNIT), abs=2 * blocks)
    whole = begun(args, monkeypatch)["heights"]
    assert begun([*args, "--mm", "1000"], monkeypatch)["heights"] == whole
    capsys.readouterr()
    for more in (["--z0", "10"], ["--z1", "900"]):
        assert roll.main([*args, "--mm", "5", *more]) == 1
        assert "--mm or with" in capsys.readouterr().err


def test_a_pressed_roll_is_counted_too_and_needs_no_axis(tmp_path):
    """Straight rays from its middle run along the sheets where these turn back."""
    args = [*write_scroll(str(tmp_path), "out", pressed=True)[:3], "-o", str(tmp_path / "out"), "--winds", "out", "--workers", "2"]
    assert roll.main(args) == 0
    names = sorted(os.listdir(tmp_path / "out/turns"))
    first = int(names[0][1:])
    assert names == [f"t{first + k:03d}" for k in range(TURNS)]
    for k, name in enumerate(names):
        x, y, z = np.moveaxis(surface(tmp_path / "out/turns" / name), -1, 0)
        r, a = round_the_core(x, y, z, pressed=True)
        turn = (r - radius(0, a, "out")) / PITCH
        assert np.nanmax(np.abs(turn - np.round(turn))) * PITCH < (2.5 if k else 5)  # some rays begin close to the innermost turn
        assert np.isfinite(r).mean() > 0.95
        along = np.round(turn) + a - k  # way along the strip in turns of the roll; the turns of the command begin at another angle
        assert 0 < np.nanmin(along) and np.nanmax(along) < 1.06
