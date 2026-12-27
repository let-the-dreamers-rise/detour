import csv
import json
import os
import re
import shutil

import numpy as np
import pytest
import tifffile
from small_roll import PITCH, TURNS, axis_at, radius, write_scroll

from detour import roll, slabs
from detour.barcode import PLACES, place
from detour.lines import UNIT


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
        near_the_seam = (a < 0.01) | (a > 0.99)  # rounding can put a point on the other side of the seam, one turn off
        assert np.nanmax(np.abs(off[~near_the_seam])) < 2.5
        assert np.isfinite(r).mean() > 0.97


def test_the_area_is_that_of_the_papyrus(counted):
    winds, _, out = counted
    a, step = np.linspace(0, 1, 721), 16 * UNIT * 1e-4
    for k, row in enumerate(table(out)):
        r = radius(k, a, winds) * UNIT * 1e-4
        length = np.hypot(r[1:] * np.cos(np.pi / 360) - r[:-1], r[1:] * np.sin(np.pi / 360)).sum()
        high = (len(surface(f"{out}/turns/t{row['turn']:03.0f}")) - 1) * step
        assert high > 1.3
        # the last column may lie a step before the end of the turn, and one more is ragged at the end of the strip
        assert (length - 2 * step) * high < row["area_cm2"] * 1.005 < length * high * 1.01


def test_the_other_heights_confirm_every_turn_but_the_last(counted):
    winds, _, out = counted
    rows = table(out)
    assert all(row["confirmed"] > 0.9 for row in rows[:-1])
    with open(f"{out}/roll.json") as f:
        found = json.load(f)
    assert found["winds"] == winds and found["turns"] == TURNS and len(found["slabs"]) == 3
    assert found["area_cm2_of_largest_piece"] > 0.99 * found["area_cm2"]
    assert sum(r["area_cm2"] for r in rows[:-1]) <= found["area_cm2_on_confirmed_turns"] + 0.01 <= found["area_cm2"] + 0.02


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


def test_the_way_the_papyrus_winds_is_found_or_asked_for(counted, tmp_path, monkeypatch, capsys):
    """Counted the wrong way round the roll costs more. Where that is not clear at any height, the command asks."""
    winds, args, out = counted
    with np.load(f"{out}/work/winding_costs.npz") as f:
        inwards, outwards, links = f["costs"]
    right, wrong = (inwards, outwards) if winds == "in" else (outwards, inwards)
    assert wrong - right > 0.3 * links
    new, asked, winding = str(tmp_path / "out"), [], slabs.Slab.winding

    def ask(slab, height):
        asked.append((slab.ring.lines.heights[0], height))
        return winding(slab, height)

    shutil.copytree(f"{out}/work", f"{new}/work", ignore=shutil.ignore_patterns("winding*"))
    monkeypatch.setattr(slabs, "ROWS", 64)
    monkeypatch.setattr(slabs, "PART", 32)
    monkeypatch.setattr(slabs.Slab, "winding", ask)
    monkeypatch.setattr(roll, "CLEAR", 2.0)
    assert roll.main([new if v == out else v for v in args]) == 1
    assert "--winds in or --winds out" in capsys.readouterr().err
    assert len(set(asked)) == len(asked) == 9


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


def test_one_slab_alone_claims_no_confirmation(counted, tmp_path, monkeypatch, capsys):
    winds, args, _ = counted
    monkeypatch.setattr(slabs, "PART", 32)
    args = [*args[: args.index("-o")], "-o", str(tmp_path / "one"), "--z0", "100", "--z1", "400", "--winds", winds, "--workers", "2"]
    assert roll.main(args) == 0
    assert "confirm" not in capsys.readouterr().out
    assert len(table(tmp_path / "one")) == TURNS
    assert all(row["confirmed"] is None for row in table(tmp_path / "one"))
    with open(tmp_path / "one/roll.json") as f:
        assert json.load(f)["area_cm2_on_confirmed_turns"] is None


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
