"""Setting surfaces onto the papyrus that a scan shows."""

import json
import os
import shutil

import numpy as np
import pytest
import tifffile
from small_roll import SHAPE, UM, axis_at, radius, round_the_core, write_scroll

from detour import snap
from detour.layers import read_surface
from detour.lines import UNIT
from detour.snap import main
from detour.tifxyz import write_surface
from detour.work import Work

INNER = -2  # units from the line that the map shows to where the papyrus of the small roll begins


@pytest.fixture(scope="module")
def scan(tmp_path_factory):
    return write_scroll(str(tmp_path_factory.mktemp("scan")), "out")[2]


def waves(a, z):
    """Units by which a surface strays: 28 µm to and fro along the sheet and 19 µm down the roll, in waves of about 3 mm."""
    return 3 * np.sin(6 * np.pi * a) + 2 * np.sin(2 * np.pi * z / 150)


def surface(folder, turn, off=waves, back=False, hole=None, heights=(8, SHAPE[0] - 8), **more):
    """Most of a turn of the small roll with a point every 8 units, each `off` units outside its papyrus, laid out for a reader inside the roll,
    or outside it, at its `back`."""
    a = np.arange(0.02, 0.98, 8 / (2 * np.pi * radius(turn, 0.5, "out")))
    z = np.arange(*heights, 4.0)[:, None] * np.ones(len(a))
    r, (x, y) = (radius(turn, a, "out") + off(a, z)) / 2, axis_at(z)
    points = np.stack([x + r * np.cos(2 * np.pi * a), y + r * np.sin(2 * np.pi * a), z], -1)
    if hole:
        points[hole] = np.nan
    write_surface(points[:, :: -1 if back else 1], str(folder), 4.0, "test", "", 1.0, UM, turn=turn, **more)
    return str(folder)


def strays(folder, turn):
    """Units by which every point of a turn lies outside its papyrus."""
    points = read_surface(str(folder))[0]
    r, a = round_the_core(*np.moveaxis(points, -1, 0))
    return r - radius(turn, a, "out")


def about(folder):
    with open(os.path.join(folder, "meta.json")) as f:
        return json.load(f)


@pytest.mark.parametrize("back", [False, True])
def test_a_wavy_surface_comes_back_to_its_papyrus(scan, tmp_path, capsys, back):
    folder = surface(tmp_path / "t005", 5, back=back)
    assert main([folder, "--scan", scan, "-o", str(tmp_path / "out")]) == 0
    before, after = strays(folder, 5), strays(tmp_path / "out" / "t005", 5)
    assert before.std() > 2.3 and after.std() < 0.35  # 24 µm and 3 µm
    assert abs(np.median(after) - np.median(before)) < 0.3  # it keeps the distance that it had on the whole
    told, line = about(tmp_path / "out" / "t005")["snapped"], capsys.readouterr().out
    assert told["faces"] == ("back" if back else "reader") and told["clear"] > 0.95
    assert told["edge_um"] == pytest.approx((INNER if back else -INNER) * UNIT, abs=0.2 * UNIT)
    assert told["strayed_um"] == pytest.approx(1.1 * before.std() * UNIT, rel=0.2) and f"t005: strayed by {told['strayed_um']:.0f} µm" in line
    assert not os.path.exists(tmp_path / "out" / "work")


def test_it_moves_along_waves_of_the_papyrus_and_not_only_along_its_own(scan, tmp_path):
    stiff = surface(tmp_path / "t006", 6, lambda a, z: -1.5 * np.sin(6 * np.pi * a))  # a true spiral, where the papyrus has waves of 14 µm
    assert main([stiff, "--scan", scan, "-o", str(tmp_path / "out")]) == 0
    assert strays(stiff, 6).std() > 1 and strays(tmp_path / "out" / "t006", 6).std() < 0.35


def test_grid_holes_marks_and_turn_stay(scan, tmp_path):
    hole = np.s_[40:60, 20:40]
    folder = surface(tmp_path / "t005", 5, hole=hole, coordinates={"volume_uuid": "20260101000000", "scale_factor": 1.0}, missing_cm2=1.5)
    shape = read_surface(folder)[0].shape[:2]
    marks = np.zeros(shape, bool)
    marks[100:120] = True
    tifffile.imwrite(os.path.join(folder, "filled.tif"), (255 * marks).astype(np.uint8))
    assert main([folder, "--scan", scan, "-o", str(tmp_path / "out")]) == 0
    new, meta = tmp_path / "out" / "t005", about(tmp_path / "out" / "t005")
    before, after = read_surface(folder)[0], read_surface(str(new))[0]
    np.testing.assert_array_equal(np.isfinite(before), np.isfinite(after))
    assert np.isnan(after[hole]).all() and np.linalg.norm(after - before, axis=-1)[np.isfinite(after[..., 0])].max() < 60 / UM
    np.testing.assert_array_equal(tifffile.imread(new / "filled.tif") > 0, marks)
    assert (meta["turn"], meta["missing_cm2"], meta["coordinates"]["volume_uuid"]) == (5, 1.5, "20260101000000")
    assert meta["area_cm2"] == pytest.approx(about(folder)["area_cm2"], rel=0.02)
    assert np.nanstd(strays(new, 5)) < 0.35


def test_it_stays_where_the_scan_shows_nothing(scan, tmp_path):
    blank = str(tmp_path / os.path.basename(scan))
    shutil.copytree(scan, blank)
    shutil.rmtree(f"{blank}/0/2")  # voxels 256 to 383 in height
    folder = surface(tmp_path / "t005", 5)
    assert main([folder, "--scan", blank, "-o", str(tmp_path / "out")]) == 0
    before, after = read_surface(folder)[0], read_surface(str(tmp_path / "out" / "t005"))[0]
    inside, outside = (before[..., 2] > 300) & (before[..., 2] < 340), (before[..., 2] < 240) | (before[..., 2] > 400)
    np.testing.assert_allclose(after[inside], before[inside], atol=0.01)
    assert strays(tmp_path / "out" / "t005", 5)[outside].std() < 0.35


def test_a_surface_beside_no_papyrus_is_left_as_it_is(scan, tmp_path, capsys):
    good, outside = surface(tmp_path / "t005", 5), surface(tmp_path / "t013", 13)  # the roll has only ten turns
    assert main([good, outside, "--scan", scan, "-o", str(tmp_path / "both")]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("t005: strayed by") and lines[1].startswith("t013: only 0% of it") and lines[1].endswith("stays as it was")
    np.testing.assert_array_equal(read_surface(outside)[0], read_surface(str(tmp_path / "both" / "t013"))[0])
    assert main([outside, "--scan", scan, "-o", str(tmp_path / "alone")]) == 1
    assert "shows no edge of papyrus" in capsys.readouterr().err


def test_many_surfaces_in_many_bands_come_out_as_one_in_one(scan, tmp_path, monkeypatch):
    folders = [surface(tmp_path / f"t{turn:03d}", turn, heights=(8, end)) for turn, end in ((3, 760), (4, 400), (5, 240))]
    assert main([*folders, "--scan", scan, "-o", str(tmp_path / "whole")]) == 0
    assert main([folders[1], "--scan", scan, "-o", str(tmp_path / "alone"), "--workers", "1"]) == 0
    np.testing.assert_array_equal(*(read_surface(str(tmp_path / out / "t004"))[0] for out in ("whole", "alone")))
    monkeypatch.setattr(snap, "BAND", 48)
    assert main([*folders, "--scan", scan, "-o", str(tmp_path / "bands")]) == 0
    for name in ("t003", "t004", "t005"):
        apart = np.linalg.norm(np.subtract(*(read_surface(str(tmp_path / out / name))[0] for out in ("whole", "bands"))), axis=-1) * UM
        assert np.percentile(apart, 99) < 2


def test_a_stopped_run_goes_on_and_other_surfaces_are_refused(scan, tmp_path, monkeypatch, capsys):
    folder, other, out = surface(tmp_path / "t005", 5), surface(tmp_path / "other" / "t005", 6), str(tmp_path / "out")
    monkeypatch.setattr(snap, "BAND", 48)
    assert main([folder, "--scan", scan, "-o", str(tmp_path / "whole")]) == 0
    put, take, rows = Work.put, snap.Surface.take, []

    def stop(self, name, **arrays):
        if name == "band_002":
            raise OSError("the disk is full")
        put(self, name, **arrays)

    with monkeypatch.context() as patch:
        patch.setattr(Work, "put", stop)
        assert main([folder, "--scan", scan, "-o", out]) == 1
    assert "the disk is full" in capsys.readouterr().err and sorted(os.listdir(out)) == ["work"]
    assert main([other, "--scan", scan, "-o", out]) == 1
    assert "another set of surfaces. Choose another output folder" in capsys.readouterr().err
    monkeypatch.setattr(snap.Surface, "take", lambda self, scan, row, col: (rows.append(row), take(self, scan, row, col)))
    assert main([folder, "--scan", scan, "-o", out]) == 0
    assert min(rows) == 2 * 48 - snap.MARGIN and os.listdir(out) == ["t005"]
    np.testing.assert_array_equal(*(read_surface(str(tmp_path / name / "t005"))[0] for name in ("whole", "out")))


def test_a_surface_on_the_web_is_loaded_once(scan, tmp_path, monkeypatch):
    here, asked = surface(tmp_path / "t005", 5), []

    def download(address):
        asked.append(address.rpartition("/")[2])
        return (tmp_path / "t005" / asked[-1]).read_bytes()

    monkeypatch.setattr("detour.numbered.download", download)
    monkeypatch.setattr(snap, "BAND", 48)
    for path, out in ((here, "here"), ("https://bucket.s3.amazonaws.com/t005", "web")):
        assert main([path, "--scan", scan, "-o", str(tmp_path / out)]) == 0
    assert sorted(name for name in asked if name != "meta.json") == ["x.tif", "y.tif", "z.tif"]
    np.testing.assert_array_equal(*(read_surface(str(tmp_path / out / "t005"))[0] for out in ("here", "web")))


def test_only_the_heights_that_are_asked_for(scan, tmp_path):
    folder = surface(tmp_path / "t005", 5)
    assert main([folder, "--scan", scan, "-o", str(tmp_path / "part"), "--z0", "200", "--z1", "500"]) == 0
    part = read_surface(str(tmp_path / "part" / "t005"))[0]
    assert np.nanmin(part[..., 2]) >= 198 and np.nanmax(part[..., 2]) <= 502 and len(part) == 76
    assert strays(tmp_path / "part" / "t005", 5).std() < 0.35
