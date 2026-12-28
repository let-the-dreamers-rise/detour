"""`detour-flat` on sheets whose true shape is known: bent, wound to a cone, domed, torn, and written on a grid that has little to do with it."""

import json
import re

import numpy as np
import pytest
import tifffile
from scipy import ndimage as ndi

from detour import flat
from detour.flat import lay_flat, read_at
from detour.numbered import surface
from detour.tifxyz import surface_area, write_surface

STEP = 2.0  # voxels that should lie between two points
ROWS, COLUMNS = np.mgrid[0:61, 0:121].astype(float)


def uneven(rows, columns):
    """Places on a sheet, along it plus i times down it, whose points stand in level rows, but up to one and a half times too far apart or too
    close, and not one below the other."""
    return STEP * (columns + 9 * np.sin(columns / 19) + 5 * np.sin(rows / 11) + 0.4 * rows + 1j * rows)


def bent(place):
    """Points of a sheet that is rolled about an upright axis."""
    return np.stack([200 + 50 * np.sin(place.real / 50), 200 + 50 * np.cos(place.real / 50), 30 + place.imag], -1)


def moved(net, points, place):
    """By how much the plane is turned against the sheet's own places, which `place` gives for rows and columns of the grid, in degrees, and how
    far off any point of the sheet then is, in steps."""
    where = net.where().astype(float)
    there = read_at(np.isfinite(points[..., 0]), where)
    row, column = np.indices(there.shape)
    plane, own = (column + 1j * row)[there], place(*where[there].T) / STEP
    plane, own = plane - plane.mean(), own - own.mean()
    turn = np.vdot(own, plane)
    return np.degrees(np.angle(turn)), abs(plane - own * turn / abs(turn)).max()


def test_a_bent_sheet_comes_out_in_its_own_shape():
    points = bent(uneven(ROWS, COLUMNS))
    net = lay_flat(points, STEP)
    turned, off = moved(net, points, uneven)
    assert abs(turned) < 0.05 and off < 0.2, "its rows are level, and no point is a fifth of a step from its place"
    assert net.true() > 0.99 and net.true(before=True) < 0.1
    assert net.stretch.min() > 0.99 and net.stretch.max() < 1.01
    assert surface_area(read_at(points, net.where())) == pytest.approx(surface_area(points), rel=0.03), "less what the steps along its slanting ends leave out"


def test_a_cone_opens_to_a_fan():
    """Its sides fall by twice as much as they go outwards, so once round it is half a circle in the plane."""

    def place(rows, columns):
        return (100 + STEP * rows) * np.exp(1j * (np.pi / 2 - np.radians(columns - 60)))

    fan = place(ROWS, COLUMNS)
    far, angle = abs(fan), 2 * (np.pi / 2 - np.angle(fan))
    points = np.stack([300 + far * np.sin(angle) / 2, 300 + far * np.cos(angle) / 2, 50 + far * np.sqrt(0.75)], -1)
    turned, off = moved(net := lay_flat(points, STEP), points, place)
    assert abs(turned) < 0.1 and off < 0.2 and net.true() > 0.99


def test_a_dome_is_stretched_as_little_as_it_can_be():
    """No map of a cap that reaches 30 degrees from its top keeps all lengths, but every one can be true to 5%."""
    across, down = np.radians((COLUMNS - 60) / 3), np.radians((ROWS - 30) / 1.5)
    points = 300 + 120 * np.stack([np.sin(across) * np.cos(down), np.sin(down), np.cos(across) * np.cos(down)], -1)
    net = lay_flat(points, STEP)
    assert net.true() == 1 and net.true(before=True) < 0.1
    assert np.average(net.stretch.mean(1), weights=net.area) == pytest.approx(1, abs=0.01)


def test_holes_stay_holes_and_torn_parts_lie_side_by_side():
    points = bent(uneven(ROWS, COLUMNS))
    points[20:33, 20:40] = points[:, 70:76] = np.nan
    net = lay_flat(points, STEP)
    laid = read_at(points, net.where())
    seen = np.isfinite(laid[..., 0])
    assert net.true() > 0.97
    assert surface_area(laid) == pytest.approx(surface_area(points), rel=0.05)
    parts, count = ndi.label(seen)
    sizes = [surface_area(points[:, 76:]), surface_area(points[:, :70])]
    assert count == 2 and sorted(np.bincount(parts.ravel())[1:] * STEP**2) == pytest.approx(sizes, rel=0.06)
    hole = ~seen[15:40, 15:60]
    assert 0.8 < hole.sum() * STEP / (np.ptp(uneven(26, np.array([19, 40])).real) * 14) < 1.2
    for part in (np.s_[:, :70], np.s_[:, 76:]):
        assert moved(lay_flat(points[part], STEP), points[part], lambda row, column, left=COLUMNS[part][0, 0]: uneven(row, column + left))[1] < 0.2


def test_a_finer_grid_goes_through_the_same_places():
    net = lay_flat(bent(uneven(ROWS, COLUMNS)), STEP)
    few, many = net.where(), net.where(4)
    assert many.shape == (4 * net.shape[0] - 3, 4 * net.shape[1] - 3, 2)
    both = np.isfinite(few[..., 0]) & np.isfinite(many[::4, ::4, 0])
    np.testing.assert_allclose(many[::4, ::4][both], few[both], atol=1e-3)
    assert both.sum() > 0.99 * np.isfinite(few[..., 0]).sum()


def test_at_an_edge_the_papyrus_goes_on_as_evenly_as_it_came():
    row, column = np.mgrid[0:3.0, 0:4.0]
    points = np.stack([10 * column, 20 * row, row + column], -1)
    points[:, 3] = np.nan
    where = np.array([[[0, 0.5], [0.5, 1], [0.5, 2], [1.3, 2.4], [1.3, 2.6], [np.nan, np.nan]]])
    laid = read_at(points, where)
    np.testing.assert_allclose(laid[0, :4], [[5, 0, 0.5], [10, 10, 1.5], [20, 10, 2.5], [24, 26, 3.7]], atol=1e-5)
    assert np.isnan(laid[0, 4:]).all(), "but no further than half a step"
    np.testing.assert_array_equal(read_at(np.isfinite(points[..., 0]), where), [[True, True, True, True, False, False]])


@pytest.fixture
def written(tmp_path):
    """A turn of papyrus as `detour-where` writes it, in the voxels of a scan half as fine as its own points are."""
    place = uneven(ROWS, COLUMNS)
    points = bent(place)
    points[:12, :8] = np.nan
    more = {"coordinates": {"volume_uuid": "20260102150214", "scale_factor": 0.5}, "turn": 53, "missing_cm2": 1.5}
    write_surface(points / 2, str(tmp_path / "in" / "column_01.tifxyz"), STEP / 2, "somebody", "the map", 1.0, 100.0, filled=place.real > 200, **more)
    return tmp_path


def test_the_command_writes_a_flat_surface_that_says_what_the_old_one_said(written, capsys):
    assert flat.main([str(written / "in"), "-o", str(written / "out"), "--workers", "1"]) == 0
    said = re.fullmatch(r"column_01: (\d+)% of it within 5% of its true size, (\d+)% before\n", capsys.readouterr().out)
    assert int(said[1]) >= 99 and int(said[2]) < 10
    new = written / "out" / "column_01"
    was, now = (json.loads((folder / "meta.json").read_text()) for folder in (written / "in" / "column_01.tifxyz", new))
    for key in ("name", "turn", "missing_cm2", "target_volume"):
        assert now[key] == was[key]
    assert now["name"] == "column_01" and now["source"] == "detour-flat" and now["true_to_size"] > 0.99
    assert now["coordinates"] == {"volume_uuid": "20260102150214", "scale_factor": 1.0} and now["scale"] == [1 / STEP] * 2
    assert now["area_cm2"] == pytest.approx(was["area_cm2"], rel=0.06), "in the voxels of the scan now, which are half as wide"
    points = surface(str(new))
    for axis in (0, 1):
        step = np.linalg.norm(np.diff(points, axis=axis), axis=-1)
        assert (abs(step[np.isfinite(step)] / STEP - 1) < 0.05).mean() > 0.99
    along = 50 * np.arctan2(points[..., 0] - 200, points[..., 1] - 200)
    marked = tifffile.imread(new / "filled.tif") == 255
    clear = np.isfinite(along) & (abs(along) < 150) & (abs(along) > 2 * STEP)
    assert clear.any() and marked[clear].any()


def test_what_cannot_be_laid_flat_is_refused(written, capsys):
    path = str(written / "in" / "column_01.tifxyz")
    write_surface(np.full((3, 3, 3), 50.0), str(written / "point"), STEP, "somebody", "the map", 1.0)
    write_surface(np.stack([STEP * COLUMNS, 0 * ROWS, STEP * ROWS], -1)[:2] * [1, 1, 0], str(written / "line"), STEP, "somebody", "the map", 1.0)
    small = "too small to be laid flat"
    for given, said in (([path, path], "Two of the surfaces have the same name"), ([str(written / "point")], small), ([str(written / "line")], small), ([str(written / "none")], "no tifxyz surface")):
        assert flat.main([*given, "-o", str(written / "out")]) == 1
        assert said in capsys.readouterr().err
    assert not (written / "out").exists()
