import json
from types import SimpleNamespace

import numpy as np
import pytest
import tifffile

from detour.axis import Axis
from detour.lines import UNIT
from detour.rays import RAYS, straight_rays
from detour.spiral import fit_grid, outer_shell, write_fit_inputs

TURNS, ROWS, COLUMNS = 12, 8, np.arange(0, RAYS, 8)
HEIGHTS = 500 + 32.0 * np.arange(ROWS)


def found(seam=1):
    """Radii of a roll, wider on one side, whose outermost turns are damaged: turn 11 is missing on a third of the way round, turn 10 on a part of that."""
    a = COLUMNS / RAYS
    pitch = 18 + 6 * np.cos(2 * np.pi * a)
    whole = 90 + pitch * (np.arange(TURNS + 1)[:, None, None] + seam * a) + 0.2 * np.arange(ROWS)[:, None]
    r = whole.copy()
    r[11, :, (a > 0.2) & (a < 0.55)] = np.nan
    r[10, :, (a > 0.3) & (a < 0.4)] = np.nan
    r[4, 2:5, 10:30] = np.nan
    r[12, :, a < 0.9] = np.nan  # a scrap that is not a turn
    return whole, r


@pytest.mark.parametrize("seam", [1, -1])
def test_the_shell_is_one_turn_all_the_way_round(seam):
    whole, r = found(seam)
    last, shell = outer_shell(r)
    assert last == 11
    assert np.allclose(shell, whole[11], atol=1e-6)


def test_a_ray_without_any_turn_stays_empty():
    _, r = found()
    r[:, 3, 50] = np.nan
    shell = outer_shell(r)[1]
    assert np.argwhere(np.isnan(shell)).tolist() == [[3, 50]]
    with pytest.raises(ValueError, match="No turn"):
        outer_shell(np.full((3, 2, 4), np.nan))


@pytest.mark.parametrize("um, grid", [(9.362, 1), (8.64, 1), (2.4, 4), (2.399, 4), (4.3, 2), (18.7, 1)])
def test_the_fitter_works_in_voxels_of_about_ten_micrometres(um, grid):
    assert fit_grid(UNIT / um) == grid


@pytest.mark.parametrize("um, grid, name", [(9.362, 1, "20250821151825"), (2.4, 4, "20250821151825-L2")])
def test_all_files_are_in_the_voxels_they_say(tmp_path, um, grid, name):
    _, r = found()
    pace = UNIT / um
    axis = Axis([0.0, 2000.0], [900.0, 940.0], [800.0, 780.0], "")
    path = f"https://bucket/PHerc0125/volumes/20250821151825-{um}um-1m-80keV-masked.zarr"
    scroll = SimpleNamespace(pace=pace, finer=grid, axis=axis, scan=SimpleNamespace(volume=SimpleNamespace(path=path, shape=(8001, 4002, 4003))))
    manifest = write_fit_inputs(str(tmp_path), scroll, "a map", 1, r, HEIGHTS, straight_rays(axis, HEIGHTS[0], HEIGHTS[-1], 600), COLUMNS)
    with open(tmp_path / "spiral-inputs.json") as f:
        assert json.load(f) == manifest
    assert manifest["volume_uuid"] == name and manifest["winding_inference"] == "windings"
    facts = manifest["scroll"]
    assert facts["name"] == "PHerc0125" and facts["spiral_outward_sense"] == "CW" and facts["num_windings"] == 12
    assert facts["voxel_size_um"] == pytest.approx(um * grid) and facts["base_shape_zyx"] == [-(-n // grid) for n in (8001, 4002, 4003)]
    with open(tmp_path / manifest["umbilicus"]["path"]) as f:
        points = json.load(f)["control_points"]
    assert np.allclose([[p[k] for k in "xyz"] for p in points], np.array([[900, 800, 0], [940, 780, 2000]]) * pace / grid)
    with open(tmp_path / "spiral-settings.json") as f:
        settings = json.load(f)
    assert HEIGHTS[0] * pace / grid <= settings["z_begin"] < settings["z_end"] <= HEIGHTS[-1] * pace / grid
    x, y, z = (tifffile.imread(tmp_path / "outer_shell" / f"{k}.tif") / pace for k in "xyz")
    kept = z > 0
    cx, cy = axis.at(z[kept]).T
    far, angle = np.hypot(x[kept] - cx, y[kept] - cy), np.arctan2(y[kept] - cy, x[kept] - cx) / (2 * np.pi) % 1
    want = 90 + (18 + 6 * np.cos(2 * np.pi * angle)) * (11 + angle) + 0.2 * (z[kept] - HEIGHTS[0]) / 32
    away_from_the_seam = (angle > 0.01) & (angle < 0.99)
    assert kept.mean() > 0.97 and np.abs(far - want)[away_from_the_seam].max() < 1.0
