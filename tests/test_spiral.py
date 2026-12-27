import json
import uuid
from types import SimpleNamespace

import numpy as np
import pytest
import tifffile

from detour.axis import Axis
from detour.lines import UNIT
from detour.rays import RAYS, straight_rays
from detour.spiral import (
    BETWEEN,
    fit_level,
    fitted_turn,
    numbered_points,
    outer_turn,
    place_on_turn,
    write_fit_inputs,
    write_numbers,
)
from detour.tifxyz import frame

TURNS, ROWS, COLUMNS = 12, 8, np.arange(0, RAYS, 8)
HEIGHTS = 500 + 32.0 * np.arange(ROWS)
AXIS = Axis([0.0, 2000.0], [900.0, 940.0], [800.0, 780.0], "")
SCAN = "https://bucket/PHerc0125/volumes/20250821151825-{}um-1m-80keV-masked.zarr"
MAP = "https://bucket/PHerc0125/representations/predictions/surfaces/20250821151825-surface-20260413222639-surface-m7-L{}-th0.2.zarr"


def pitch(a):
    return 18 + 6 * np.cos(2 * np.pi * a)


def found(seam=1):
    """Radii of a roll, wider on one side, whose outermost turns are damaged: turn 11 is missing on a third of the way round, turn 10 on a part of that."""
    a = COLUMNS / RAYS
    whole = 90 + pitch(a) * (np.arange(TURNS + 2)[:, None, None] + seam * a) + 0.2 * np.arange(ROWS)[:, None]
    r = whole.copy()
    r[11, :, (a > 0.2) & (a < 0.55)] = np.nan
    r[10, :, (a > 0.3) & (a < 0.4)] = np.nan
    r[4, 2:5, 10:30] = np.nan
    r[12, :, a < 0.9] = np.nan  # a scrap that is not a turn
    r[13] = np.nan
    return whole, r


def as_the_fitter_counts(x, y, z, scroll, sense):
    """Villa's own rule (`spiral-fitting`): r = pitch * (winding + theta / 2 pi) round the axis, after x is mirrored where the sense is ACW.

    DETOUR's turn 0 is its winding 1, on the half before the papyrus comes to where the windings begin.
    """
    cx, cy = scroll.axis.at(np.asarray(z) / scroll.pace).T * scroll.pace
    away = np.asarray(x) - cx if sense == "CW" else cx - np.asarray(x)
    theta = np.arctan2(np.asarray(y) - cy, away) % (2 * np.pi) / (2 * np.pi)
    a = np.arctan2(np.asarray(y) - cy, np.asarray(x) - cx) / (2 * np.pi) % 1
    far = np.hypot(np.asarray(x) - cx, np.asarray(y) - cy) / scroll.pace
    core = 90 + 0.2 * (np.asarray(z) / scroll.pace - HEIGHTS[0]) / 32
    return (far - core) / pitch(a) - theta + (1 if sense == "CW" else 1.5)


def a_scroll(um):
    pace = UNIT / um
    volume = SimpleNamespace(path=SCAN.format(um), shape=(8001, 4002, 4003))
    return SimpleNamespace(pace=pace, finer=2 ** fit_level(pace), axis=AXIS, scan=SimpleNamespace(volume=volume))


@pytest.mark.parametrize("seam", [1, -1])
def test_the_outermost_turn_is_one_turn_all_the_way_round(seam):
    whole, r = found(seam)
    last, on, beyond = outer_turn(r)
    assert last == 11
    assert np.allclose(on, whole[11], atol=1e-6) and np.allclose(beyond, whole[12], atol=1e-6)


def test_a_ray_without_any_turn_stays_empty():
    _, r = found()
    r[:, 3, 50] = np.nan
    assert np.argwhere(np.isnan(outer_turn(r)[1])).tolist() == [[3, 50]]
    with pytest.raises(ValueError, match="No turn"):
        outer_turn(np.full((3, 2, 4), np.nan))


@pytest.mark.parametrize("um, level", [(9.362, 0), (8.64, 0), (2.4, 2), (2.399, 2), (4.3, 1), (18.7, 0)])
def test_the_fitter_works_in_voxels_of_about_ten_micrometres(um, level):
    assert fit_level(UNIT / um) == level


def test_turns_begin_on_the_other_side_where_the_papyrus_winds_inwards():
    ray = np.array([10, 700, 740, 1430])
    x, y = np.cos(2 * np.pi * ray / RAYS), np.sin(2 * np.pi * ray / RAYS)
    assert fitted_turn(place_on_turn(5, ray, 1), x, y, 1)[0].tolist() == [6, 6, 6, 6]
    assert fitted_turn(place_on_turn(5, ray, -1), x, y, -1)[0].tolist() == [6, 6, 5, 5]


@pytest.mark.parametrize("um", [9.362, 2.4])
@pytest.mark.parametrize("seam, sense", [(1, "CW"), (-1, "ACW")])
def test_all_files_are_in_voxels_of_the_scan_and_the_shell_is_one_winding(tmp_path, um, seam, sense):
    _, r = found(seam)
    scroll = a_scroll(um)
    manifest = write_fit_inputs(str(tmp_path), scroll, MAP.format(fit_level(scroll.pace)), seam, r, HEIGHTS, straight_rays(AXIS, HEIGHTS[0], HEIGHTS[-1], 600), COLUMNS)
    with open(tmp_path / "spiral-inputs.json") as f:
        assert json.load(f) == manifest
    assert manifest["volume_uuid"] == "20250821151825" and manifest["winding_inference"] == "windings"
    facts = manifest["scroll"]
    assert facts["name"] == "PHerc0125" and facts["spiral_outward_sense"] == sense and facts["num_windings"] == 12
    assert facts["voxel_size_um"] == pytest.approx(um) and facts["base_shape_zyx"] == [8001, 4002, 4003]
    with open(tmp_path / manifest["umbilicus"]["path"]) as f:
        points = json.load(f)["control_points"]
    assert np.allclose([[p[k] for k in "xyz"] for p in points], np.array([[900, 800, 0], [940, 780, 2000]]) * scroll.pace)
    with open(tmp_path / "spiral-settings.json") as f:
        settings = json.load(f)
    fit = scroll.pace / 2 ** settings["fit_volume_level"]
    assert 0.9 < fit < 1.1 and HEIGHTS[0] * fit <= settings["z_begin"] < settings["z_end"] <= HEIGHTS[-1] * fit
    with open(tmp_path / "outer_shell" / "meta.json") as f:
        assert json.load(f)["coordinates"] == {"volume_uuid": manifest["volume_uuid"], "scale_factor": 1.0}
    x, y, z = (tifffile.imread(tmp_path / "outer_shell" / f"{k}.tif") for k in "xyz")
    kept = z > 0
    winding = as_the_fitter_counts(x[kept], y[kept], z[kept], scroll, sense)
    round_it = np.arctan2(y[kept] - scroll.pace * 785, x[kept] - scroll.pace * 920) / (2 * np.pi) + (0 if seam > 0 else 0.5)
    away_from_the_step = np.abs((round_it + 0.5) % 1 - 0.5) > 0.02
    assert kept.mean() > 0.95 and away_from_the_step.mean() > 0.9
    assert np.abs(winding[away_from_the_step] - facts["num_windings"]).max() < 0.1


@pytest.mark.parametrize("seam, sense", [(1, "CW"), (-1, "ACW")])
def test_numbered_points_carry_the_fitters_own_number(tmp_path, seam, sense):
    scroll, ray = a_scroll(2.4), np.arange(RAYS + 1.0)
    z = 500 + 8.0 * np.arange(40)[:, None]
    turns = {}
    for turn in (0, 1, 7):
        r = 90 + pitch(ray / RAYS) * (turn + seam * ray / RAYS) + 0.2 * (z - 500) / 32
        angle, centre = 2 * np.pi * ray / RAYS, AXIS.at(z[:, 0])[:, None]
        points = np.dstack([centre[..., 0] + r * np.cos(angle), centre[..., 1] + r * np.sin(angle), np.broadcast_to(z, r.shape)])
        points[:, 300:380] = np.nan  # a hole where the points would lie, on one side
        points[20:24, 900:1200] = np.nan
        turns[f"t{turn:03d}"] = numbered_points(points, ray, turn, seam, AXIS) * [scroll.pace, scroll.pace, scroll.pace, 1]
    turns["t099"] = np.zeros((0, 4))
    write_numbers(str(tmp_path / "abs_winding.json"), turns, frame(MAP.format(2), scroll.finer))
    with open(tmp_path / "abs_winding.json") as f:
        file = json.load(f)
    assert file["coordinates"] == {"volume_uuid": "20250821151825", "scale_factor": 1.0}
    marks = file["collections"]
    assert [m["name"] for m in marks.values()] == ["t000", "t001", "t007"]  # and none without points
    assert len({str(uuid.UUID(m["uuid"])) for m in marks.values()}) == 3 and all(m["metadata"]["winding_is_absolute"] for m in marks.values())
    ids = [i for m in marks.values() for i in m["points"]]
    assert len(ids) == len(set(ids))
    for name, mark in marks.items():
        p = np.array([[*q["p"], q["wind_a"]] for q in mark["points"].values()])
        assert len(p) >= (1 if name == "1" else 2) * 40 // BETWEEN - 1  # the core of a scroll that winds inwards has no number on one side
        assert (p[:, 3] > 0).all()
        assert np.abs(as_the_fitter_counts(*p[:, :3].T, scroll, sense) - p[:, 3]).max() < 0.02
