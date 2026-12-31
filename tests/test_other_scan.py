"""Surfaces carried from the voxels of one scan into those of another: the way that the catalog shows, and where the points end up."""

import json

import numpy as np
import pytest
from test_catalog import BUCKET, serve
from test_known_turns import load

from detour.axis import load_axis
from detour.catalog import map_between
from detour.layers import read_surface
from detour.tifxyz import write_surface

load("papyrus_edge")
other_scan = load("other_scan")

FINE, COARSE = (f"{BUCKET}/PHerc0001/volumes/{name}-1m-80keV-masked.zarr" for name in ("20260101000000-2.400um", "20260102000000-9.600um"))
TURNED = np.array([[0, -0.25, 0, 500], [0.25, 0, 0, 20], [0, 0, 0.25, -300], [0, 0, 0, 1]])  # a quarter turn round z, a quarter of the size, and a shift


def step(there, matrix):
    return {"to_volume_id": there, "transformation_matrix": np.asarray(matrix)[:3].tolist()}


def test_the_way_from_scan_to_scan_may_lead_over_a_third_one(monkeypatch):
    other = np.array([[2.0, 0, 0, 7], [0, 2, 0.5, -3], [0, 0, 2, 11], [0, 0, 0, 1]])
    volumes = {name: {"properties": {"transforms": to}} for name, to in {
        "20260101000000": [step("20250101000000", TURNED)], "20260102000000": [step("20250101000000", other)], "20250101000000": None, "20260103000000": [],
    }.items()}  # fmt: skip
    serve(monkeypatch, json.dumps({"samples": {"PHerc0001": {"volumes": volumes}, "PHerc0002": {"volumes": {}}}}).encode())
    third, alone = FINE.replace("20260101", "20250101"), FINE.replace("20260101", "20260103")
    np.testing.assert_allclose(map_between(FINE, third), TURNED)
    np.testing.assert_allclose(map_between(third, FINE), np.linalg.inv(TURNED))
    np.testing.assert_allclose(map_between(FINE, COARSE), np.linalg.inv(other) @ TURNED)
    assert map_between(FINE, alone) is None and map_between(FINE, COARSE.replace("0001", "0002")) is None


@pytest.fixture
def sheet(tmp_path):
    """A wavy sheet with a hole, one point every 20 voxels of the fine scan, its axis and the map between the scans, as files."""
    rows, cols = np.mgrid[0:60, 0:30].astype(float)
    points = np.stack([800 + 20 * cols, 900 + 30 * np.sin(cols / 4), 2000 + 20 * rows], -1)
    points[10:14, 5:9] = np.nan
    write_surface(points, str(tmp_path / "made" / "w001"), 20.0, "test", "", 1.0, 2.4)
    write_surface((points - 1.5) / 4, str(tmp_path / "coarse" / "w001"), 5.0, "test", "", 1.0)  # the same in voxels of level 2
    (tmp_path / "axis.json").write_text(json.dumps({"control_points": [{"x": 400, "y": 80, "z": z} for z in (0, 4000)]}))
    (tmp_path / "map.json").write_text(json.dumps({"matrix": TURNED[:3].tolist()}))
    return tmp_path, points


def carry(at, *more):
    other_scan.main([f"made={at}/made", f"coarse={at}/coarse@4", "--scan", FINE, "--to", COARSE, "--map", f"{at}/map.json", "-o", f"{at}/out", *more])


def test_points_end_up_where_the_map_says(sheet):
    at, points = sheet
    carry(at, "--axis", f"{at}/axis.json")
    there = np.stack([500 - points[..., 1] / 4, 20 + points[..., 0] / 4, points[..., 2] / 4 - 300], -1)
    for name in ("made", "coarse"):
        found, spacing = read_surface(f"{at}/out/{name}/w001")
        np.testing.assert_allclose(found, there, atol=1e-3)
        assert 5.0 <= spacing < 5.5  # the waves lie between the points
        with open(f"{at}/out/{name}/w001/meta.json") as f:
            meta = json.load(f)
        assert meta["coordinates"] == {"volume_uuid": "20260102000000", "scale_factor": 1.0}
    with open(f"{at}/made/w001/meta.json") as f:
        assert meta["area_cm2"] == pytest.approx(json.load(f)["area_cm2"], rel=1e-3)  # the papyrus is as large in either scan
    axis = load_axis(f"{at}/out/umbilicus.json")
    np.testing.assert_allclose(axis.at(100.0), [[480, 120]])


def test_only_what_lies_near_the_heights_is_carried(sheet, capsys):
    at, _ = sheet
    carry(at, "--heights", "330", "340")
    z = read_surface(f"{at}/out/made/w001")[0][..., 2]
    beside = 1000 / 9.6
    assert np.nanmin(z) == pytest.approx(230, abs=5) and np.nanmin(z) >= 330 - beside and np.nanmax(z) == pytest.approx(min(340 + beside, 495), abs=5)
    carry(at, "--heights", "3300", "3400")
    assert "made: 0 surfaces" in capsys.readouterr().out


def test_without_any_map_it_says_so(sheet, monkeypatch, capsys):
    at, _ = sheet
    serve(monkeypatch, None)
    with pytest.raises(SystemExit):
        other_scan.main([f"made={at}/made", "--scan", FINE, "--to", COARSE, "-o", f"{at}/out"])
    assert "has no map between these two scans" in capsys.readouterr().err
