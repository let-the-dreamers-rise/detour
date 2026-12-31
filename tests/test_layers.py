"""Laying surfaces flat in a scan, in layers."""

import json
import os
import urllib.error

import numpy as np
import pytest
import tifffile

from detour import layers
from detour.layers import main, read_surface
from detour.volume import Prediction

RADIUS = 60.0  # of the sheet, in voxels of level 0
AXIS = (100.0, 96.0)  # x y


@pytest.fixture
def scan(tmp_path):
    """A scan whose brightness is twice the distance from an upright axis, with a second level that averages two voxels."""
    _, y, x = np.mgrid[0:300, 0:200, 0:200]
    fine = np.clip(2 * np.hypot(x - AXIS[0], y - AXIS[1]), 1, 255)
    coarse = fine.reshape(150, 2, 100, 2, 100, 2).mean((1, 3, 5))
    folder = tmp_path / "20250101000000-4.800um-test.zarr"
    for level, values in enumerate((fine, coarse)):
        os.makedirs(folder / str(level))
        values = values.round().astype(np.uint8)
        with open(folder / str(level) / ".zarray", "w") as f:
            json.dump({"shape": values.shape, "chunks": [64, 64, 64], "dtype": "|u1", "compressor": None, "order": "C", "filters": None}, f)
        for i in np.ndindex(*(-(-n // 64) for n in values.shape)):
            part = np.zeros((64, 64, 64), np.uint8)
            piece = values[tuple(slice(64 * k, 64 * k + 64) for k in i)]
            part[tuple(slice(n) for n in piece.shape)] = piece
            part.tofile(folder / str(level) / ".".join(map(str, i)))
    return str(folder)


def surface(folder, mirrored=False, hole=False, factor=1.0):
    """Most of a turn around the axis as a tifxyz folder, nodes 8 voxels apart, laid out for a reader on the inner side unless mirrored."""
    s = np.arange(0, 2 * np.pi * RADIUS * 0.9, 8.0)[:: -1 if mirrored else 1]
    z = np.arange(20.0, 280.0, 8.0)
    x, y = AXIS[0] + RADIUS * np.cos(s / RADIUS), AXIS[1] + RADIUS * np.sin(s / RADIUS)
    grid = [np.broadcast_to(v, (len(z), len(s))).astype("f4").copy() for v in (x, y, z[:, None])]
    if hole:
        for g in grid:
            g[10:14, 8:12] = -1
    os.makedirs(folder)
    for name, g in zip("xyz", grid):
        tifffile.imwrite(os.path.join(folder, f"{name}.tif"), np.where(g < 0, g, g * factor))
    with open(os.path.join(folder, "meta.json"), "w") as f:
        json.dump({"scale": [1 / 8 / factor] * 2, "coordinates": {"scale_factor": factor}}, f)
    return str(folder)


def read(folder):
    stack = Prediction(folder)
    return stack.read(0, tuple((0, n) for n in stack.shape))


def test_a_box_beside_the_scan_is_empty(scan):
    beside = Prediction(scan).read(0, ((0, 300), (201, 209), (100, 110)))  # the last parts of the scan are not full: they reach to 256
    assert beside.shape == (300, 8, 10) and not beside.any()


@pytest.mark.parametrize("mirrored", [False, True])
def test_higher_layers_lie_nearer_to_the_reader(scan, tmp_path, mirrored):
    folder = surface(tmp_path / "t007", mirrored)
    assert main([folder, "--scan", scan, "-o", str(tmp_path / "out"), "--layers", "9", "--um", "9.6"]) == 0
    stack = read(str(tmp_path / "out" / "t007.zarr")).astype(float)
    assert stack.shape == (9, *(4 * (n - 1) + 1 for n in read_surface(folder)[0].shape[:2]))  # level 1: a pixel is two voxels
    inside = stack[:, 4:-4, 4:-4]
    assert np.allclose(np.diff(inside.mean((1, 2))), 4 if mirrored else -4, atol=0.2)  # brightness grows by 4 every two voxels outwards
    assert np.abs(inside[4] - 2 * RADIUS).max() <= 3


def test_what_two_rows_of_parts_need_is_downloaded_once(scan, tmp_path, monkeypatch):
    calls, store = [], os.path.dirname(scan)

    def urlopen(url, timeout):
        file = url.replace("https://store", store)
        if not url.endswith(".zarray"):
            calls.append(url)
        if not os.path.exists(file):
            raise urllib.error.HTTPError(url, 404, "missing", None, None)
        return open(file, "rb")

    monkeypatch.setattr("detour.volume.urllib.request.urlopen", urlopen)
    folder, much = surface(tmp_path / "t007"), layers.KEEP
    for keep in (much, 0):
        calls.clear()
        monkeypatch.setattr(layers, "KEEP", keep)
        assert main([folder, "--scan", scan.replace(store, "https://store"), "-o", str(tmp_path / f"out{keep}"), "--um", "4.8"]) == 0
        assert (len(calls) > len(set(calls))) == (keep == 0)
    np.testing.assert_array_equal(*(read(str(tmp_path / f"out{keep}" / "t007.zarr")) for keep in (much, 0)))


def test_the_finest_level_and_an_even_number_of_layers(scan, tmp_path):
    folder = surface(tmp_path / "t007")
    assert main([folder, "--scan", scan, "-o", str(tmp_path / "out"), "--layers", "4", "--um", "4.8"]) == 0
    stack = read(str(tmp_path / "out" / "t007.zarr")).astype(float)[:, 8:-8, 8:-8]
    assert np.allclose(stack.mean((1, 2)) - 2 * RADIUS, [3, 1, -1, -3], atol=0.3)  # half a voxel to either side of the surface, and so on


def test_holes_stay_empty_and_the_rest_is_full(scan, tmp_path):
    folder = surface(tmp_path / "t007", hole=True)
    assert main([folder, "--scan", scan, "-o", str(tmp_path / "out"), "--layers", "3", "--um", "4.8"]) == 0
    stack = read(str(tmp_path / "out" / "t007.zarr"))
    empty = np.zeros(stack.shape[1:], bool)
    empty[9 * 8 + 1 : 14 * 8, 7 * 8 + 1 : 12 * 8] = True  # every pixel between nodes of which one is missing
    assert (stack[:, empty] == 0).all() and (stack[:, ~empty] > 0).all()


def test_heights_and_stored_units(scan, tmp_path):
    whole, part = surface(tmp_path / "a" / "t007"), surface(tmp_path / "b" / "t007", factor=4.0)
    assert main([whole, "--scan", scan, "-o", str(tmp_path / "whole"), "--layers", "3", "--um", "4.8"]) == 0
    assert main([part, "--scan", scan, "-o", str(tmp_path / "part"), "--layers", "3", "--um", "4.8", "--z0", "100", "--z1", "180"]) == 0
    whole, part = read(str(tmp_path / "whole" / "t007.zarr")), read(str(tmp_path / "part" / "t007.zarr"))
    first = 8 * 10  # rows of nodes start at 20 and lie 8 apart, so the first at 100 or above is row 10
    assert part.shape == (3, 8 * 10 + 1, whole.shape[2])
    assert np.abs(part.astype(int) - whole[:, first : first + part.shape[1]]).max() <= 1


def test_a_stopped_run_goes_on_and_another_surface_is_refused(scan, tmp_path, monkeypatch, capsys):
    folder, out = surface(tmp_path / "t007"), tmp_path / "out"
    command = ["--scan", scan, "-o", str(out), "--layers", "3", "--um", "4.8"]
    assert main([folder, *command]) == 0
    before = read(str(out / "t007.zarr"))
    lost = out / "t007.zarr" / "0" / "0" / "1" / "0"
    lost.unlink()
    asked = []
    original = Prediction.read
    monkeypatch.setattr(Prediction, "read", lambda self, *a, **k: asked.append(a) or original(self, *a, **k))
    assert main([folder, *command]) == 0
    assert len(asked) == 1 and np.array_equal(read(str(out / "t007.zarr")), before)
    assert main([folder, *command[:-3], "5", "--um", "4.8"]) == 1
    assert "Choose another output folder" in capsys.readouterr().err


def named(folder, scan_id=None):
    """A surface that names its scan, as DETOUR's own do in their `meta.json`; without an id it is left as it is."""
    path = surface(folder)
    if scan_id:
        with open(os.path.join(path, "meta.json")) as f:
            meta = json.load(f)
        meta["coordinates"]["volume_uuid"] = scan_id
        with open(os.path.join(path, "meta.json"), "w") as f:
            json.dump(meta, f)
    return path


def test_the_scan_is_the_one_that_the_surfaces_name(scan, tmp_path, monkeypatch, capsys):
    """By their `meta.json` or, as the published pieces do, by their name."""
    monkeypatch.setattr(layers, "scan_address", {"20250101000000": scan}.get)
    ours = named(tmp_path / "t007", "20250101000000")
    published = named(tmp_path / "20260101000000-on-20250101000000-4.800um.tifxyz")
    command = ["-o", str(tmp_path / "out"), "--um", "4.8", "--layers", "3"]
    assert main([ours, published, *command]) == 0
    assert scan in capsys.readouterr().err
    assert main([ours, "--scan", scan, *command[:1], str(tmp_path / "by_hand"), *command[2:]]) == 0
    assert np.array_equal(read(str(tmp_path / "out" / "t007.zarr")), read(str(tmp_path / "by_hand" / "t007.zarr")))
    for others in ([named(tmp_path / "t008")], [ours, named(tmp_path / "t009", "20270101000000")], [named(tmp_path / "t010", "20270101000000")]):
        assert main([*others, *command[:1], str(tmp_path / "none"), *command[2:]]) == 1
        assert "--scan" in capsys.readouterr().err


def test_clear_messages_for_wrong_input(scan, tmp_path, capsys):
    folder = surface(tmp_path / "t007")
    other = surface(tmp_path / "again" / "t007")
    assert main([folder, other, "--scan", scan, "-o", str(tmp_path / "out")]) == 1
    assert "same name" in capsys.readouterr().err
    assert main([folder, "--scan", scan, "-o", str(tmp_path / "out"), "--z0", "5000"]) == 1
    assert "nothing between the heights" in capsys.readouterr().err
    assert main([str(tmp_path / "nowhere"), "--scan", scan, "-o", str(tmp_path / "out")]) == 1
    assert "nowhere" in capsys.readouterr().err
    unnamed = tmp_path / "scan.zarr"
    os.symlink(scan, unnamed)
    assert main([folder, "--scan", str(unnamed), "-o", str(tmp_path / "out")]) == 1
    assert "--voxel-um" in capsys.readouterr().err
    assert main([folder, "--scan", str(unnamed), "--voxel-um", "4.8", "-o", str(tmp_path / "out"), "--um", "4.8", "--layers", "3"]) == 0
    for level in "01":  # the same scan, said to hold 16 bits
        array = tmp_path / os.path.basename(scan) / level / ".zarray"
        array.write_text(array.read_text().replace("|u1", "<u2"))
    assert main([folder, "--scan", scan, "-o", str(tmp_path / "again")]) == 1
    assert "8 bits" in capsys.readouterr().err
