"""Reading the ink on surfaces straight from a scan."""

import csv
import json
import os

import imagecodecs
import numpy as np
import pytest
import tifffile
from small_ink import small_model
from small_roll import write_level

from detour import ink, layers
from detour.lettering import with_foot
from detour.read import bands, main
from detour.tifxyz import write_surface
from detour.volume import Prediction

torch = pytest.importorskip("torch")
SPACING, AXIS = 8.0, (95.0, 92.0)  # x y


@pytest.fixture(scope="module")
def scan(tmp_path_factory):
    """A scan of blotches, 9.6 µm a voxel."""
    blotches = np.random.default_rng(3).integers(40, 250, (260, 48, 48), np.uint8)
    folder = str(tmp_path_factory.mktemp("scan") / "20250101000000-9.600um-test.zarr")
    write_level(folder, blotches.repeat(4, 0).repeat(4, 1).repeat(4, 2), 64, None)
    return folder


@pytest.fixture
def model(tmp_path, monkeypatch):
    """The small model, always in the same kind of number, so that two runs can be compared."""
    monkeypatch.setattr(ink.Model, "_settle", lambda self, exact: self._take(exact, torch.float32))
    return small_model(tmp_path)


def surface(folder, radius, z0, z1, upside_down=False, hole=False):
    """Most of a turn around the axis as a tifxyz folder, laid out for a reader on its inner side."""
    angle, z = np.arange(0, 2 * np.pi * 0.9, SPACING / radius), np.arange(z0, z1, SPACING)
    points = np.stack(np.broadcast_arrays(AXIS[0] + radius * np.cos(angle), AXIS[1] + radius * np.sin(angle), z[:, None]), -1)
    if hole:
        points[12:26, 20:40] = np.nan
    write_surface(points[::-1, ::-1] if upside_down else points, str(folder), SPACING, "a test", "20250101000000-surface-1.zarr", 1.0)
    return str(folder)


@pytest.fixture
def turns(tmp_path):
    """Three surfaces of different size, height and direction."""
    surface(tmp_path / "turns" / "t001", 82, 20, 500)
    surface(tmp_path / "turns" / "t002", 74, 150, 420)
    surface(tmp_path / "turns" / "t003", 80, 30, 510, upside_down=True, hole=True)
    return str(tmp_path / "turns")


def plainly(folder, scan, out, path, step, reverse=False):
    """The same reading in one go: lay the whole surface flat with `detour-layers` and read every window of it."""
    assert layers.main([folder, "--scan", scan, "-o", str(out), "--layers", "17"]) == 0
    stack = Prediction(os.path.join(out, os.path.basename(folder) + ".zarr"))
    flat = stack.read(0, tuple((0, n) for n in stack.shape))[:: -1 if reverse else 1]
    size = [max(n, 384) for n in flat.shape[1:]]
    whole = np.zeros((17, *size), np.uint8)
    whole[:, : flat.shape[1], : flat.shape[2]] = flat
    bell = np.outer(np.hanning(384), np.hanning(384))
    bell, total, weight, model = np.maximum(bell / bell.max(), 1e-3), np.zeros(size), np.zeros(size), ink.Model(path, "cpu")
    for top in {*range(0, size[0] - 384, step), size[0] - 384}:
        for left in {*range(0, size[1] - 384, step), size[1] - 384}:
            here = np.s_[top : top + 384, left : left + 384]
            total[here] += bell * model.read(whole[(slice(None), *here)][None])[0]
            weight[here] += bell
    return np.where(flat.any(0), 255 * (total / weight)[: flat.shape[1], : flat.shape[2]], 0)


def test_the_picture_is_that_of_one_whole_reading(scan, model, turns, tmp_path):
    assert main([turns, "--scan", scan, "-o", str(tmp_path / "ink"), "--model", model, "--step", "64", "--workers", "2"]) == 0
    for name in ("t001", "t002", "t003"):
        found = tifffile.imread(tmp_path / "ink" / f"{name}.tif")
        expected = plainly(os.path.join(turns, name), scan, tmp_path / "flat", model, 64)
        assert found.dtype == np.uint8 and found.shape == expected.shape and expected.max() > 60
        assert np.abs(found - expected).max() < 0.51, name
    assert not (tifffile.imread(tmp_path / "ink" / "t003.tif")[8 * 40 : 8 * 44, 8 * 25 : 8 * 30]).any()  # the hole, upside down


def test_the_other_side_of_the_sheet(scan, model, turns, tmp_path):
    name = os.path.join(turns, "t002")
    assert main([name, "--scan", scan, "-o", str(tmp_path / "ink"), "--model", model, "--reverse"]) == 0
    found = tifffile.imread(tmp_path / "ink" / "t002.tif")
    assert np.abs(found - plainly(name, scan, tmp_path / "flat", model, 256, reverse=True)).max() < 0.51
    assert np.abs(found - plainly(name, scan, tmp_path / "flat", model, 256)).max() > 20


def test_several_models_give_the_mean_of_what_they_see(scan, model, turns, tmp_path):
    other, name = str(tmp_path / "other.pth"), os.path.join(turns, "t002")
    weights = torch.load(model, weights_only=True)
    last = "network.task_heads.ink"
    weights["model"] |= {f"{last}.{kind}": weights["model"][f"{last}.{kind}"] * -0.5 for kind in ("weight", "bias")}
    torch.save(weights, other)
    found = {}
    for models in (model, other, f"{model},{other}"):
        assert main([name, "--scan", scan, "-o", str(tmp_path / str(len(found))), "--model", models]) == 0
        found[models] = tifffile.imread(tmp_path / str(len(found)) / "t002.tif").astype(float)
    one, two, both = found.values()
    assert np.abs(both - (one + two) / 2).max() < 1.01 and np.abs(one - two).max() > 20
    assert main([name, "--scan", scan, "-o", str(tmp_path / "2"), "--model", model]) == 1  # that folder holds the mean


def test_a_stopped_run_goes_on_where_it_was(scan, model, tmp_path, monkeypatch, capsys):
    surface(tmp_path / "turns" / "t001", 82, 20, 1000)
    surface(tmp_path / "turns" / "t002", 74, 500, 960, upside_down=True, hole=True)
    command = [str(tmp_path / "turns"), "--scan", scan, "--model", model, "--step", "192", "-o"]
    original, read, stop = ink.Model.read, [], [-1]

    def reading(self, windows):
        if len(read) == stop[0]:
            raise RuntimeError("stopped")
        read.append(len(windows))
        return original(self, windows)

    monkeypatch.setattr(ink.Model, "read", reading)
    assert main([*command, str(tmp_path / "whole")]) == 0
    windows, out = len(read), tmp_path / "parts"
    for after in (6, 5):
        stop[0] = len(read) + after
        with pytest.raises(RuntimeError, match="stopped"):
            main([*command, str(out)])
    stop[0], begun = -1, len(read)
    assert main([*command, str(out)]) == 0
    assert windows == 14 and len(read) - begun == 8  # three rows are left, and the one before them reaches into them
    for name in ("t001.tif", "t002.tif", "t001.jpg", "t002.jpg", "read.csv"):
        assert (out / name).read_bytes() == (tmp_path / "whole" / name).read_bytes(), name
    done = len(read)
    assert main([*command, str(out)]) == 0 and len(read) == done  # a finished run has nothing left to read
    assert main([*command[:-2], "96", "-o", str(out)]) == 1
    assert "Choose another output folder" in capsys.readouterr().err


def test_a_part_of_the_height_is_read_as_in_the_whole(scan, model, tmp_path, monkeypatch, capsys):
    """The picture keeps the shape of its surface, so that it still fits, and is empty where nothing was to be read."""
    surface(tmp_path / "turns" / "t001", 82, 20, 1000)
    surface(tmp_path / "turns" / "t002", 74, 500, 960, upside_down=True, hole=True)
    command = [str(tmp_path / "turns"), "--scan", scan, "--model", model, "--step", "192", "-o"]
    original, read = ink.Model.read, []
    monkeypatch.setattr(ink.Model, "read", lambda self, windows: read.append(len(windows)) or original(self, windows))
    assert main([*command, str(tmp_path / "whole")]) == 0
    assert main([*command, str(tmp_path / "part"), "--z0", "700", "--z1", "800"]) == 0
    assert (sum(read[:14]), sum(read[14:])) == (14, 10)  # of the five rows of windows on the first turn two don't reach these heights
    with open(tmp_path / "part" / "read.csv") as f:
        rows = list(csv.DictReader(f))
    # rows of points lie 8 apart, from height 20 down on the first turn and from 956 up on the second
    for row, first in zip(rows, (85, 20), strict=True):
        whole, part = (tifffile.imread(tmp_path / out / f"{row['name']}.tif") for out in ("whole", "part"))
        between = np.zeros(len(whole), bool)
        between[8 * first : 8 * (first + 12) + 1] = True
        assert part.shape == whole.shape and np.array_equal(part[between], whole[between]) and part.max() > 60 and not part[~between].any()
        assert float(row["height_mm"]) == pytest.approx(97 * 9.6e-3, abs=0.006) and float(row["area_cm2"]) == pytest.approx(0.04, abs=0.006)
        look = imagecodecs.jpeg_decode((tmp_path / "part" / f"{row['name']}.jpg").read_bytes())
        assert look.shape[0] - len(with_foot(np.zeros((1, look.shape[1], 3), np.uint8), row["name"], 19.2)) == 97 // 2 - 1
    capsys.readouterr()
    assert main([*command, str(tmp_path / "part"), "--z0", "700", "--z1", "900"]) == 1 and main([*command, str(tmp_path / "part")]) == 1
    assert capsys.readouterr().err.count("Choose another output folder") == 2


def test_what_is_written_about_the_surfaces(scan, model, turns, tmp_path, capsys):
    assert main([os.path.join(turns, "t00[13]"), "--scan", scan, "-o", str(tmp_path / "ink"), "--model", model]) == 0
    said = capsys.readouterr().out.splitlines()
    with open(tmp_path / "ink" / "read.csv") as f:
        rows = list(csv.DictReader(f))
    assert [row["name"] for row in rows] == ["t001", "t003"] and len(said) == 2 and said[0].startswith("t001: 4.4 x 4.5 mm, 0.2 cm2")
    for row in rows:
        found, look = tifffile.imread(tmp_path / "ink" / f"{row['name']}.tif"), (tmp_path / "ink" / f"{row['name']}.jpg").read_bytes()
        look = imagecodecs.jpeg_decode(look)
        drawn = found.shape[0] // 2, found.shape[1] // 2
        foot = with_foot(np.zeros((*drawn, 3), np.uint8), row["name"], 2 * 9.6)[drawn[0] :]
        assert abs(look[drawn[0] :].astype(int) - foot).max() < 60 and look.shape == (drawn[0] + len(foot), foot.shape[1], 3)
        assert abs(float(row["ink_cm2"]) - (found > 127).sum() * 9.6e-4**2) < 0.006
    assert (look[8 * 20 + 4 : 8 * 22 - 4, 8 * 12 + 4 : 8 * 15 - 4] > 250).all() and look[:40, :40].mean() < 230  # white in the hole, else papyrus
    with open(tmp_path / "ink" / "work" / "t001.json") as f:
        assert json.load(f)["found"]["area_cm2"] == pytest.approx(472 * 456 * 9.6e-4**2, rel=0.01)
    assert sorted(os.listdir(tmp_path / "ink" / "work")) == ["t001.json", "t003.json"]


def test_neighbours_are_laid_flat_together_where_they_lie_at_the_same_height():
    class Row:
        def __init__(self, name, *heights):
            self.name, self.heights, self.tops = name, heights, heights

        def first(self):
            return 0

        def along(self, row):
            return self.heights[row]

    order = [[(page.name, row) for page, row in band] for band in bands([Row("a", 0, 250, 500), Row("b", 240, 490), Row("c", -np.inf, 510)])]
    assert order == [[("c", 0)], [("a", 0)], [("a", 1), ("b", 0)], [("a", 2), ("b", 1), ("c", 1)]]


def test_clear_messages_for_wrong_input(scan, model, turns, tmp_path, capsys):
    rest = ["--scan", scan, "-o", str(tmp_path / "ink"), "--model"]
    for arguments, words in (
        ([turns, *rest, "reader-v5"], "argus-v3, reader-v4"),
        ([turns, *rest, model, "--step", "400"], "--step must be from 1 to 384"),
        ([turns, *rest, scan + "/0/.zarray"], "ink model"),
        ([str(tmp_path / "nowhere"), *rest, model], "nowhere holds no tifxyz surface"),
        ([turns, os.path.join(turns, "t001"), *rest, model], "same name"),
    ):
        assert main(arguments) == 1
        assert words in capsys.readouterr().err
