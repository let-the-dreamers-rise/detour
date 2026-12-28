"""The axis that is found in the map, in rolls whose core is known."""

import json

import numpy as np
import pytest
from scipy import ndimage as ndi
from small_roll import (
    CORE,
    PITCH,
    SHAPE,
    UM,
    round_the_core,
    write_level,
    write_scroll,
)

from detour import catalog, umbilicus
from detour.axis import load_axis
from detour.lines import UNIT
from detour.rays import Section
from detour.volume import Prediction, View


@pytest.fixture(scope="module", params=["round", "pressed"])
def found(request, tmp_path_factory):
    """What the command writes for such a roll, whose map also shows lines outside it."""
    folder, pressed = tmp_path_factory.mktemp(request.param), request.param == "pressed"
    names = write_scroll(str(folder), "in", pressed=pressed, edge=0 if pressed else 2)
    assert umbilicus.main([*names[:3], "-o", str(folder / "found.json"), "--workers", "2"]) == 0
    return pressed, names, folder / "found.json"


def test_the_axis_runs_through_the_middle_of_the_core(found):
    """In the pressed roll this is anywhere along the slit: every sheet goes round all of it."""
    pressed, _, path = found
    axis = load_axis(str(path))
    off, _ = round_the_core(axis.x, axis.y, axis.z, pressed)
    assert off.max() < CORE / 5


def test_the_file_says_which_scan_it_belongs_to(found):
    """What villa's reader of such files asks for: all three lengths of the scan as whole numbers, its name and how large its voxels are."""
    pressed, names, path = found
    with open(path) as f:
        file = json.load(f)
    about, z = file["metadata"], [p["z"] for p in file["control_points"]]
    high = SHAPE[0] // 2 if pressed else SHAPE[0]
    assert about["volume"] == names[2].rsplit("/", 1)[1] and about["voxelsize_um"] == pytest.approx(UM, abs=1e-3)
    assert [about[f"volume_{k}"] for k in ("slices", "height", "width")] == [high, SHAPE[1], SHAPE[2] + 170 * pressed]
    assert z == sorted(z) and z[0] < 60 and z[-1] > high - 60 and len(z) == about["total_points"]


def test_only_the_heights_asked_for_are_looked_at(found, tmp_path, monkeypatch):
    _, names, _ = found
    monkeypatch.setattr(umbilicus, "EVERY", 64.0)
    assert umbilicus.main([*names[:3], "-o", str(tmp_path / "part.json"), "--z0", "150", "--z1", "200"]) == 0
    axis = load_axis(str(tmp_path / "part.json"))
    assert 100 < axis.z[0] < 150 and 200 < axis.z[-1] < 250


def test_a_scroll_is_taken_by_its_name(found, tmp_path, monkeypatch):
    _, names, path = found
    monkeypatch.setattr(catalog, "scroll_files", {"PHerc0001": (names[0], names[2])}.get)
    assert umbilicus.main(["PHerc0001", "-o", str(tmp_path / "axis.json"), "--workers", "2"]) == 0
    assert (tmp_path / "axis.json").read_text() == path.read_text()


@pytest.fixture(scope="module")
def bent(tmp_path_factory):
    """The map of a round roll whose core runs 300 units to the side within 100 units of height, and the way of its core."""
    folder = str(tmp_path_factory.mktemp("bent") / "20260101000000-surface-1-surface-L0-th0.5.zarr")
    heights, aside = (0.0, 500, 600, 1024), (200.0, 200, 500, 500)
    z, y, x = np.ogrid[:512, :200, :352]
    r = 2 * np.hypot(y - 100, x - np.interp(2 * z, heights, aside) / 2)
    write_level(folder, np.uint8(255 * ((r > CORE) & (r < CORE + 6 * PITCH) & (r % PITCH < 4))), 64, None)
    return View(Prediction(folder), 0, UM / UNIT), lambda z: np.interp(z, heights, aside)


def test_the_axis_follows_a_core_that_runs_to_the_side(bent, monkeypatch):
    """Where it moves more to the side than upwards, more cross-sections are looked at. Without them it would cut the corners."""
    view, core = bent
    monkeypatch.setattr(umbilicus, "EVERY", 128.0)
    off, looked = [], []
    for nearest in (24.0, np.inf):
        monkeypatch.setattr(umbilicus, "NEAREST", nearest)
        axis = umbilicus.find_axis(view)
        z = np.arange(20.0, 1000, 10)
        off.append(np.abs(axis.at(z)[:, 0] - core(z)).max())
        looked.append(axis.z[1:-1])
    assert off[0] < 50 and off[1] > 80
    more = np.setdiff1d(*looked)
    assert set(looked[1]) < set(looked[0]) and len(more) > 2 and more.min() > 448 and more.max() < 704


def test_cross_sections_close_together_do_not_outweigh_the_others():
    """Two places at every height. Over most of the height one is the warmer, and in ten cross-sections side by side the other."""
    heights = np.r_[0.0, 512, 1024 + 16 * np.arange(10), 1680, 2192]
    dense = np.arange(len(heights)) // 2 % 6 > 0
    dense[-2:] = False
    places = [np.array([[0.0, 0], [0, 150]])] * len(heights)
    cost = [np.array([0.0, 1.2]) if not d else np.array([1.2, 0.0]) for d in dense]
    assert dense.sum() == 10
    assert (umbilicus.calmest(places, cost, heights) == 0).all()
    even = umbilicus.calmest(places, cost, 512.0 * np.arange(len(heights)))
    assert (even[dense, 1] == 150).all() and (even[~dense, 1] == 0).all()


def test_packing_is_not_taken_for_papyrus():
    """Beside a small roll lies four times as much of a material whose walls run all ways."""
    y, x = np.mgrid[:480, :1200]
    r = np.hypot(y - 240, x - 170)
    noise = ndi.gaussian_filter(np.random.default_rng(3).normal(size=y.shape), 2.0)
    foam, wound = (np.abs(noise) < 0.15 * noise.std()) & (x > 340), (r > 25) & (r < 130) & (r % 5 < 2)
    assert (foam.sum() / (x > 340).sum()) > 0.3 * (wound.sum() / (r < 130).sum())
    section = Section.of(np.uint8(255 * (foam | wound))[None], 0.0, 0.0, 16.0, umbilicus.PIXELS)
    inside = umbilicus.roll(section)
    within = r[2::4, 2::4] < 130
    assert inside[~within].sum() < 0.05 * within.sum() and inside[within].mean() > 0.9
    warm = np.array(np.unravel_index(np.argmax(umbilicus.warmth(section, inside)), [n + 1 for n in inside.shape])) * 4
    assert np.hypot(*(warm - (240, 170))) < 10


def test_papyrus_whose_map_breaks_up_still_belongs_to_the_roll():
    """In a third of this roll the lines run all ways, as they do where a surface map finds no clear sheets."""
    y, x = np.mgrid[-240:240, -240:240]
    r, noise = np.hypot(y, x), ndi.gaussian_filter(np.random.default_rng(4).normal(size=y.shape), 2.0)
    torn, wound = np.abs(np.arctan2(y, x)) < np.pi / 3, r % 5 < 2
    paper = np.where(torn, np.abs(noise) < 0.5 * noise.std(), wound) & (r > 15) & (r < 200)
    section = Section.of(np.uint8(255 * paper)[None], 0.0, 0.0, 16.0, umbilicus.PIXELS)
    inside, within = umbilicus.roll(section), r[2::4, 2::4] < 200
    assert inside[within].mean() > 0.9 and inside[~within].sum() < 0.05 * within.sum()
    warm = np.array(np.unravel_index(np.argmax(umbilicus.warmth(section, inside)), [n + 1 for n in inside.shape])) * 4 - 240
    assert np.hypot(*warm) < 100  # half of the way to where the sound two thirds alone would have it


def test_a_roll_that_is_broken_open_keeps_its_axis():
    """In a quarter of this roll the sheets run straight from its core to the outside, like the pages of an open book."""
    y, x = np.mgrid[-240:240, -240:240]
    r, way = np.hypot(y, x), np.abs(np.arctan2(y, x))
    paper = np.where(way < np.pi / 4, y % 5 < 2, r % 5 < 2) & (r > 12) & (r < 200)
    section = Section.of(np.uint8(255 * paper)[None], 0.0, 0.0, 16.0, umbilicus.PIXELS)
    warm = np.unravel_index(np.argmax(umbilicus.warmth(section, umbilicus.roll(section))), [n // 4 + 1 for n in y.shape])
    assert np.hypot(*(np.array(warm) * 4 - 240)) < 10  # if heat could leave along the pages, it would be 160 off


def test_what_is_wrong_is_named(found, tmp_path, capsys):
    _, names, _ = found
    empty = tmp_path / "20260101000000-surface-1-surface-L0-th0.5.zarr" / "0"
    empty.mkdir(parents=True)
    with open(f"{names[0]}/0/.zarray") as f:
        (empty / ".zarray").write_text(f.read())
    out = ["-o", str(tmp_path / "axis.json")]
    for change, words in (
        ([str(empty.parent), *names[1:3]], "no roll"),
        ([*names[:3], "--z0", "5000"], "no roll"),
        ([*names[:3], "--z0", "200", "--z1", "100"], "--z1"),
        ([*names[:3], "--workers", "0"], "--workers"),
        ([*names[:3], "--voxel-um", "-1"], "--voxel-um"),
    ):
        assert umbilicus.main([*change, *out]) == 1
        assert words in capsys.readouterr().err
    assert not (tmp_path / "axis.json").exists()
