"""What lies between two lines, on a small artificial scroll whose map misses one sheet at one place and shows one twice at another."""

from pathlib import Path

import numpy as np
import pytest
from small_roll import (
    APART,
    CORE,
    EDGE,
    PITCH,
    TURNS,
    radius,
    round_the_core,
    write_scroll,
)

from detour.barcode import Likeness
from detour.between import BEYOND, NAMES, Judge, Pairs, brightness
from detour.lines import RAYS, Lines, Ring, across_border
from detour.rays import KNOT, straight_rays
from detour.slabs import Slab, open_scroll, slab_heights

MISSING, TWICE = (6, 0.30, 0.33), (3, 0.60, 0.63)
JUDGES = sorted((Path(__file__).parents[1] / "judges").glob("*.npz"))


def read(names, *parts):
    """Slabs that hold these parts of the rows, the brightness found in them, the rays, and the scroll."""
    scroll = open_scroll(names[0], names[2], names[4])
    heights = slab_heights(scroll, 100, 612)[0]
    rays, light = straight_rays(scroll.axis, heights[0], heights[-1], 400.0 + BEYOND + KNOT), []

    def shown(lines):
        light.append(brightness(scroll.scan, rays, lines))
        return light[-1]

    return *(Slab.read(scroll, rays, heights[part], Judge(), Likeness.load().names, shown, 2) for part in parts), light, rays, scroll


@pytest.fixture(scope="module")
def slabs(tmp_path_factory):
    """Two slabs, one on top of the other, the brightness found in them, the rays, and the scroll."""
    return read(write_scroll(str(tmp_path_factory.mktemp("scroll")), "in", MISSING, TWICE), slice(32), slice(32, None))


def true_turns(slab):
    """The turn that every line lies on, from its radius and angle, and the depth below the inner face."""
    lines = slab.ring.lines
    a = np.repeat(np.tile(np.arange(RAYS) / RAYS, len(lines.heights)), lines.count.ravel())
    along = (lines.radius - CORE - 1.5 * np.sin(6 * np.pi * a)) / PITCH - (1 - a)
    turn = np.floor(along + 0.25).astype(int)
    return a, turn, (along - turn) * PITCH


def test_the_brightness_of_air_and_papyrus_is_found(slabs):
    for air, papyrus in slabs[2]:
        assert air == pytest.approx(48, abs=3)
        assert papyrus == pytest.approx(112, abs=9)


class Pressed:
    """The scan of the small roll as if its sheets lay so close together that no gap between them is as dark as air."""

    def __init__(self, scan):
        self.scan, self.size, self.half, self.shape = scan, scan.size, scan.half, scan.shape

    def read(self, box, planes):
        image = self.scan.read(box, planes=planes)
        y, x = np.mgrid[tuple(slice(*side) for side in box[1:])]
        r, a = round_the_core(x, y, planes[0])
        return np.where((r > radius(0, a, "in")) & (r < radius(TURNS, a, "in")), np.maximum(image, 70 + image % 16), image)


def test_air_is_found_where_none_shows_between_the_sheets(slabs):
    air, papyrus = brightness(Pressed(slabs[4].scan), slabs[3], slabs[0].ring.lines)
    assert air == pytest.approx(48, abs=3)
    assert papyrus == pytest.approx(112, abs=9)


def test_the_readings_show_missed_and_doubled_sheets(slabs):
    slab = slabs[0]
    pairs, ring = slab.pairs, slab.ring
    _, turn, _ = true_turns(slab)
    first = np.full(ring.patches, -1)
    first[ring.patch[::-1]] = np.arange(len(ring.patch))[::-1]  # a line of every patch
    inner, outer = first[pairs.inner], first[pairs.outer]
    use, step = (inner >= 0) & (outer >= 0) & (pairs.rays > 16), turn[outer] - turn[inner]
    for wanted, gap, sheets, least in ((0, APART, 1, 700), (1, PITCH, 2, 100_000), (2, 2 * PITCH, 3, 700)):
        k = use & (step == wanted)
        assert pairs.rays[k].sum() > least
        assert np.median(pairs.get("gap")[k]) == pytest.approx(gap, abs=0.5)
        assert np.median(pairs.get("sheets")[k]) == pytest.approx(sheets, abs=0.1)
    single, double = (np.median(pairs.get("weight")[use & (step == n)]) for n in (1, 2))
    assert double == pytest.approx(2 * single, rel=0.25)
    air = [np.median(pairs.get("air")[use & (step == n)]) for n in (0, 1)]
    assert air[0] < 1.5 and air[1] > 4


@pytest.mark.parametrize("path", [None, *JUDGES], ids=lambda path: path.stem if path else "shipped")
def test_the_count_is_right_where_the_map_is_not(slabs, path):
    slab, judge = slabs[0], Judge(path)
    _, turn, _ = true_turns(slab)
    priced = Slab(slab.ring, slab.pairs, *judge.costs(slab.pairs, judge.odds(slab.pairs, slab.ring)))
    found = priced.count(-1, 2)[0][slab.ring.patch]
    inside = (turn >= 0) & (turn < TURNS) & (slab.ring.patch >= 0)
    assert inside.mean() > 0.99
    assert len(np.unique((found - turn)[inside])) == 1


def test_lines_outside_the_papyrus_count_for_nothing(tmp_path):
    """Maps show lines along the edge of a scan that is cut out, a few behind each other."""
    slab = read(write_scroll(str(tmp_path), "in", edge=3), slice(16))[0]
    outside = slab.ring.lines.radius > EDGE - 4
    assert outside.mean() > 0.15
    assert np.all(slab.ring.patch[outside] == -1) and np.mean(slab.ring.patch[~outside] >= 0) > 0.99
    gone = np.setdiff1d(np.arange(slab.ring.patches), slab.ring.patch)
    known = np.concatenate([slab.pairs.inner, slab.pairs.outer, *slab.ring.links[:2], *slab.ring.seam[:2]])
    assert len(gone) and not np.isin(known, gone).any()


def test_a_slab_comes_back_from_its_arrays(slabs, tmp_path):
    slab = slabs[0]
    np.savez(tmp_path / "s.npz", **slab.arrays())
    with np.load(tmp_path / "s.npz") as f:
        again = Slab.of(dict(f))
    assert np.array_equal(again.ring.lines.radius, slab.ring.lines.radius)
    turn, flow = slab.count(-1, 2)
    assert all(np.array_equal(a, b) for a, b in zip(again.count(-1, 2), (turn, flow)))
    assert np.allclose(again.codes(turn, -1), slab.codes(turn, -1), atol=2e-2, equal_nan=True)


def test_lines_far_from_the_core_keep_their_place(slabs):
    """A slab is kept with two bytes for every distance: that once put all papyrus beyond 38 mm at a wrong place."""
    slab = slabs[0]
    lines = slab.ring.lines
    far = Slab(Ring(Lines(lines.count, lines.radius + 16_000, lines.heights), *list(vars(slab.ring).values())[1:]), slab.pairs, slab.up, slab.down)
    assert np.array_equal(Slab.of({k: np.asarray(v) for k, v in far.arrays().items()}).ring.lines.radius, lines.radius + 16_000)


def test_the_border_between_two_slabs_links_the_same_turns(slabs):
    low, high, _, rays, _ = slabs
    a, b, weight = across_border(low.ring, high.ring, rays)
    t = [np.zeros(s.ring.patches, int) for s in (low, high)]
    for s, v in zip((low, high), t):
        v[s.ring.patch] = true_turns(s)[1]
    assert weight[t[0][a] == t[1][b]].sum() > 0.999 * weight.sum() > 100


def test_the_judge_sees_two_turns_in_a_wide_and_heavy_gap(slabs):
    """One pair of an even piece of the roll is given the readings of two sheets."""
    slab = slabs[0]
    turns, cells = 12, 16
    patch = np.arange(turns * cells * cells).reshape(turns, cells, cells)
    readings = np.zeros((patch[1:].size, len(NAMES)))
    middle = {q: np.median(slab.pairs.get(q)) for q in slab.pairs.names} | {"spread": 1.0, "lines": 6.0}
    for q, v in middle.items():
        readings[:, NAMES.index(q)] = v
    pairs = Pairs(patch[:-1].ravel(), patch[1:].ravel(), np.full(patch[1:].size, 64), readings, NAMES)
    links = [np.r_[v[0].ravel(), v[1].ravel()] for v in ((patch[:, :-1], patch[:, :, :-1]), (patch[:, 1:], patch[:, :, 1:]))]
    ring = Ring(None, None, patch.size, None, None, (*links, np.full(len(links[0]), 8.0)), None)
    here = np.flatnonzero(pairs.inner == patch[5, 8, 8])[0]
    judge = Judge()
    odds = judge.odds(pairs, ring)
    assert np.allclose(odds.sum(1), 1) and odds[here].argmax() == 1
    for q, v in (("gap", 2 * PITCH), ("weight", 16.0), ("sheets", 3.0)):
        readings[here, NAMES.index(q)] = v
    odds = judge.odds(pairs, ring)
    assert odds[here].argmax() == 2
    up, down = judge.costs(pairs, odds)
    wish = np.arange(len(up))
    price = np.array([up[:, here] @ np.maximum(n - wish, 0) + down[:, here] @ np.maximum(wish - n, 0) for n in range(3)])
    assert np.allclose(np.exp(-price) / np.exp(-price).sum(), np.maximum(odds[here], 0.002), atol=0.003)


def test_a_judge_of_other_readings_is_refused(tmp_path):
    trees = dict(Judge().trees)
    trees["names"] = trees["names"][::-1]
    np.savez(tmp_path / "other.npz", **trees)
    with pytest.raises(ValueError, match="other readings"):
        Judge(tmp_path / "other.npz")
