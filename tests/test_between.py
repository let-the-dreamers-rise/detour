"""What lies between two lines, on a small artificial scroll whose map misses one sheet at one place and shows one twice at another."""

import numpy as np
import pytest
from small_roll import CORE, PITCH, TURNS, write_scroll

from detour.barcode import Likeness
from detour.between import NAMES, Judge, Pairs, brightness
from detour.lines import RAYS, Ring, across_border
from detour.slabs import Slab, open_scroll, slab_heights

MISSING, TWICE = (6, 0.30, 0.33), (3, 0.60, 0.63)


@pytest.fixture(scope="module")
def slabs(tmp_path_factory):
    """Two slabs, one on top of the other."""
    names = write_scroll(str(tmp_path_factory.mktemp("scroll")), "in", MISSING, TWICE)
    scroll = open_scroll(names[0], names[2], names[4])
    heights = slab_heights(scroll, 100, 612)[0]
    light = []

    def read(z):
        return Slab.read(
            scroll, z, 400.0, Judge(), Likeness.load().names, lambda lines: light.append(brightness(scroll.scan, scroll.axis, lines)) or light[-1], 2
        )

    return read(heights[:32]), read(heights[32:]), light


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


def test_the_readings_show_missed_and_doubled_sheets(slabs):
    slab, _, _ = slabs
    pairs, ring = slab.pairs, slab.ring
    _, turn, _ = true_turns(slab)
    first = np.full(ring.patches, -1)
    first[ring.patch[::-1]] = np.arange(len(ring.patch))[::-1]  # a line of every patch
    inner, outer = first[pairs.inner], first[pairs.outer]
    use, step = (inner >= 0) & (outer >= 0) & (pairs.rays > 16), turn[outer] - turn[inner]
    for wanted, gap, sheets, least in ((0, 8, 1, 700), (1, PITCH, 2, 100_000), (2, 2 * PITCH, 3, 700)):
        k = use & (step == wanted)
        assert pairs.rays[k].sum() > least
        assert np.median(pairs.get("gap")[k]) == pytest.approx(gap, abs=0.5)
        assert np.median(pairs.get("sheets")[k]) == pytest.approx(sheets, abs=0.1)
    single, double = (np.median(pairs.get("weight")[use & (step == n)]) for n in (1, 2))
    assert double == pytest.approx(2 * single, rel=0.25)
    air = [np.median(pairs.get("air")[use & (step == n)]) for n in (0, 1)]
    assert air[0] < 1.5 and air[1] > 4


def test_the_count_is_right_where_the_map_is_not(slabs):
    slab, _, _ = slabs
    _, turn, _ = true_turns(slab)
    found = slab.count(-1, 2)[slab.ring.patch]
    inside = (turn >= 0) & (turn < TURNS) & (slab.ring.patch >= 0)
    assert inside.mean() > 0.99
    assert len(np.unique((found - turn)[inside])) == 1


def test_a_slab_comes_back_from_its_arrays(slabs, tmp_path):
    slab, _, _ = slabs
    np.savez(tmp_path / "s.npz", **slab.arrays())
    with np.load(tmp_path / "s.npz") as f:
        again = Slab.of(dict(f))
    assert np.array_equal(again.ring.lines.radius, slab.ring.lines.radius)
    assert np.array_equal(again.count(-1, 2), slab.count(-1, 2))
    assert np.allclose(again.codes(again.count(-1, 2), -1), slab.codes(slab.count(-1, 2), -1), atol=2e-2, equal_nan=True)


def test_the_border_between_two_slabs_links_the_same_turns(slabs):
    low, high, _ = slabs
    a, b, weight = across_border(low.ring, high.ring)
    t = [np.zeros(s.ring.patches, int) for s in (low, high)]
    for s, v in zip((low, high), t):
        v[s.ring.patch] = true_turns(s)[1]
    assert weight[t[0][a] == t[1][b]].sum() > 0.999 * weight.sum() > 100


def test_the_judge_sees_two_turns_in_a_wide_and_heavy_gap(slabs):
    """One pair of an even piece of the roll is given the readings of two sheets."""
    slab, _, _ = slabs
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
    price = [up[:n, here].sum() + down[n + 1 :, here].sum() for n in range(3)]
    assert np.allclose(np.exp(-np.array(price)) / np.exp(-np.array(price)).sum(), np.maximum(odds[here], 0.002), atol=0.02)


def test_a_judge_of_other_readings_is_refused(tmp_path):
    trees = dict(Judge().trees)
    trees["names"] = trees["names"][::-1]
    np.savez(tmp_path / "other.npz", **trees)
    with pytest.raises(ValueError, match="other readings"):
        Judge(tmp_path / "other.npz")
