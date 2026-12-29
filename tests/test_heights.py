"""Heights compared with each other, on a made-up strip that every height shows with its own noise."""

from itertools import pairwise

import numpy as np
import pytest

from detour import heights
from detour.barcode import HIGH, PLACES, Likeness, evened
from detour.heights import (
    BANDS,
    BLOCK,
    SECTOR,
    SHIFTS,
    WAVES,
    Kin,
    Look,
    at_odds,
    compared,
    evidence,
    in_heights,
    left,
    outvoted,
    own_look,
    saved,
    settle,
)

TURNS, READINGS, HEIGHTS = 24, 4, 6
KIN = Kin(  # neighbouring places are alike and the noise is not, so short waves tell little
    np.zeros(READINGS),
    np.eye(READINGS),
    np.repeat(np.where(np.array(WAVES[1:]) <= 9, 0.2, 0.8), READINGS).reshape(1, -1, READINGS),
    np.array([1]),
)


def strip(seed, turns=TURNS + 8):
    """The papyrus itself: readings at every place, with a few turns more than are counted."""
    v = np.random.default_rng(seed).normal(size=(turns * PLACES + 4, READINGS))
    return sum(v[k : len(v) - 4 + k] for k in range(5)) / np.sqrt(5)


def shown(truth, seed, off=(), noise=0.6):
    """What a height shows under each of its numbers: `off` lists parts (first turn, last turn, places, short) whose numbers are too low by `short`."""
    at = np.arange(TURNS * PLACES)
    for first, last, places, short in off:
        turn, place = np.divmod(np.arange(TURNS * PLACES), PLACES)
        at[(turn >= first) & (turn <= last) & np.isin(place, places)] += short * PLACES
    rng = np.random.default_rng(seed)
    return np.stack([evened(truth[at] + rng.normal(0, noise, (len(at), READINGS))) for _ in range(BANDS)])


def roll(seed, off=None, truth=None):
    """All heights of a roll with the z where each begins and ends; `off` holds the wrong parts of each height."""
    truth, off = strip(seed) if truth is None else truth, off or {}
    return [(shown(truth, 100 * seed + k, off.get(k, ())), [1000 * k, 1000 * k + 900]) for k in range(HEIGHTS)]


ALL_ROUND = range(PLACES)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_heights_that_agree_are_not_at_odds(seed):
    assert at_odds(roll(seed), KIN) == []


@pytest.mark.parametrize("short", [1, -1, 3])
def test_a_part_with_other_numbers_is_named_with_its_place_and_its_size(short):
    found = at_odds(roll(4, {2: [(8, 15, ALL_ROUND, short)], 3: [(8, 15, ALL_ROUND, short)]}), KIN)
    assert found == [{"z": [2000, 3900], "turns": [8, 15], "short": short, "cells": 2 * 2 * PLACES // SECTOR}]


def test_a_mistake_that_does_not_go_all_the_way_round_is_named():
    three_quarters = range(3 * SECTOR)
    (found,) = at_odds(roll(5, {k: [(8, 15, three_quarters, 1)] for k in (4, 5)}), KIN)
    assert (found["z"], found["turns"], found["short"]) == ([4000, 5900], [8, 15], 1)
    assert 6 <= found["cells"] <= 12  # 12 are wrong, of which the outer ones also see the right numbers beside them


def test_only_turns_that_the_height_has_are_named():
    """With numbers that are six too high it has no turns 0 to 5, and what it does have there shows at the others under other numbers."""
    parts = roll(13)
    codes, z = parts[2]
    parts[2] = (np.concatenate([np.full((BANDS, 6 * PLACES, READINGS), np.nan), codes], 1), z)
    (found,) = at_odds(parts, KIN)
    assert (found["z"], found["short"]) == ([2000, 2900], -6)
    assert found["turns"] == [7, 27]  # of its turns 6 to 29 the first and the last ones hardly have any around them to be told from


def test_every_area_is_named_by_itself_the_largest_first():
    found = at_odds(roll(6, {1: [(16, 19, ALL_ROUND, 1)], 4: [(4, 11, ALL_ROUND, 2)]}), KIN)
    assert [(a["z"], a["turns"], a["short"]) for a in found] == [([4000, 4900], [4, 11], 2), ([1000, 1900], [16, 19], 1)]


def test_what_most_heights_say_counts_as_right():
    wrong = {k: [(8, 15, ALL_ROUND, 1)] for k in range(4)}
    (found,) = at_odds(roll(7, wrong), KIN)
    assert (found["z"], found["turns"], found["short"]) == ([4000, 5900], [8, 15], -1)


def test_an_area_of_too_few_cells_is_not_named(monkeypatch):
    parts = roll(8, {2: [(8, 11, ALL_ROUND, 1)]})
    assert [a["cells"] for a in at_odds(parts, KIN)] == [PLACES // SECTOR]
    monkeypatch.setattr(heights, "CELLS", PLACES // SECTOR + 1)
    assert at_odds(parts, KIN) == []


def test_nothing_is_said_of_heights_that_have_nothing_in_common():
    assert at_odds([(shown(strip(20 + k), k), [1000 * k, 1000 * k + 900]) for k in range(HEIGHTS)], KIN) == []


def test_nothing_is_said_where_the_heights_contradict_each_other(monkeypatch):
    """No corrections suit all pairs then, however much the best ones save."""
    wanted = np.random.default_rng(0).integers(len(SHIFTS), size=(HEIGHTS, HEIGHTS))
    loss = 20.0 * (np.arange(len(SHIFTS)) != wanted[..., None]) * np.triu(np.ones((HEIGHTS, HEIGHTS)), 1)[..., None]
    monkeypatch.setattr(heights, "compared", lambda looks, kin: np.broadcast_to(loss, (TURNS // BLOCK, PLACES // SECTOR, *loss.shape)))
    assert at_odds(roll(9), KIN) == []
    monkeypatch.setattr(heights, "LEFT", 1.0)
    assert len(at_odds(roll(9), KIN)) > 0


def test_little_is_left_where_the_corrections_are_right():
    loss = compared([Look.of(codes, KIN) for codes, _ in roll(9, {2: [(8, 15, ALL_ROUND, 1)]})], KIN)
    c = settle(loss)
    assert np.array_equal(np.unique(np.nonzero(c)[2]), [2]) and saved(loss, c)[c != 0].min() > heights.SURE
    inner = left(loss, c)[1:-1]
    assert inner.max() < 0.1 and left(loss, np.zeros_like(c))[2:4].min() > inner.max()


def test_of_two_heights_that_differ_nobody_can_say_which_is_right():
    parts = roll(10, {1: [(8, 15, ALL_ROUND, 1)]})
    assert [a["z"] for a in at_odds(parts[:3], KIN)] == [[1000, 1900]]
    assert at_odds(parts[:2], KIN) == at_odds(parts[:1], KIN) == at_odds([], KIN) == []


def test_where_as_many_heights_say_the_one_as_the_other_nobody_can_say_which_is_right():
    wrong = {k: [(8, 15, ALL_ROUND, 1)] for k in range(3)}
    assert at_odds(roll(7, wrong), KIN) == []


@pytest.mark.parametrize(
    "said, blamed",
    [
        ({(0, 1): 0, (0, 2): -1, (1, 2): -1}, [2]),
        ({(1, 2): -1}, []),
        ({(1, 2): 1, (1, 3): 1, (1, 4): 1, (2, 3): 0, (2, 4): 0, (3, 4): 0}, [1]),
    ],
    ids=["two against one", "one against one", "three against one"],
)
def test_only_heights_that_can_be_compared_have_a_vote_and_are_blamed(said, blamed):
    """`said` holds the shifts of those pairs of the five heights that can be compared. The others go along with the heights next to them."""
    loss = np.zeros((1, 1, 5, 5, len(SHIFTS)))
    for (low, high), shift in said.items():
        loss[0, 0, low, high] = heights.MOST * (SHIFTS != shift)
    c = settle(loss)
    assert np.flatnonzero(outvoted(loss, c)[0, 0]).tolist() == blamed


def test_strips_of_other_lengths_are_compared_as_far_as_they_go():
    parts = roll(11, {2: [(8, 15, ALL_ROUND, 1)]})
    parts[4] = (parts[4][0][:, : 12 * PLACES], parts[4][1])
    (found,) = at_odds(parts, KIN)
    assert (found["z"], found["turns"], found["short"]) == ([2000, 2900], [8, 15], 1)


@pytest.mark.parametrize("shift", [-2, 0, 1])
def test_the_papyrus_of_another_turn_is_recognised_there(shift):
    truth = strip(12)
    a, b = (Look.of(shown(truth, seed, [(0, TURNS, ALL_ROUND, 3 + by)]), KIN) for seed, by in ((1, shift), (2, 0)))
    best = SHIFTS[evidence(a, b, KIN.tie(1)).argmax(1)]
    assert (best[3 * PLACES : -3 * PLACES] == shift).mean() > 0.99


def test_papyrus_that_has_slid_round_a_little_is_the_same_papyrus():
    """The rays of two heights don't always meet the very same place of a turn."""
    truth = strip(13)
    a, b = Look.of(shown(truth, 1), KIN), Look.of(shown(np.roll(truth, 4, 0), 2), KIN)
    e = evidence(a, b, KIN.tie(1))
    assert (SHIFTS[e.argmax(1)] == 0)[PLACES:-PLACES].mean() > 0.99


def test_what_a_ray_shows_on_every_turn_tells_nothing_about_a_turn():
    codes, ray = shown(strip(14), 1), np.random.default_rng(0).normal(0, 3, (PLACES, READINGS))
    plain = own_look(codes)
    assert np.isfinite(plain).mean() > 0.8
    assert np.allclose(plain, own_look(codes + np.tile(ray, (TURNS, 1))), equal_nan=True)


def test_a_place_with_a_reading_missing_is_not_known():
    codes, gap = shown(strip(15), 1), np.arange(TURNS * PLACES) // 20 == 25
    before = Look.of(codes, KIN).known
    codes[:, gap, 1] = np.nan
    assert before[gap].all() and np.array_equal(Look.of(codes, KIN).known, before & ~gap)


@pytest.mark.parametrize(("codes", "sizes"), [(4, [2, 2]), (5, [3, 2]), (1, [1]), (3, [3])])
def test_a_slab_is_cut_into_heights(codes, sizes):
    z = 3000 + 8.0 * np.arange(codes * HIGH)
    parts = in_heights(np.arange(codes)[:, None, None] * np.ones((1, PLACES, READINGS)), z)
    assert [len(v) for v, _ in parts] == sizes
    assert np.array_equal(np.concatenate([v[:, 0, 0] for v, _ in parts]), np.arange(codes))
    assert parts[0][1][0] == z[0] and parts[-1][1][1] == z[-1]
    assert all(b[1][0] - a[1][1] == 8 for a, b in pairwise(parts))


def test_the_weights_that_come_with_the_package_fit_its_readings():
    kin = Kin.load()
    assert len(kin.mean) == len(kin.into) == len(Likeness.load().names)
    assert kin.ties.shape == (len(kin.apart), len(WAVES) - 1, kin.into.shape[1])
    assert (kin.ties >= 0).all() and (kin.ties < 1).all()
    assert [np.flatnonzero((kin.ties == kin.tie(d)).all((1, 2)))[0] for d in (1, 2, 3, 4, 5, 17)] == [0, 1, 2, 2, 3, 3]
