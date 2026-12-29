"""What a count says against itself: a core that begins elsewhere, sheets that change their number from row to row, heights at odds."""

import numpy as np
import pytest

from detour.axis import Axis
from detour.doubts import (
    APART,
    NAMED,
    adrift,
    end_turns,
    kept_numbers,
    odds_in_words,
    torn_apart,
    torn_in_words,
)
from detour.rays import RAYS, straight_rays
from detour.sheets import FILLED
from detour.slabs import FINE

HEIGHTS = 8.0 * np.arange(64)
TURNS, CORE, PITCH = 10, 300.0, 18.0  # units
ASIDE = Axis(np.array([0.0, 128, 256, 512]), np.array([-100.0, -100, 100, 100]), np.zeros(4), "it runs 200 units to the side within 16 rows")


@pytest.fixture(scope="module")
def rays():
    return straight_rays(ASIDE, HEIGHTS[0], HEIGHTS[-1], CORE + PITCH * TURNS + 150)


@pytest.fixture
def stored():
    """Ten round turns that all stand upright round x = y = 0, as they are met by rays from an axis that runs to the side."""
    x, angle = np.interp(HEIGHTS, ASIDE.z, ASIDE.x)[:, None], np.arange(RAYS) / RAYS * 2 * np.pi
    radius = CORE + PITCH * np.arange(TURNS)[:, None, None]
    return np.uint16(np.round((np.sqrt(radius**2 - (x * np.sin(angle)) ** 2) - x * np.cos(angle)) * FINE))


def test_a_sheet_keeps_its_number_where_the_axis_runs_to_the_side(rays, stored):
    """There the same sheet lies 12 units further along the same ray in the next row, and the sheet beside it only 6."""
    along = np.abs(np.diff(stored[5].astype(int), axis=0)).max() / FINE
    assert along > 12 and PITCH - along < 6
    assert (kept_numbers(stored, HEIGHTS, rays) == 1).all()


def test_rows_from_which_on_the_numbers_are_others_are_named(rays, stored):
    raised = np.concatenate([np.zeros_like(stored[:1]), stored])
    raised[:-1, :40] = stored[:, :40]
    raised[-1, :40] = 0
    kept = kept_numbers(raised, HEIGHTS, rays, workers=2)
    assert kept[39] == 0 and (np.delete(kept, 39) == 1).all()
    assert torn_apart(kept, HEIGHTS) == [[HEIGHTS[39], HEIGHTS[40]]]


def test_a_part_of_the_turns_with_another_number_is_no_tear(rays, stored):
    """As where a sheet splits near the core. Here one of ten sheets ends, three go on with another number, and six keep theirs."""
    stored[:4, 40:] = np.concatenate([np.zeros_like(stored[:1]), stored[:3]])[:, 40:]
    kept = kept_numbers(stored, HEIGHTS, rays)
    assert kept[39] == pytest.approx(6 / 9) and torn_apart(kept, HEIGHTS) == []


def test_only_points_that_were_seen_are_followed(rays, stored):
    stored[:, 20] += FILLED
    stored[3:, 30:32] = 0
    stored[:, 50:] = 0
    kept = kept_numbers(stored, HEIGHTS, rays)
    assert np.flatnonzero(np.isnan(kept)).tolist() == [20, *range(49, 63)]
    assert (kept[np.isfinite(kept)] == 1).all() and torn_apart(kept, HEIGHTS) == []


@pytest.mark.parametrize(("low", "places"), [
    ([], []),
    ([0], [[0, 8]]),
    ([3, 4, 5, 62], [[24, 48], [496, 504]]),
    ([10, 10 + APART], [[80, 8 * (11 + APART)]]),
    ([10, 11 + APART], [[80, 88], [8 * (11 + APART), 8 * (12 + APART)]]),
])
def test_torn_places_close_together_are_one(low, places):
    kept = np.full(63, 0.9)
    kept[low] = 0.2
    assert torn_apart(kept, HEIGHTS) == places
    assert [[float(w) for w in said.split() if w.isdigit()] for said in torn_in_words(places)] == places


def test_the_ends_of_a_slab_are_turns_that_meet_many_of_its_rays(stored):
    stored[0, :, RAYS // 4 :] = 0
    stored[9, :, RAYS // 2 :] = 0
    assert end_turns(stored) == (1, 9)
    assert end_turns(np.zeros_like(stored)) == (None, None)


@pytest.mark.parametrize(("first", "off"), [
    ([22, 23, 24, 22, 23, 22, 24, 14], [7]),  # a sealed scroll whose core runs to the side below its last slab
    ([8, 8, 8], []),
    ([9, 7], []),
    ([22, 26, 24, 20], []),
    ([5, 14], [1]),
    ([14, None, 14, 5], [3]),
    ([None, None], []),
    ([9], []),
])
def test_only_a_core_that_begins_elsewhere_is_doubted(first, off):
    report = [{"z": [1000.0 * k, 1000.0 * k + 990], "innermost_turn": t} for k, t in enumerate(first)]
    assert [int(said.split()[2]) // 1000 for said in adrift(report)] == off


def test_areas_at_odds_are_told_with_their_place_and_what_to_add():
    areas = [{"z": [100, 200], "turns": [8, 15], "short": 1, "cells": 9}, {"z": [300, 400], "turns": [40, 43], "short": -2, "cells": 3}]
    assert odds_in_words(areas) == [
        "From z 100 to 200, turns 8 to 15 look like turns 9 to 16 at other heights. So they are probably numbered 1 too low.",
        "From z 300 to 400, turns 40 to 43 look like turns 38 to 41 at other heights. So they are probably numbered 2 too high.",
    ]
    assert odds_in_words([]) == [] and len(odds_in_words(areas[:1] * NAMED)) == NAMED
    many = odds_in_words(areas[:1] * (NAMED + 2))
    assert len(many) == NAMED + 1 and many[-1].startswith("2 smaller areas")
