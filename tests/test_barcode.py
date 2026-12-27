"""The strip's barcode, on made-up readings that are the same at every height up to noise."""

import numpy as np
import pytest

from detour.barcode import (
    HIGH,
    PLACES,
    SURE,
    Likeness,
    changes,
    common_strip,
    compare,
    confirmed,
    evened,
    place,
    renumbered,
    strip_codes,
)
from detour.lines import RAYS

TURNS, READINGS, REACH = 16, 3, 12
JUDGE = Likeness(["a", "b", "c"], REACH, np.repeat([4 / READINGS, -1 / READINGS], READINGS), -1.0)


def strip(seed, turns=TURNS):
    """Readings at every place of a strip; neighbouring places are alike."""
    v = np.random.default_rng(seed).normal(size=(turns * PLACES + 4, READINGS))
    return sum(v[k : len(v) - 4 + k] for k in range(5)) / np.sqrt(5)


def seen(truth, seed, lost=()):
    """What a height shows of the strip, in two codes: with noise, and without the turns from the places `lost` on."""
    noise = np.random.default_rng(seed).normal(0, 0.6, (2, *truth.shape))
    gone = np.zeros(len(truth), bool)
    for at in lost:
        gone[at : at + PLACES] = True
    return (truth + noise)[:, ~gone]


def test_a_lost_turn_is_found_at_its_place():
    truth = strip(1)
    codes = [seen(truth, 10), seen(truth, 11, [6 * PLACES + 20]), seen(truth, 12, [4 * PLACES, 11 * PLACES]), seen(truth, 13)]
    short, sure = common_strip(codes, JUDGE)
    assert changes(short[0]) == changes(short[3]) == [(0.0, 0)]
    (_, first), (at, then) = changes(short[1])
    assert (first, then) == (0, 1) and at == pytest.approx(6 + 20 / PLACES, abs=0.5)
    (_, first), (at, then), (at2, last) = changes(short[2])
    assert (first, then, last) == (0, 1, 2)
    assert at == pytest.approx(4, abs=0.5) and at2 == pytest.approx(10, abs=0.5)  # by its own count, which has lost a turn before
    for own, how_sure in zip(short, sure):
        x = np.arange(len(own))
        away = np.all([np.abs(x - at * PLACES) > 1.5 * PLACES for at, _ in changes(own)[1:]] or [x >= 0], 0)
        assert (how_sure[away] >= SURE).mean() > 0.97


def test_the_larger_count_is_believed_whichever_height_comes_first():
    truth = strip(2)
    whole, less = seen(truth, 20), seen(truth, 21, [7 * PLACES])
    for codes, k in (([whole, less], 1), ([less, whole], 0)):
        short, _ = common_strip(codes, JUDGE)
        assert changes(short[1 - k]) == [(0.0, 0)]
        assert [v for _, v in changes(short[k])] == [0, 1]


def test_nothing_is_sure_between_strips_that_have_nothing_in_common():
    a, b = ([evened(v) for v in seen(strip(seed), seed + 1)] for seed in (3, 5))
    _, sure = compare(a, b, JUDGE)
    assert (sure >= SURE).mean() < 0.02


def test_a_height_that_counts_wrong_is_not_confirmed_and_takes_nothing_from_the_others():
    truth = strip(9)
    heights = [[evened(v) for v in seen(truth, 40 + k, [7 * PLACES] if k == 3 else [])] for k in range(4)]
    known = confirmed(heights, heights, JUDGE)
    for v in known[:3]:
        assert v[REACH:-REACH].mean() > 0.97
    assert known[3][REACH : 6 * PLACES].mean() > 0.97
    assert not known[3][8 * PLACES :].any()


@pytest.mark.parametrize("lost, found", [([5 * PLACES], []), ([], [5 * PLACES])])
def test_a_step_that_all_heights_have_wrong_together_is_not_confirmed(lost, found):
    """Counted together, all heights have lost a turn that each finds alone, or the other way round. What lies away from it is confirmed."""
    truth = strip(9)
    own = [[evened(v) for v in renumbered(seen(truth, 50 + k, found), by)] for k, by in enumerate((0, 2, -1))]
    together = [[evened(v) for v in seen(truth, 50 + k, lost)] for k in range(3)]
    for v in confirmed(together, own, JUDGE):
        x = np.arange(len(v))
        mistake = np.abs(x - 5 * PLACES) < PLACES // 2 if lost else (x > 4.5 * PLACES) & (x < 6.5 * PLACES)
        assert not v[mistake].any()
        assert v[(x > PLACES + REACH) & (x < 3.5 * PLACES)].mean() > 0.97
        assert v[(x > 7 * PLACES) & (x < len(v) - REACH)].mean() > 0.97


def test_a_height_that_has_lost_a_turn_does_not_speak_against_those_that_show_it():
    truth = strip(9)
    right = [[evened(v) for v in seen(truth, 60 + k)] for k in range(4)]
    own = [[evened(v) for v in seen(truth, 60 + k, [6 * PLACES] if k else [])] for k in range(4)]  # only the first shows it alone
    known = confirmed(right, own, JUDGE)
    for v in known[1:]:
        assert v[REACH:-REACH].mean() > 0.97
    assert not known[0][int(5.6 * PLACES) : int(6.4 * PLACES)].any()  # nobody else has seen it


def test_two_heights_that_differ_confirm_nothing():
    truth = strip(9)
    a, b = ([evened(v) for v in renumbered(seen(truth, 70 + k), k)] for k in range(2))
    assert not any(v.any() for v in confirmed([a, b], [a, b], JUDGE))


def test_the_first_and_last_turns_of_the_strip_are_recognised_too():
    truth = strip(7)
    a, b = ([evened(v) for v in seen(truth, seed)] for seed in (30, 31))
    shift, sure = compare(a, b, JUDGE)
    assert (shift == 0).all()
    assert (sure[REACH : 4 * PLACES] >= SURE).all() and (sure[-4 * PLACES : -REACH] >= SURE).all()


@pytest.mark.parametrize("seam", [-1, 1])
def test_every_place_takes_the_readings_of_the_pairs_over_it(seam):
    """Pairs as wide as eight and as 32 rays; what each reads is the number of the turn that it lies on, and the angle."""
    each = RAYS // PLACES
    parts = [(t, row, ray, wide) for wide, row in ((8, 0), (32, 32)) for t in range(3) for ray in range(0, RAYS, wide)]
    turn, row, ray, wide = np.array(parts).T
    readings = np.c_[turn, ray + wide / 2].astype(float)
    rays = np.full(len(turn), HIGH // 2 * 8)
    step = np.ones(len(turn), int)
    code = strip_codes(readings, rays, turn, step, row, ray, wide, 2 * HIGH, seam)
    assert code.shape == (2, 3 * PLACES, 2)
    assert np.isnan(code[1]).all()  # no pair lies in the upper rows
    assert np.isfinite(code[0]).all()
    middle = np.arange(PLACES) * each + each / 2
    for t in range(3):
        at = place(t, middle, seam)
        assert code[0, at, 0] == pytest.approx(np.full(PLACES, t))
        assert np.abs(code[0, at, 1] - middle).max() < 12
    along = code[0, :, 1]
    assert (np.sign(np.diff(along)) == seam).mean() > 0.9  # the strip is counted outwards
    assert np.isnan(strip_codes(readings, rays, turn, 2 * step, row, ray, wide, 2 * HIGH, seam)).all()  # two turns at once tell nothing
