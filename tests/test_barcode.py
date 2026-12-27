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
    evened,
    place,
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
