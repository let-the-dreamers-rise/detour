"""Where columns begin, on strips of papyrus that are written on by a random generator."""

import warnings

import numpy as np
import pytest
from test_known_turns import load

from detour.columns import beginnings, find_columns, rhythm

count = load("columns")
PIXEL = 0.2  # millimetres


def written(begins, wide, long, seed=0, high=250):
    """A strip `long` pixels long on which columns `wide` pixels wide begin at the given pixels: lines of letters whose right ends are ragged."""
    rng = np.random.default_rng(seed)
    ink = rng.normal(0.04, 0.01, (high, long)).clip(0, 1)
    for begin in begins:
        for top in range(5, high - 12, 22):
            end = begin + wide - rng.integers(0, wide // 6)
            for letter in range(begin, end, 14):
                ink[top : top + 12, max(letter, 0) : max(letter + 9, 0)] += rng.uniform(0.2, 0.9) if letter > 0 else 0
    return ink.clip(0, 1)


def uneven(apart, many, seed=0):
    """Places about `apart` pixels from each other, as a scribe set them."""
    return np.cumsum(np.r_[100, np.random.default_rng(seed).normal(apart, 0.02 * apart, many - 1)]).astype(int)


@pytest.mark.parametrize("millimetres", [55, 74, 100])
def test_columns_are_found_where_they_begin(millimetres):
    apart = round(millimetres / PIXEL)
    begins = uneven(apart, 14)
    found = find_columns(written(begins, round(0.75 * apart), begins[-1] + apart), PIXEL)
    assert len(found) == len(begins)
    assert np.abs(found - begins).max() * PIXEL < 2.5


def test_columns_run_on_over_papyrus_that_nobody_has_read():
    begins = uneven(370, 16)
    ink = written(begins, 280, begins[-1] + 370)
    ink[:, begins[6] - 40 : begins[8] + 100] = np.nan
    ink[:120, begins[10] :] = np.nan
    found = find_columns(ink, PIXEL)
    assert len(found) == len(begins)
    known = np.r_[0:6, 9:16]
    assert np.abs(found - begins)[known].max() * PIXEL < 2.5 and np.abs(found - begins).max() * PIXEL < 12


def test_no_columns_where_there_is_no_rhythm():
    rng = np.random.default_rng(3)
    long = np.cumsum(rng.uniform(150, 650, 14)).astype(int)  # margins there are, but at all distances
    worn = rng.uniform(0, 0.4, (250, 5000))
    for ink in (written(long, 120, long[-1] + 300), worn, np.zeros((250, 5000)), np.full((250, 5000), np.nan), written([20], 200, 300)):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert not len(find_columns(ink, PIXEL))


def test_margins_at_random_distances_seldom_pass_for_columns():
    passed = 0
    for seed in range(12):
        begins = np.cumsum(np.random.default_rng(seed).uniform(200, 600, 10)).astype(int)
        passed += len(find_columns(written(begins, 120, begins[-1] + 300, seed), PIXEL)) > 0
    assert passed <= 1


def test_turns_in_the_right_order_fit_best():
    begins, rng = uneven(370, 20), np.random.default_rng(1)
    turns = np.split(written(begins, 280, begins[-1] + 370), np.cumsum(rng.uniform(300, 560, 16)).astype(int), axis=1)  # of different lengths

    def fit(order):
        return rhythm(beginnings(np.concatenate([turns[k] for k in order], 1), PIXEL), PIXEL)

    distance, better = fit(range(len(turns)))
    assert distance == pytest.approx(370, rel=0.04)
    assert better > 1.3 * max(fit(rng.permutation(len(turns)))[1] for _ in range(20))


def test_the_columns_show_a_turn_that_is_lost_or_counted_twice():
    begins = uneven(370, 24)
    ends = np.cumsum(np.linspace(520, 250, 22)).astype(int)  # turns get shorter towards the core. Some are as long as the columns are apart
    turns = np.split(written(begins, 280, begins[-1] + 370), ends[ends < begins[-1]], axis=1)
    found = count.test(turns, PIXEL)
    assert found["columns"] == len(begins) and found["distance_mm"] == pytest.approx(74, rel=0.02)
    assert found["clearly"] > max(found["random"]) and found["as_counted"] < 0.2
    far = [row[2:] for row in found["turns"] if row[1]]
    assert len(far) >= 6 and np.mean(far) > 0.9
    blind = min(found["turns"], key=lambda row: abs(turns[row[0]].shape[1] - 370))  # as long as the columns are apart: nothing gets out of step
    assert not any(blind[1:])
