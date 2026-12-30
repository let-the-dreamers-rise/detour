"""Counts put right by what all heights show, on made-up papyrus that every height shows in its own way."""

from itertools import product

import numpy as np
import pytest

from detour.barcode import HIGH, PLACES
from detour.heights import BANDS, LAGS, Kin
from detour.mend import (
    NEAR,
    OFF,
    Heights,
    best_labels,
    closer,
    hints,
    in_words,
    moved,
    nats,
    slid,
)
from detour.slabs import SPACE

TURNS, MIXTURES, HEIGHTS, PIECES = 20, 8, 8, 4  # pieces of each height
ALIKE = 0.6  # share of the papyrus that is the same at all heights
KIN = Kin(
    np.zeros(MIXTURES),
    np.eye(MIXTURES),
    np.zeros((1, 1, MIXTURES)),
    np.array([1]),
    np.concatenate([np.ones((1, MIXTURES)), np.full((HEIGHTS, MIXTURES), ALIKE / (1 + 1 / PIECES))]),
    np.full(MIXTURES, 0.2),
)
OF, TOUCHING = np.repeat(np.arange(HEIGHTS), PIECES), np.ones(HEIGHTS * PIECES - 1, bool)
ALL_ROUND = range(PLACES)


def wrong_places(first, last, places):
    turn, place = np.divmod(np.arange(TURNS * PLACES), PLACES)
    return (turn >= first) & (turn <= last) & np.isin(place, places)


def shown(seed, wrong=(), strange=TURNS):
    """What every piece shows under the numbers of a count, pieces x places x mixtures.

    wrong: parts (pieces, first turn, last turn, places, turns by which their numbers are too high)
    strange: from this turn on nothing is alike at two heights
    """
    rng, n = np.random.default_rng(seed), TURNS * PLACES
    same, own = rng.normal(size=(n, MIXTURES)), rng.normal(size=(HEIGHTS, n, MIXTURES))
    seen = np.sqrt(ALIKE) * same + np.sqrt(1 - ALIKE) * own
    seen[:, strange * PLACES :] = own[:, strange * PLACES :]
    out = []
    for p, h in enumerate(OF):
        at = np.arange(n)
        for pieces, first, last, places, added in wrong:
            if p in pieces:
                at[wrong_places(first, last, places)] -= added * PLACES
        out.append(seen[h][at] + rng.normal(size=(n, MIXTURES)))
    return np.array(out, np.float32) / np.sqrt(2)


def heights_of(pieces):
    looks = pieces.reshape(HEIGHTS, PIECES, *pieces.shape[1:]).mean(1)
    looks /= np.nanstd(looks, 1, keepdims=True)
    return Heights(looks, np.arange(HEIGHTS) * float(BANDS * HIGH * SPACE), KIN, 2)


def pieces_in(first, last):
    """All pieces of the heights from the first to the last one."""
    return range(first * PIECES, (last + 1) * PIECES)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_a_right_count_stays_as_it_is(seed):
    heights = heights_of(shown(seed))
    assert heights.trusted() == TURNS
    assert heights.improve(TURNS) == [] and not heights.added.any()


@pytest.mark.parametrize("first, last, added, places", [(3, 5, 1, ALL_ROUND), (5, 5, -2, ALL_ROUND), (0, 2, 1, range(20, 50)), (6, 7, -1, range(30))])
def test_neighbouring_heights_with_the_same_mistake_are_put_right(first, last, added, places):
    """Also where it takes up only a part of the circle. The other heights stay as they are."""
    heights = heights_of(shown(4, [(pieces_in(first, last), 7, 14, places, added)]))
    before, wrong = heights.agreement(), wrong_places(7, 14, places)
    moves = heights.improve(TURNS)
    assert sum(gain for gain, *_ in moves) == pytest.approx(heights.agreement() - before) and moves[0][0] > 50
    assert (heights.added[first : last + 1, wrong] == -added).mean() > 0.95
    heights.added[first : last + 1, wrong] = 0
    assert (heights.added != 0).mean() < 0.01


def test_mistakes_in_other_heights_are_put_right_one_by_one():
    heights = heights_of(shown(5, [(pieces_in(1, 2), 3, 8, ALL_ROUND, 1), (pieces_in(6, 6), 10, 17, range(36), -1)]))
    heights.improve(TURNS)
    assert (heights.added[1:3, wrong_places(3, 8, ALL_ROUND)] == -1).mean() > 0.95
    assert (heights.added[6, wrong_places(10, 17, range(36))] == 1).mean() > 0.95
    assert (heights.added[[0, 3, 4, 5, 7]] == 0).all()


def test_only_turns_that_go_together_at_all_heights_are_moved():
    """Where the papyrus is different at every height, a mistake can't be told, so nothing is done there."""
    heights = heights_of(shown(6, [(pieces_in(3, 4), 3, 16, ALL_ROUND, 1)], strange=12))
    trusted = heights.trusted()
    assert 8 <= trusted <= 12
    heights.improve(trusted)
    assert (heights.added[3:5, wrong_places(3, trusted - 1, ALL_ROUND)] == -1).mean() > 0.9
    assert not heights.added[:, trusted * PLACES :].any()


def test_a_closer_look_finds_where_a_mistake_begins_and_ends():
    """It takes the lower half of one height, all of the next one, and three quarters of the one below that."""
    wrong = range(10, 19)
    pieces = shown(7, [(wrong, 6, 13, range(10, 60), 1)])
    heights = heights_of(pieces)
    heights.improve(TURNS)
    label, *evidence = closer(heights, pieces, OF, TOUCHING, TURNS)
    there = wrong_places(6, 13, range(10, 60))
    to_add = NEAR[label]
    share = (to_add[:, there] == -1).mean(1)
    assert (share[wrong] > 0.9).all() and (np.delete(share, wrong) < 0.1).all()
    assert (to_add[:, ~there] != 0).mean() < 0.01

    piece, at, number, weight = hints(label, *evidence, TOUCHING)
    told = np.full(label.shape, -99)
    told[piece, at] = number - at // PLACES
    assert np.isin(piece[there[at] & (number == at // PLACES - 1)], wrong).all()
    assert (told[12:16][:, there] == -1).mean() > 0.8 and (told[:8] == 0).mean() > 0.95
    assert ((weight > 0) & (weight <= 1)).all()


def test_places_beside_a_change_are_only_told_what_is_clear():
    """A patch there may lie on either side, so its sheet decides."""
    label = np.full((3, 5 * PLACES), len(NEAR) // 2)
    label[:, 2 * PLACES : 3 * PLACES] += 1
    known, fit = np.ones(label.shape, bool), np.zeros((*label.shape, len(NEAR)), np.float32)
    piece, at, number, _ = hints(label, fit, known, known, np.ones(2, bool))
    assert len(piece) and (number == at // PLACES).all()  # without any evidence nothing is told to change
    assert not ((at >= 2 * PLACES - 5) & (at < 3 * PLACES + 5)).any()


@pytest.mark.parametrize("choices, turn", [(3, 4), (4, 3)])
def test_labels_are_the_best_ones_of_all(choices, turn):
    rng, n, (along, up, down) = np.random.default_rng(8), 7, (0.5, 0.25, 1.0)
    ways = np.array(list(product(range(choices), repeat=n)))
    for _ in range(20):
        gain, known = rng.normal(0, 1.5, (n, choices)), rng.random(n) < 0.8
        out = ways[:, turn:] - ways[:, :-turn]
        total = np.where(known, gain[np.arange(n), ways], 0).sum(1) - along * np.abs(np.diff(ways)).sum(1)
        total -= up * np.maximum(out, 0).sum(1) + down * np.maximum(-out, 0).sum(1)
        found = best_labels(gain, known, along, up, down, turn)
        assert total[(ways == found).all(1)][0] >= total.max() - n / 60  # it counts in steps of 1 / 60


def test_papyrus_that_lies_further_on_is_followed():
    """From the middle of the strip on it lies three places further on than at the other height."""
    rng, n = np.random.default_rng(9), 16 * PLACES
    a, further = rng.normal(size=(n, MIXTURES)), np.repeat([0, 3], n // 2)
    b = a[np.maximum(np.arange(n) - further, 0)] + rng.normal(0, 0.5, (n, MIXTURES))
    lag = slid(a.astype(np.float32), b.astype(np.float32))
    assert (lag[: n // 2 - 4 * PLACES] == 0).all() and (lag[n // 2 + 4 * PLACES : -3] == 3).all()


@pytest.mark.parametrize("added", [-2, 0, 3])
def test_the_evidence_is_strongest_for_the_right_turn(added):
    rng, n, close = np.random.default_rng(10), 16 * PLACES, 0.7
    guess = rng.normal(size=(n, MIXTURES))
    look = close * np.roll(guess, -added * PLACES, 0) + np.sqrt(1 - close**2) * rng.normal(size=(n, MIXTURES))
    fit, known, lag = nats(look.astype(np.float32), guess.astype(np.float32), np.full((n, MIXTURES), close), KIN.worth, OFF)
    inner = slice(5 * PLACES, 11 * PLACES)
    total, best = fit[inner].sum(0), int(np.flatnonzero(OFF == added)[0])
    assert known.all() and total[best] > 0 > np.delete(total, best).max()
    assert (LAGS[lag[inner, best]] == 0).all()


def test_moved_places_meet_and_leave_a_gap():
    look = np.arange(3 * PLACES, dtype=np.float32)[:, None].repeat(2, 1)
    added = np.zeros(len(look), int)
    added[PLACES : 2 * PLACES] = 1
    new = moved(look, added)
    assert np.array_equal(new[:PLACES], look[:PLACES]) and np.isnan(new[PLACES : 2 * PLACES]).all()
    assert np.array_equal(new[2 * PLACES :], (look[PLACES : 2 * PLACES] + look[2 * PLACES :]) / 2)


def test_what_changed_is_said_in_words():
    area = {"z": [1000.4, 2000], "turns": [8, 15], "added": -1, "places": 700, "share": 0.5}
    about = {"renumbered": 0.043, "raised": 0, "patches": [area, *[area | {"added": 2, "places": 50}] * 5]}
    said = in_words(about)
    assert said[0] == "All heights were compared, and 4.3% of the papyrus got another number (--no-mend leaves this out)."
    assert said[1] == "From z 1000 to 2000, turns 8 to 15 are numbered 1 lower than before on 50% of their papyrus."
    assert "2 higher" in said[2] and len(said) == 7 and said[-1].startswith("1 smaller areas")
    assert "went up by 1" in in_words(about | {"raised": 1})[1]
    assert in_words(None) == in_words(about | {"renumbered": 0.0}) == []
