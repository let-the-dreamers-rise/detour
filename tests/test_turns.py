import itertools

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.optimize import linprog

from detour import turns
from detour.turns import HEAVY, Wishes, cost, number_in_parts


def number(n, *wishes, **how):
    all_at_once = Wishes()
    all_at_once.add(*wishes)
    return all_at_once.number(n, **how)


def wishes(rng, n, m, top):
    a, b = rng.integers(0, n, m), rng.integers(0, n, m)
    return a, b, rng.integers(-1, 3, m), rng.integers(0, top, m) / 20, rng.integers(0, top, m) / 20


def test_numbers_are_the_cheapest_of_all():
    rng = np.random.default_rng(0)
    for _ in range(25):
        w = wishes(rng, 4, int(rng.integers(3, 9)), 60)
        best = min(cost(np.r_[0, y], *w) for y in itertools.product(range(-4, 5), repeat=3))
        assert cost(number(4, *w), *w) == pytest.approx(best)


def test_numbers_match_a_general_solver():
    rng = np.random.default_rng(1)
    for _ in range(10):
        n, m = 60, 240
        a, b, d, up, down = w = wishes(rng, n, m, 40)
        k = np.arange(m)
        apart = sp.coo_matrix((np.r_[np.ones(m), -np.ones(m)], (np.r_[k, k], np.r_[b, a])), (m, n))
        r = linprog(
            np.r_[np.zeros(n), up, down],
            A_eq=sp.hstack([apart, -sp.eye(m), sp.eye(m)]).tocsr(),
            b_eq=d,
            bounds=[(None, None)] * n + [(0, None)] * (2 * m),
        )
        assert cost(number(n, *w), *w) == pytest.approx(r.fun, abs=1e-6)


def roll(turns=9, cols=24, wrong=0.12, seed=0):
    """A roll of `turns` turns and `cols` rays: each piece is one turn on one ray, and some of the evidence is false."""
    rng = np.random.default_rng(seed)
    piece = lambda t, j: t * cols + j
    t, j = np.divmod(np.arange(turns * cols), cols)
    beside = j < cols - 1
    seam = (j == cols - 1) & (t > 0)
    out = t < turns - 1
    a = np.r_[piece(t, j)[beside], piece(t, j)[seam], piece(t, j)[out]]
    b = np.r_[piece(t, j + 1)[beside], piece(t - 1, 0)[seam], piece(t + 1, j)[out]]
    d = np.r_[np.zeros(beside.sum()), np.full(seam.sum(), -1), np.ones(out.sum())].astype(int)
    link = np.arange(len(a)) < beside.sum() + seam.sum()
    false = rng.random(len(a)) < wrong
    d = np.where(false, d + rng.choice([-1, 1], len(a)), d)
    return t, j, a, b, d, link


def test_a_roll_is_numbered_from_partly_false_evidence():
    for seed in range(5):
        t, _, a, b, d, _ = roll(wrong=0.05, seed=seed)
        assert np.sum(t[b] - t[a] != d) > 10
        off = number(len(t), a, b, d, np.ones(len(a)), np.ones(len(a))) - t
        assert np.mean(off == np.median(off)) > 0.98  # a piece has only four neighbours here, so two false ones can win


def test_parts_give_the_same_cost_as_all_at_once():
    for seed in range(5):
        t, j, a, b, d, link = roll(turns=12, cols=32, wrong=0.3, seed=seed)
        rng = np.random.default_rng(seed)
        up, down = rng.integers(1, 40, len(a)) / 20, rng.integers(1, 40, len(a)) / 20
        parts = [j // 4 * 3 + t // 4, j // 16]
        x, _ = number_in_parts(len(t), a, b, d, up, down, parts, link, threads=2)
        assert cost(x, a, b, d, up, down) == pytest.approx(cost(number(len(t), a, b, d, up, down), a, b, d, up, down))


def test_a_good_start_changes_nothing_but_the_time():
    t, _, a, b, d, _ = roll(wrong=0.3, seed=3)
    w = a, b, d, np.ones(len(a)), np.full(len(a), 0.5)
    assert cost(number(len(t), *w, start=t * 2), *w) == cost(number(len(t), *w), *w)


def test_a_stopped_count_goes_on_where_it_was(monkeypatch):
    monkeypatch.setattr(turns, "PAUSE", 1)
    t, _, a, b, d, link = roll(turns=40, cols=60, wrong=0.4, seed=5)
    w = a, b, d, *np.random.default_rng(5).integers(1, 40, (2, len(a))) / 20
    seen = []

    def watch(x, flow, left):
        seen.append((x.copy(), flow.copy(), left))

    best = cost(number(len(t), *w, watch=watch), *w)
    left = [share for *_, share in seen]
    assert len(left) > 20 and 1 >= left[0] and left[-1] > 0 and np.all(np.diff(left) <= 0)
    x, flow, _ = seen[len(seen) * 2 // 3]
    assert cost(x, *w) > best + 1
    seen.clear()
    assert cost(number(len(t), *w, start=x, flow=flow, watch=watch), *w) == pytest.approx(best)
    assert len(seen) < len(left) / 2
    seen.clear()
    assert cost(number_in_parts(len(t), *w, [t // 20], link, watch=watch)[0], *w) == pytest.approx(best)
    assert all(len(x) == len(t) for x, *_ in seen) and seen  # only the count of all pieces together is told of
    (x, flow, _), told = seen[len(seen) * 2 // 3], len(seen)
    seen.clear()
    assert cost(number_in_parts(len(t), *w, [t // 20], link, watch=watch, begun=(x, flow))[0], *w) == pytest.approx(best)
    assert len(seen) < told / 2


def test_evidence_gathered_in_parts_gives_the_same_numbers():
    rng = np.random.default_rng(4)
    for _ in range(10):
        w = wishes(rng, 40, 160, 40)
        gathered = Wishes()
        for part in np.array_split(np.arange(160), 3):
            gathered.add(*(v[part] for v in w))
        assert np.array_equal(gathered.number(40), number(40, *w))


def test_the_heaviest_costs_are_counted_right():
    most = HEAVY / 20
    w = np.array([0, 0, 1]), np.array([1, 2, 2]), np.array([1, 0, 1]), np.array([most, 1.0, most]), np.array([most, 1.0, most])
    x = number(3, *w)
    assert (x - x[0]).tolist() == [0, 1, 2]


@pytest.mark.parametrize(
    "up, ends, message",
    [(-1.0, (0, 1), "below 0"), (np.nan, (0, 1), "finite"), (1.0, (0, 5), "outside"), (1e9, (0, 1), "above")],
)
def test_impossible_wishes_are_refused(up, ends, message):
    with pytest.raises(ValueError, match=message):
        number(3, [ends[0]], [ends[1]], [1], [up], [1.0])
