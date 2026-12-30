"""Barcode: the papyrus strip looks the same over the whole height of a roll, so turns counted far apart can be compared.

How much papyrus lies at a place along the strip, how dense it is and which way its fibres run change little from the bottom
of a scroll to its top. A stretch of the strip can therefore be recognised at another height without following any sheet to
it. Where sheets that touch hid a turn at one height, the two counts part there by one turn, and that tells where to look.
"""

from dataclasses import dataclass
from importlib import resources

import numba
import numpy as np

from .rays import RAYS

PLACES = 72  # places per turn of the strip
HIGH = 64  # rows of the grid in one code
SEEN = 0.12  # least share of its rays that a place must be seen on
AROUND = 144  # places on each side that a reading is compared with
SHIFTS = np.arange(-4, 5)  # turns by which two counts may differ
CHANGE = 25.0  # how much more likely two counts must be to part by a turn before that is believed, as a logarithm
SURE = 8.0  # the same for a single place to count as certain
KNOWN = 0.5  # share of the places around it that must point to the same shift before a place can be certain
BETWEEN = 4 * PLACES  # places between two certain ones over which the turns of two counts are still compared


@dataclass
class Likeness:
    """What the readings of the same place at two heights have in common, learned from PHerc. 0139."""

    names: list[str]
    reach: int  # places on each side that are compared at once
    weight: np.ndarray  # of the product of two readings, then of their squared difference
    base: float

    @classmethod
    def load(cls, path=None) -> "Likeness":
        """The weights that come with the package."""
        with resources.files("detour").joinpath("data/strip_likeness.npz").open("rb") if path is None else open(path, "rb") as f:
            stored = dict(np.load(f))
        return cls([str(v) for v in stored["names"]], int(stored["reach"]), stored["weight"], float(stored["base"]))


def place(turn, ray, seam: int = -1):
    """Number of the place along the strip, counted outwards from turn 0."""
    along = np.asarray(ray, int) * PLACES // RAYS
    return np.asarray(turn) * PLACES + (PLACES - 1 - along if seam < 0 else along)


def strip_codes(readings, rays, turn, step, row, ray, wide, rows: int, seam: int = -1, high: int = HIGH) -> np.ndarray:
    """Mean readings at every place of the strip: codes x places x readings, one code for every `high` rows, NaN where little is seen.

    A pair is two patches that follow each other. It lies in `row` and on `wide` rays from `ray` on, its inner patch on `turn`
    and its outer one `step` turns further out, and its `readings` were taken on so many `rays`. Only single turns are used.
    """
    blocks, turns, each = max(rows // high, 1), int(turn.max()) + 1, RAYS // PLACES
    use = (step == 1) & (turn >= 0) & (row < blocks * high)
    readings, turn, block = readings[use], turn[use], row[use] // high
    ray, wide, rays = ray[use], wide[use], rays[use].astype(float)
    size = blocks * turns * PLACES
    total, mean = np.zeros(size), np.zeros((size, readings.shape[1]))
    for k in range(int(wide.max(initial=1)) // each + 2):  # the places that a pair reaches into
        first = (ray // each + k) * each
        share = np.minimum(ray + wide, first + each) - np.maximum(ray, first)
        q = np.flatnonzero(share > 0)
        at, weight = block[q] * turns * PLACES + place(turn[q], first[q], seam), rays[q] * share[q] / wide[q]
        total += np.bincount(at, weight, size)
        for m, v in enumerate(readings[q].T):
            mean[:, m] += np.bincount(at, weight * v, size)
    mean /= np.maximum(total, 1e-9)[:, None]
    mean[total < SEEN * high * each] = np.nan
    return mean.reshape(blocks, turns * PLACES, -1)


def _running(values, reach):
    """Sums over `reach` places on each side."""
    c = np.concatenate([np.zeros((1, *values.shape[1:])), np.cumsum(values, 0, dtype=float)])
    i = np.arange(len(values))
    return c[np.minimum(i + reach + 1, len(values))] - c[np.maximum(i - reach, 0)]


def evened(code: np.ndarray) -> np.ndarray:
    """Every reading against its mean and spread along the strip around it."""
    known = np.isfinite(code)
    v = np.where(known, code, 0.0)
    n = np.maximum(_running(known.astype(float), AROUND), 1)
    mean = _running(v, AROUND) / n
    spread = np.sqrt(np.maximum(_running(v * v, AROUND) / n - mean**2, 1e-9))
    return np.where(known, np.clip((code - mean) / spread, -3, 3), np.nan)


@numba.njit(cache=True, nogil=True, parallel=True)
def _alike(a, b, moves, reach, weight, base):
    """Weighted products and squared differences of a and b, meaned over `reach` places on each side; NaN where fewer than half are known."""
    n, m = a.shape
    out = np.full((n, len(moves)), np.nan)
    for q in numba.prange(len(moves)):
        product, apart, known = np.zeros(m), np.zeros(m), np.zeros(m, np.int64)
        for x in range(-reach, n):
            for y, sign in ((x + reach, 1), (x - reach - 1, -1)):
                z = y + moves[q]
                if 0 <= y < n and 0 <= z < len(b):
                    for k in range(m):
                        u, v = a[y, k], b[z, k]
                        if not np.isnan(u + v):
                            product[k] += sign * u * v
                            apart[k] += sign * (u - v) ** 2
                            known[k] += sign
            if x >= 0 and known.min() > reach:
                total = base
                for k in range(m):
                    total += (weight[k] * product[k] + weight[m + k] * apart[k]) / known[k]
                out[x, q] = total
    return out


def alike(a: np.ndarray, b: np.ndarray, judge: Likeness) -> np.ndarray:
    """Log odds that place x of evened code a is place x + shift turns of code b: places of a x `SHIFTS`, NaN where unseen."""
    return _alike(a.astype(float), b.astype(float), SHIFTS * PLACES, judge.reach, judge.weight, judge.base)


def _filled(odds: np.ndarray) -> np.ndarray:
    """Near the ends of the strip some shifts lead past the other's end. They get the middle of the others' odds, those of a wrong place."""
    known = np.isfinite(odds)
    enough = known.sum(1) >= 3
    out = np.full(odds.shape, np.nan)
    middle = np.nanmedian(odds[enough], 1)[:, None]
    out[enough] = np.where(known[enough], odds[enough], middle)
    return out


def best_shifts(odds: np.ndarray, reach: int, change: float = CHANGE) -> tuple[np.ndarray, np.ndarray]:
    """The likeliest shift of every place when each change of shift along the strip has its price, and how sure it is."""
    n, m = odds.shape
    known = np.isfinite(odds).all(1)
    own = np.zeros((n, m))
    e = odds[known]
    top = e.max(1, keepdims=True)
    own[known] = (e - top - np.log(np.exp(e - top).sum(1, keepdims=True))) / (2 * reach + 1)  # neighbours tell the same story
    price = change * np.abs(np.arange(m)[:, None] - np.arange(m))
    ahead, back, came = np.zeros((n, m)), np.zeros((n, m)), np.zeros((n, m), int)
    ahead[0] = own[0]
    for x in range(1, n):
        v = ahead[x - 1] - price
        came[x] = v.argmax(1)
        ahead[x] = own[x] + v.max(1)
    for x in range(n - 2, -1, -1):
        back[x] = (back[x + 1] + own[x + 1] - price).max(1)
    best = np.empty(n, int)
    best[-1] = ahead[-1].argmax()
    for x in range(n - 1, 0, -1):
        best[x - 1] = came[x, best[x]]
    total = ahead + back
    chosen = total[np.arange(n), best]
    total[np.arange(n), best] = -np.inf
    return SHIFTS[best], chosen - total.max(1)


def recognised(odds: np.ndarray, shift: np.ndarray) -> np.ndarray:
    """Of the places within five turns of each place, the share whose own likeliest shift is the one that was chosen for them."""
    known = np.isfinite(odds).all(1)
    same = known & (SHIFTS[np.where(known[:, None], odds, 0.0).argmax(1)] == shift)
    return _running(same.astype(float), 5 * PLACES) / np.maximum(_running(known.astype(float), 5 * PLACES), 1)


def compare(codes, others, judge: Likeness) -> tuple[np.ndarray, np.ndarray]:
    """Shift from the count of `codes` to that of `others` at every place of the first, and how sure it is; both are lists of evened codes.

    Where most places alone do not point to the shift that the strip as a whole asks for, as in torn outer turns, nothing is sure.
    """
    odds, seen = 0.0, 0
    for a in codes:
        for b in others:
            v = alike(a, b, judge)
            known = np.isfinite(v)
            odds, seen = odds + np.where(known, v, 0.0), seen + known
    odds = _filled(np.where(seen > 0, odds / np.maximum(seen, 1), np.nan))
    shift, sure = best_shifts(odds, judge.reach)
    return shift, np.where(recognised(odds, shift) >= KNOWN, sure, 0.0)


def renumbered(codes: np.ndarray, by: int) -> np.ndarray:
    """Codes of a strip whose turns all get numbers higher by `by`. What falls below turn 0 is left out."""
    if by < 0:
        return codes[:, -by * PLACES :]
    return np.concatenate([np.full((len(codes), by * PLACES, codes.shape[2]), np.nan), codes], 1)


def _around(shift: np.ndarray, sure: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The shifts of the nearest certain places half a turn or more before and after every place; NaN where these lie too far apart."""
    at = np.flatnonzero(sure >= SURE)
    before, after = np.full((2, len(shift)), np.nan)
    if len(at):
        x = np.arange(len(shift))
        a = at[np.maximum(np.searchsorted(at, x - PLACES // 2, "right") - 1, 0)]
        b = at[np.minimum(np.searchsorted(at, x + PLACES // 2), len(at) - 1)]
        known = (a <= x) & (x <= b) & (b - a <= BETWEEN)
        before[known], after[known] = shift[a[known]], shift[b[known]]
    return before, after


def confirmed(codes: list, alone: list, judge: Likeness) -> list[np.ndarray]:
    """For every height, the places that the other heights confirm, by the evened `codes` of its count and those of each height counted `alone`.

    Two things must hold. The number of the turn means the same papyrus at no fewer of the other heights than any other number does, and at
    one at least. And from half a turn before the place to half a turn after it, more of the others show as many turns as this
    count than show more. Heights counted together share their mistakes, so for this each of them is asked by its count alone. If
    that shows fewer turns it tells nothing: sheets that touch hide a turn, and hardly anything adds one.
    """
    known = []
    for k, code in enumerate(codes):
        same, steps = np.zeros((len(SHIFTS), len(code[0])), int), np.zeros(len(code[0]), int)
        for j in range(len(codes)):
            if j != k:
                before, after = _around(*compare(code, codes[j], judge))
                same += (before == SHIFTS[:, None]) & (after == SHIFTS[:, None])
                before, after = _around(*compare(code, alone[j], judge))
                steps += (after == before) - 1 * (after > before)
        here = same[SHIFTS == 0][0]
        known.append((here > 0) & (here == same.max(0)) & (steps > 0))
    return known


def _laid(codes: np.ndarray, short: np.ndarray) -> np.ndarray:
    """Codes moved outwards by the turns that their count is short of, NaN where the lost turns belong."""
    to = np.arange(codes.shape[1]) + short * PLACES
    out = np.full((len(codes), int(to[-1]) + 1, codes.shape[2]), np.nan)
    out[:, to] = codes
    return out


def _without_falls(shift: np.ndarray, short: list[np.ndarray]) -> np.ndarray:
    """Where the shift falls, the others are short of a turn: gives it to them, and returns the shift that never falls then."""
    shift = shift.copy()
    before = 0
    for x in range(len(shift)):
        lost = before - shift[x]
        if lost > 0:
            at = x + shift[x] * PLACES + lost * PLACES // 2 if x else -1
            for own in short:
                own[np.arange(len(own)) + own * PLACES >= at] += lost
            shift[x:] += lost
        before = shift[x]
    return shift


def common_strip(codes: list[np.ndarray], judge: Likeness, rounds: int = 4) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """How many turns the count of every height is short of at each of its places, and how sure that is.

    `codes` holds the codes of each height, neighbours next to each other. Where sheets touch, a map shows one line for two, so
    a count can lose a turn there and hardly ever wins one. Where two counts part, the larger one is therefore believed.
    """
    short = [np.zeros(c.shape[1], int) for c in codes]
    sure = [np.zeros(c.shape[1]) for c in codes]
    own = [[evened(v) for v in c] for c in codes]
    order = sorted(range(len(codes)), key=lambda k: abs(k - len(codes) // 2))
    for turn in range(rounds):
        before = [s.copy() for s in short]
        for q, k in enumerate(order):
            rest = [i for i in (order if turn else order[:q]) if i != k]
            if rest:
                laid = [evened(v) for i in rest for v in _laid(codes[i], short[i])]
                shift, sure[k] = compare(own[k], laid, judge)
                short[k] = _without_falls(shift, [short[i] for i in rest])
        if turn and all((a == b).all() for a, b in zip(before, short)):
            break
    return short, sure


def changes(shift: np.ndarray) -> list[tuple[float, int]]:
    """Where the shift changes along the strip, in turns, and to what; the first entry is the shift at the beginning."""
    k = np.flatnonzero(np.diff(shift))
    return [(0.0, int(shift[0]))] + [((int(x) + 1) / PLACES, int(shift[x + 1])) for x in k]
