"""Mend: a finished count put right where all other heights show another turn and the sheets agree.

A place of the papyrus looks alike at all heights, so together the others tell which turn every place of one lies on (`heights.py`).
Heights next to each other often share a mistake, and then they hide it from each other. So every run of heights is judged only by
those outside of it, and it moves only if all heights together then agree better. A closer look finds where each mistake begins and
ends, to 1.2 mm of height. With that as hints every slab is counted once more from its sheets. These have the last word: an area
gets its new numbers only if its sheets are clearly torn less by them.
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import chain, combinations, repeat

import numba
import numpy as np
from scipy.ndimage import maximum_filter, minimum_filter
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import breadth_first_order, connected_components, maximum_flow

from .barcode import HIGH, PLACES, evened, place
from .heights import BANDS, BLOCK, DEEP, LAGS, WIDE, Kin, in_heights, mixtures
from .slabs import LINK, SCALE, SPACE, Slab
from .turns import Wishes

PIECE = 16  # rows of a piece for the closer look, 1.2 mm of a scroll
OFF, NEAR = np.arange(-4, 5), np.arange(-3, 4)  # turns by which a run of heights may be off, and a piece
CHANGE = (0.5, 0.5, 1.0)  # nats for every turn of change to the next place, for one more on the next turn out, and for one less there
CLOSER, BETWEEN = (0.17, 0.17, 0.33), 0.25  # the same for a piece, and from a piece to the one below it
EASE = (1.0, 0.5)  # shares of CHANGE at which moves are asked for, one after the other: all heights together decide anyway
STAY = 0.02  # nats by which a place in each height would rather stay
LEAST, GAIN = 12, 8.0  # places that a move takes at least, and nats that it must promise
KEEP = 6.0  # nats by which all heights together must agree better after a move
TRIES, PASSES, SWEEPS, ROUNDS = 30, 4, 4, 2
SLIDE, SLIDE_PAIR = 0.5, 0.35  # prices for a change of lag from place to place: of a height against the others together, and of two heights
CLOSEST = 0.98  # share of a place's spread that the others can foretell at most
SHARE = 0.5  # worth of what a piece shows against what a height does
LEAD = 2.0  # nats by which a told number must lead over the next best
HOLD, PULL = 5.0, 6.0  # price for each line of a patch that leaves the others of its place, and of a place with another number than told
FINENESS = 60  # steps of a nat in the graph of `best_labels`
PAID = 0.9  # an area of new numbers may tear sheets by at most this share of what it mends elsewhere
TRUST = 0.7, 0.5  # closeness of a turn that is mended: share of what the best quarter of the turns has, and at least this
NOTED = 40  # places of all pieces that a change must take to be reported
NAMED = 5  # changes that are described, the largest ones
AT_ONCE = 4  # slabs in memory at the same time


@numba.njit(cache=True, nogil=True)
def _path(v, price):
    """The best choice at every place, if a step to the choice next to it costs `price` on the way to the next place."""
    n, m = v.shape
    total, new, back = v[0].copy(), np.empty(m), np.zeros((n, m), np.int8)
    for x in range(1, n):
        for j in range(m):
            best, came = -np.inf, 0
            for i in range(max(j - 1, 0), min(j + 2, m)):
                t = total[i] - price * abs(i - j)
                if t > best:
                    best, came = t, i
            new[j], back[x, j] = best + v[x, j], came
        total[:] = new
    out = np.empty(n, np.int64)
    out[-1] = total.argmax()
    for x in range(n - 1, 0, -1):
        out[x - 1] = back[x, out[x]]
    return out


@numba.njit(cache=True, nogil=True)
def _sums(v, wide, deep):
    """Sums over `wide` places and `deep` turns on each side of every place, column by column."""
    n, m = v.shape
    so_far = np.zeros((n + 1, m))
    for x in range(n):
        for j in range(m):
            so_far[x + 1, j] = so_far[x, j] + v[x, j]
    out = np.zeros((n, m))
    for t in range(-deep, deep + 1):
        for x in range(max(-t * PLACES, 0), min(n - t * PLACES, n)):
            y = x + t * PLACES
            high, low = min(y + wide + 1, n), max(y - wide, 0)
            for j in range(m):
                out[x, j] += so_far[high, j] - so_far[low, j]
    return out


@numba.njit(cache=True, nogil=True, fastmath=True)
def _fits(look, known, both, square, plus, seen, move):
    """How well every place goes with the place `move` and each lag further on, and where both are known. For the terms see `nats`."""
    n, m = look.shape
    out, met = np.zeros((n, len(LAGS))), np.zeros((n, len(LAGS)), np.bool_)
    for x in range(n):
        if known[x]:
            for q in range(len(LAGS)):
                z = x + move + LAGS[q]
                if 0 <= z < n and seen[z]:
                    total = plus[z]
                    for k in range(m):
                        total += look[x, k] * (both[z, k] - square[z, k] * look[x, k])
                    out[x, q], met[x, q] = total, True
    return out, met


@numba.njit(cache=True, nogil=True)
def _told(look, known, both, square, plus, seen, offs):
    """For every number of turns by itself: the fit at the lag that is best around each place, where there is one, and that lag."""
    n = len(look)
    out, met = np.zeros((n, len(offs)), np.float32), np.zeros((n, len(offs)), np.bool_)
    way = np.zeros((n, len(offs)), np.int64)
    for s in range(len(offs)):
        fit, ok = _fits(look, known, both, square, plus, seen, offs[s] * PLACES)
        way[:, s] = _path(_sums(fit, WIDE, DEEP) / 25, SLIDE)
        for x in range(n):
            if ok[x, way[x, s]]:
                out[x, s] = fit[x, way[x, s]]
            met[x, s] = ok[x].any()
    return out, met, way


@numba.njit(cache=True, nogil=True)
def _known_by(now, judges, lags):
    """Which of the heights `judges` know what lies at every place, a bit for each. `lags` holds how far each has slid there."""
    out = np.zeros(now.shape[1], np.int64)
    for q in range(len(judges)):
        for x in range(len(out)):
            z = x + lags[q, x]
            if 0 <= z < len(out) and not np.isnan(now[judges[q], z, 0]):
                out[x] |= 1 << q
    return out


@numba.njit(cache=True, nogil=True)
def _shares(sets, to_h, among):
    """How much what each judge shows counts for the height in question, and the share of its spread that they foretell, for sets of judges.

    sets: a bit for each judge; to_h: judges x mixtures, how closely each goes with that height; among: the same for every two judges
    """
    count, m = to_h.shape
    weight, square = np.zeros((len(sets), count, m)), np.zeros((len(sets), m))
    low, y = np.zeros((count, count)), np.zeros(count)
    for s in range(len(sets)):
        on = np.array([q for q in range(count) if sets[s] >> q & 1], np.int64)
        for k in range(m):
            for i in range(len(on)):  # Cholesky's way: low @ low.T = among, low @ y = to_h, low.T @ weight = y
                for j in range(i + 1):
                    left = among[on[i], on[j], k]
                    for p in range(j):
                        left -= low[i, p] * low[j, p]
                    low[i, j] = np.sqrt(max(left, 1e-6)) if i == j else left / low[j, j]
                left = to_h[on[i], k]
                for p in range(i):
                    left -= low[i, p] * y[p]
                y[i] = left / low[i, i]
                square[s, k] += y[i] ** 2
            for i in range(len(on) - 1, -1, -1):
                left = y[i]
                for p in range(i + 1, len(on)):
                    left -= low[p, i] * weight[s, on[p], k]
                weight[s, on[i], k] = left / low[i, i]
    return weight, np.minimum(square, CLOSEST)


@numba.njit(cache=True, nogil=True)
def _together(now, judges, lags, known, which, weight, square):
    """What the heights `judges` show together at every place, with spread 1, and how closely the height in question should go with it.

    known: from `_known_by`; which: the row of `weight` and of `square`, from `_shares`, for the heights that know a place
    """
    n, m = now.shape[1:]
    out, close, total = np.full((n, m), np.nan, np.float32), np.zeros((n, m)), np.empty(m)
    for x in range(n):
        if known[x]:
            total[:] = 0
            for q in range(len(judges)):
                if known[x] >> q & 1:
                    for k in range(m):
                        total[k] += weight[which[x], q, k] * now[judges[q], x + lags[q, x], k]
            for k in range(m):
                close[x, k] = np.sqrt(square[which[x], k])
                out[x, k] = total[k] / max(close[x, k], 1e-3)
    return out, close


def slid(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Places by which the papyrus lies further on in look b than in look a, around every place of a. Looks are NaN where unknown."""
    none = np.zeros(b.shape, np.float32)
    fit, met = _fits(np.nan_to_num(a), np.isfinite(a[:, 0]), np.nan_to_num(b), none, none[:, 0].copy(), np.isfinite(b[:, 0]), 0)
    mean = _sums(fit, WIDE, DEEP + 1) / np.maximum(_sums(met.astype(float), WIDE, DEEP + 1), 1)
    return LAGS[_path(5 * mean, SLIDE_PAIR)]


def nats(look, guess, close, worth, offs):
    """Evidence at every place of a look for each of `offs` turns to add to its number, where there is any, and the lag of each.

    `guess` is what the place should show and `close` the correlation to expect with it, both places x mixtures. The evidence is
    that of two normal variables with this correlation against that of two without any, times the samples that a mixture is `worth`.
    """
    left, there = 1 - close.astype(float) ** 2, np.nan_to_num(guess)
    square, both = worth * close**2 / (2 * left), worth * close / left * there
    plus = (-0.5 * np.log(left) * worth - square * there**2).sum(1)
    terms = (v.astype(np.float32) for v in (both, square, plus))
    out, met, way = _told(np.nan_to_num(look), np.isfinite(look[:, 0]), *terms, np.isfinite(guess[:, 0]), offs)
    worst = np.where(met, out, np.inf).min(1, keepdims=True)  # turns that lead out of the strip are as bad as the worst others
    worst = np.where(np.isfinite(worst), np.minimum(worst, 0), 0)
    return np.where(met, out, worst).astype(np.float32), met.any(1), way


def best_labels(gain, known, along, up, down, turn=PLACES):
    """The choice at every place that is best for all of them together, by an exact minimum cut.

    gain: places x choices, what each is good for where it is known
    along, up, down: the price of every step between the choices of a place and the next one, for a higher one on the next turn
    out, and for a lower one there
    """
    n, m = len(gain), gain.shape[1] - 1
    cost = np.where(known[:, None], gain.max(1, keepdims=True) - gain, 0.0)
    cost = np.rint(np.clip(cost, 0, 200) * FINENESS).astype(np.int64) + 1
    along, up, down = (round(v * FINENESS) for v in (along, up, down))
    node, source, sink = np.arange(n * m).reshape(n, m), n * m, n * m + 1  # node (x, k) stays with the source if the choice of x is above k
    edges = [
        (np.full(n, source), node[:, 0], cost[:, 0]),
        (node[:, :-1], node[:, 1:], cost[:, 1:-1]),
        (node[:, -1], np.full(n, sink), cost[:, -1]),
        (node[:, 1:], node[:, :-1], 10**8),
        (node[:-1], node[1:], along),
        (node[1:], node[:-1], along),
        (node[turn:], node[:-turn], up),
        (node[:-turn], node[turn:], down),
    ]
    a, b = (np.concatenate([edge[k].ravel() for edge in edges]) for k in (0, 1))
    room = np.concatenate([np.broadcast_to(edge[2], edge[0].shape).ravel() for edge in edges]).astype(np.int32)
    graph = coo_matrix((room, (a, b)), (n * m + 2,) * 2).tocsr()
    rest = graph - maximum_flow(graph, source, sink).flow
    rest.data = (rest.data > 0).astype(np.int8)
    rest.eliminate_zeros()
    reached = np.zeros(n * m + 2, bool)
    reached[breadth_first_order(rest, source, return_predecessors=False)] = True
    return reached[:-2].reshape(n, m).sum(1)


def _areas(label: np.ndarray, touching: np.ndarray | None = None) -> list[tuple[int, np.ndarray, np.ndarray]]:
    """Places with the same label other than 0 side by side, on the next turn or on the next piece: the label, their pieces, their places.

    label: pieces x places; touching: whether each piece but the last has the next one right below it
    """
    at, flat = np.arange(label.size).reshape(label.shape), label.ravel()
    pairs = [(at[:, :-1], at[:, 1:]), (at[:, :-PLACES], at[:, PLACES:])]
    if touching is not None:
        pairs.append((at[:-1][touching], at[1:][touching]))
    a, b = (np.concatenate([pair[k].ravel() for pair in pairs]) for k in (0, 1))
    same = (flat[a] != 0) & (flat[a] == flat[b])
    area = connected_components(coo_matrix((np.ones(same.sum(), bool), (a[same], b[same])), (len(flat),) * 2), directed=False)[1]
    on = np.flatnonzero(flat)
    if not len(on):
        return []
    on = on[np.argsort(area[on], kind="stable")]
    parts = np.split(on, np.flatnonzero(np.diff(area[on])) + 1)
    return [(int(flat[part[0]]), *np.divmod(part, label.shape[1])) for part in parts]


def moved(look: np.ndarray, added: np.ndarray) -> np.ndarray:
    """A look by the numbers to which these turns were added at every place; the mean where two places meet."""
    k = np.flatnonzero(np.isfinite(look[:, 0]))
    z = k + added[k] * PLACES
    on = (z >= 0) & (z < len(look))
    k, z = k[on], z[on]
    many, total = np.bincount(z, minlength=len(look))[:, None], np.zeros(look.shape)
    np.add.at(total, z, look[k])
    return np.where(many > 0, total / np.maximum(many, 1), np.nan).astype(np.float32)


class Heights:
    """The heights of a finished count: what each shows along the strip by its numbers, and the turns added to these so far."""

    def __init__(self, looks: np.ndarray, z: np.ndarray, kin: Kin, threads: int = 2, knots=None):
        """looks: heights x places x mixtures, NaN where unknown; z: the middle of each; knots: `closeness` of an earlier count."""
        self.first, self.now, self.kin, self.threads, self.lags = looks, looks.copy(), kin, threads, {}
        self.added = np.zeros(looks.shape[:2], np.int64)
        self.full = np.flatnonzero(np.isfinite(looks[:, :, 0]).any(1))
        steps = np.rint(np.abs(np.subtract.outer(z, z)) / (BANDS * HIGH * SPACE)).astype(int)
        self.apart = np.minimum(np.where(np.eye(len(z), dtype=bool), 0, np.maximum(steps, 1)), len(kin.whole) - 1)
        self.grip = np.ones(looks.shape[1])  # share of the closeness that `kin` expects which is really there, at every place
        self.knots = knots or self.closeness()
        self.grip = np.interp(np.arange(looks.shape[1]), *self.knots)

    def _each(self, job, *items):
        with ThreadPoolExecutor(self.threads) as pool:
            return list(pool.map(job, *items))

    def _ready(self):
        """All lags that are not known yet, before the work is shared out."""
        todo = [pair for pair in combinations(self.full.tolist(), 2) if pair not in self.lags]
        self.lags |= dict(zip(todo, self._each(lambda pair: slid(self.now[pair[0]], self.now[pair[1]]), todo)))

    def lag(self, i: int, j: int):
        """Places by which the papyrus lies further on at height j than at height i."""
        return 0 if i == j else self.lags[i, j] if i < j else -self.lags[j, i]

    def others(self, run: np.ndarray) -> np.ndarray:
        return self.full[~np.isin(self.full, run)]

    def guess(self, h: int, judges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """What height h should show as told by `judges`, and how closely it should go with that: places of the nearest judge x mixtures."""
        judges = judges[np.argsort(self.apart[h, judges], kind="stable")[:62]]  # as many as a number has bits for: 60 cm of a scroll
        lags = np.stack([np.broadcast_to(self.lag(judges[0], g), len(self.grip)) for g in judges])
        known = _known_by(self.now, judges, lags)
        sets, which = np.unique(known, return_inverse=True)
        to_h, among = (self.kin.whole[self.apart[at]].astype(float) for at in ((h, judges), np.ix_(judges, judges)))
        return _together(self.now, judges, lags, known, which, *_shares(sets, to_h, among))

    def told(self, h: int, judges: np.ndarray, offs: np.ndarray):
        """The `nats` for each of `offs` turns more at every place of height h, by what `judges` show."""
        guess, close = self.guess(h, judges)
        return nats(self.now[h], guess, close * self.grip[:, None], self.kin.worth, offs)

    def agreement(self) -> float:
        """How well all heights go together at their present numbers, each one told by all others, in nats."""
        if len(self.full) < 2:
            return 0.0
        self._ready()
        return float(sum(self._each(lambda h: self.told(h, self.others([h]), OFF[:1] * 0)[0].sum(dtype=float), self.full)))

    def closeness(self) -> tuple[np.ndarray, np.ndarray]:
        """How closely the heights really go together, as a share of what `kin` expects: the places it was measured at, and the share."""
        if len(self.full) < 2:
            return np.zeros(1), np.zeros(1)
        self._ready()
        n, each = len(self.grip), BLOCK * PLACES

        def share(h):
            guess, close = self.guess(h, self.others([h]))
            _, known, way = nats(self.now[h], guess, close, self.kin.worth, OFF[:1] * 0)
            x = np.flatnonzero(known)
            z = x + LAGS[way[x, 0]]
            on = (z >= 0) & (z < n)
            x, z = x[on], z[on]
            on = np.isfinite(guess[z, 0])
            x, z = x[on], z[on]
            weights = np.ones(len(x)), (self.now[h][x] * guess[z]).sum(1), close[z].sum(1)
            many, got, want = (np.bincount(x // each, v, n // each + 1)[: n // each] for v in weights)
            return np.where(many >= each / 5, got / np.maximum(want, 1e-9), np.nan)

        shares = np.array(self._each(share, self.full))
        good = np.flatnonzero(np.isfinite(shares).any(0))
        if not len(good):
            return np.zeros(1), np.zeros(1)
        return (good + 0.5) * each, np.clip(np.nanmedian(shares[:, good], 0), 0, 1)

    def trusted(self) -> int:
        """How many turns, from the innermost one out, go together closely enough at all heights for a mend."""
        at, share = self.knots
        share = np.median(np.stack([np.pad(share, 1, mode="edge")[k : k + len(share)] for k in range(3)]), 0)  # a single block may be off
        close = np.r_[False, share >= max(TRUST[0] * np.percentile(share, 75), TRUST[1]), False]
        runs = np.flatnonzero(np.diff(close.astype(int))).reshape(-1, 2)
        return int(at[max(runs, key=lambda run: run[1] - run[0])[1] - 1] // PLACES + BLOCK / 2) if len(runs) else 0

    def move(self, run: np.ndarray, at: np.ndarray, by: int):
        """Adds turns to the numbers that these places have at these heights now."""
        n, inside = len(self.grip), np.zeros(len(self.grip), bool)
        inside[at] = True
        for h in run:
            z = np.arange(n) + self.added[h] * PLACES
            on = np.flatnonzero((z >= 0) & (z < n))
            self.added[h, on[inside[z[on]]]] += by
            self.now[h] = moved(self.first[h], self.added[h])
        self.lags = {pair: lag for pair, lag in self.lags.items() if pair[0] not in run and pair[1] not in run}

    def asked(self, run: np.ndarray, ease: float, turns: int) -> list[tuple[float, int, np.ndarray, np.ndarray]]:
        """The moves that the heights outside of a run ask of its first `turns`: what each promises, the turns to add, the run, the places."""
        judges, rest, part = self.others(run), len(OFF) // 2, slice(turns * PLACES)
        total, known = 0.0, False
        for h in run:
            fit, on, _ = self.told(h, judges, OFF)
            total, known = total + np.where(on[:, None], fit, 0), known | on
        gain, label = total[part].astype(float), np.zeros(len(known), int)
        gain[:, rest] += STAY * len(run)
        label[part] = OFF[best_labels(gain, known[part], *(price * ease for price in CHANGE))]
        label[~known] = 0
        out = []
        for by, _, at in _areas(label[None]):
            if len(at) >= LEAST:
                inside = np.zeros(len(label), bool)
                inside[at] = True
                along, across = (inside[1:] != inside[:-1]).sum(), (inside[PLACES:] != inside[:-PLACES]).sum()
                price = abs(by) * ease * (CHANGE[0] * along + (CHANGE[1] + CHANGE[2]) / 2 * across)
                promise = float((total[at, rest + by] - total[at, rest]).sum() - price)
                if promise >= GAIN:
                    out.append((promise, by, run, at))
        return out

    def improve(self, turns: int) -> list[tuple[float, int, np.ndarray, np.ndarray]]:
        """Moves runs of heights on their first `turns` as long as all heights then agree better: what each brought, turns added, run, places."""
        n, stayed, now, taken = len(self.full), [], self.agreement(), np.zeros(self.added.shape, bool)
        runs = [self.full[i : i + long] for long in range(1, (n - 1) // 2 + 1) for i in range(n - long + 1)]  # most heights lie outside
        for ease in EASE:
            for _ in range(PASSES):
                self._ready()
                asked = self._each(self.asked, runs, repeat(ease), repeat(turns))
                tried, kept, taken[:] = 0, 0, False
                for _, by, run, at in sorted(chain(*asked), key=lambda move: -move[0]):
                    if tried == TRIES:
                        break
                    if taken[np.ix_(run, at)].mean() > 0.1:
                        continue
                    tried, before = tried + 1, (self.added[run], self.now[run], self.lags)
                    self.move(run, at, by)
                    then = self.agreement()
                    if then - now < KEEP:
                        self.added[run], self.now[run], self.lags = before
                        continue
                    stayed.append((then - now, by, run, at))
                    taken[np.ix_(run, at)] = True
                    now, kept = then, kept + 1
                if not kept:
                    break
        return stayed


def closer(heights: Heights, pieces: np.ndarray, of: np.ndarray, touching: np.ndarray, turns: int):
    """Where the moves of whole heights begin and end: for every piece and place which of `NEAR` to add, the evidence and where it is.

    Only the first `turns` may move.

    pieces: pieces x places x mixtures by the numbers of the count, NaN where unknown; of: the height that each lies in
    touching: whether each piece but the last has the next one right below it
    """
    count, n, rest, part = len(pieces), len(heights.grip), len(NEAR) // 2, slice(turns * PLACES)
    fit, known = np.zeros((count, n, len(NEAR)), np.float32), np.zeros((count, n), bool)
    heights._ready()

    def told(h):
        guess, close = heights.guess(h, heights.others([h]))
        for p in np.flatnonzero(of == h):
            fit[p], known[p], _ = nats(pieces[p], guess, close * heights.grip[:, None], heights.kin.worth * SHARE, NEAR)

    heights._each(told, heights.full)
    label = np.full((count, n), rest)
    label[:, part] = np.clip(heights.added[of][:, part], NEAR[0], NEAR[-1]) + rest
    steps, stale = np.abs(np.subtract.outer(NEAR, NEAR)), np.ones(count, bool)
    meets = np.r_[False, touching, False]  # whether something lies on top of a piece, and with the next one whether below it

    def cut(p):
        gain = fit[p, part].astype(float)
        gain[:, rest] += STAY / 3
        for q in (p - 1, p + 1):
            if meets[max(p, q)]:
                gain -= BETWEEN * steps[label[q, part]] * (known[p, part] & known[q, part])[:, None]
        return best_labels(gain, known[p, part], *CLOSER)

    for sweep in range(2 * SWEEPS):  # all pieces with an odd number at once, then the others; one again only if one beside it changed
        mine = np.flatnonzero(stale & (np.arange(count) % 2 == sweep % 2))
        stale[mine] = False
        for p, new in zip(mine, heights._each(cut, mine)):
            if (new != label[p, part]).any():
                label[p, part] = new
                stale[[q for q in (p - 1, p + 1) if meets[max(p, q)]]] = True
        if not stale.any():
            break
    asks = np.zeros(known.shape, bool)
    asks[:, part] = known[:, part]
    return label, fit, known, asks


def hints(label, fit, known, asks, touching):
    """What the next count is told: pieces, places by the numbers so far, the number to have there, and how much each counts."""
    rest = len(NEAR) // 2
    own = np.where(asks[..., None], fit, 0.0).astype(float)
    total, meet = own.copy(), touching[:, None, None]
    total[1:] += own[:-1] * meet
    total[:-1] += own[1:] * meet
    total = np.stack([_sums(v, WIDE // 2, 1) for v in total])
    mine = np.take_along_axis(total, label[..., None], 2)[..., 0]
    np.put_along_axis(total, label[..., None], -np.inf, 2)
    lead = mine - total.max(2)
    across = np.abs(np.arange(-PLACES - 2, PLACES + 3))
    around = np.repeat(((across <= 5) | (np.abs(across - PLACES) <= 2))[None], 5, 0)  # 2 pieces up and down, 5 places, a turn in and out
    low = minimum_filter(np.where(known, label, 99), footprint=around, mode="constant", cval=99)
    high = maximum_filter(np.where(known, label, -99), footprint=around, mode="constant", cval=-99)
    border = (low < label) | (high > label)
    moves = asks & (label != rest) & (lead >= LEAD)
    stays = known & (label == rest) & (~border | (lead >= LEAD))
    weight = np.where(moves, np.clip(lead / 4, 3 / 8, 1), 3 / 16)
    piece, at = np.nonzero(moves | stays)
    return piece, at, at // PLACES + NEAR[label[piece, at]], weight[piece, at]


def counted_again(slab: Slab, turn, flow, told, beside, seam: int) -> np.ndarray:
    """The turns of a slab counted once more from its sheets, with hints for its places and held by the slabs beside it.

    turn, flow: its numbers so far, and what its wishes carried in its count alone, which only saves time
    told: `hints` for its pieces; beside: its patches at a border, their numbers by the sheets that go on there, and the trust in each
    """
    lines = slab.sizes()
    held = lines > 0
    at, wishes = np.where(held, np.cumsum(held), -1), Wishes(SCALE)  # piece 0 stands for turn 0
    a, b, d, up, down, _ = slab.wishes(seam)
    wishes.add(at[a], at[b], d, up, down, flow)
    piece, where = pieces_of(slab), place(turn, slab.ring.col, seam)
    places = (int(turn.max()) + 1) * PLACES
    on = np.flatnonzero(held & (where >= 0))
    spots, of = np.unique(piece[on] * places + where[on], return_inverse=True)  # all patches of a piece at a place are told together
    hub, total = at.max() + 1 + np.arange(len(spots)), np.bincount(of, lines[on])
    wishes.add(at[on], hub[of], np.zeros(len(on), int), HOLD * lines[on], HOLD * lines[on])
    piece, where, number, weight = told
    spot = np.where(where < places, piece * places + where, -1)
    k = np.minimum(np.searchsorted(spots, spot), len(spots) - 1)
    hit = spots[k] == spot
    k, pull = k[hit], PULL * weight[hit] * total[k[hit]]
    wishes.add(np.zeros(len(k), int), hub[k], number[hit], pull, pull)
    for patch, number, trust in beside:
        on = held[patch]
        wishes.add(np.zeros(on.sum(), int), at[patch[on]], number[on], LINK * trust[on], LINK * trust[on])
    start = np.concatenate([[0], turn[held], spots % places // PLACES])
    new = wishes.number(len(start), start)
    return np.where(held, new[at] - new[0], 0)


def pieces_of(slab: Slab) -> np.ndarray:
    """The piece that every patch lies in."""
    return np.minimum(slab.ring.row // PIECE, max(len(slab.ring.lines.heights) // PIECE, 1) - 1)


def _price(off: np.ndarray, up: np.ndarray, down: np.ndarray) -> np.ndarray:
    """What a count pays for pairs of patches that end this many turns too far out."""
    return np.where(off > 0, up * off, -down * off)


def torn(slab: Slab, turn: np.ndarray, seam: int) -> float:
    """What a count pays for torn sheets in a slab."""
    a, b, d, up, down, link = slab.wishes(seam)
    return float(_price(turn[b] - turn[a] - d, up, down)[link].sum())


@dataclass
class Shown:
    """What a slab shows along the strip by the numbers of a count. Looks are places x mixtures, NaN where unknown."""

    looks: list[np.ndarray]  # of its heights
    z: list[float]  # the middle of each
    pieces: list[np.ndarray]  # looks of its pieces
    ends: list[tuple[float, float]]  # the lowest and the greatest height of each piece
    of: np.ndarray  # the height that each piece lies in
    piece: np.ndarray  # of every patch
    place: np.ndarray  # of every patch
    lines: np.ndarray  # of every patch
    torn: float

    @classmethod
    def of_slab(cls, slab: Slab, turn: np.ndarray, seam: int, kin: Kin) -> "Shown":
        z = slab.ring.lines.heights
        heights = in_heights(np.stack([evened(code) for code in slab.codes(turn, seam)]), z)
        pieces = [evened(code)[None] for code in slab.codes(turn, seam, PIECE)]
        bands = np.repeat(np.arange(len(heights)), [len(codes) for codes, _ in heights])
        return cls(
            [_look(codes, kin) for codes, _ in heights],
            [sum(ends) / 2 for _, ends in heights],
            [_look(codes, kin) for codes in pieces],
            [(float(z[i * PIECE]), float(z[min((i + 1) * PIECE, len(z)) - 1])) for i in range(len(pieces))],
            bands[np.minimum(np.arange(len(pieces)) * PIECE // HIGH, len(bands) - 1)],
            pieces_of(slab),
            place(turn, slab.ring.col, seam),
            slab.sizes(),
            torn(slab, turn, seam),
        )


def _look(codes: np.ndarray, kin: Kin) -> np.ndarray:
    """What evened codes (codes x places x readings) of one height show together, every mixture with spread 1, NaN where unknown."""
    mixed, known = mixtures(codes, kin)
    if known.any():
        mixed = mixed / np.maximum(mixed[known].std(0), 1e-6)
    return np.where(known[:, None], mixed, np.nan).astype(np.float32)


def _padded(look: np.ndarray, places: int) -> np.ndarray:
    return np.concatenate([look, np.full((places - len(look), look.shape[1]), np.nan, look.dtype)])


class Mender:
    """A finished count of several slabs, looked at and counted again."""

    def __init__(self, slab, turns: dict, flows: dict, borders: dict, seam: int, kin: Kin | None = None, threads: int = 4):
        """slab: gives the slab of a number when it is needed, so that not all are in memory at once
        turns, flows: by the slab's number the turn of every patch, and what its wishes carried in its count alone
        borders: for slab k the patches of k and k + 1 that belong to one sheet, and the trust in each pair
        """
        self.slab, self.turns, self.flows, self.borders, self.seam = slab, turns, flows, borders, seam
        self.kin, self.threads, self.knots = kin or Kin.load(), threads, None
        self.full = sorted(turns)
        self.look()

    def _each(self, job, *items):
        with ThreadPoolExecutor(min(self.threads, AT_ONCE)) as pool:
            return list(pool.map(job, *items))

    def look(self):
        """What all heights show by the numbers that the count has now, how well they agree, and what it pays for torn sheets."""
        seen = self.shown = self._each(lambda k: Shown.of_slab(self.slab(k), self.turns[k], self.seam, self.kin), self.full)
        places = (max(int(turn.max()) for turn in self.turns.values()) + 1 + OFF[-1]) * PLACES
        looks = np.stack([_padded(look, places) for v in seen for look in v.looks])
        self.heights = Heights(looks, np.concatenate([v.z for v in seen]), self.kin, self.threads, self.knots)
        self.knots = self.heights.knots  # that of the first look stays, so that all counts can be compared
        self.pieces = np.stack([_padded(look, places) for v in seen for look in v.pieces])
        first = np.cumsum([0] + [len(v.looks) for v in seen])
        self.of = np.concatenate([v.of + start for v, start in zip(seen, first)])
        ends = np.cumsum([len(v.pieces) for v in seen])
        self.touching = np.ones(len(self.pieces) - 1, bool)
        self.touching[[end - 1 for end, a, b in zip(ends, self.full, self.full[1:]) if b != a + 1]] = False
        self.start = dict(zip(self.full, ends - np.array([len(v.pieces) for v in seen])))  # the number of each slab's first piece
        self.agreement = self.heights.agreement()
        self.torn = sum(v.torn for v in seen) + sum(self._torn_across(k) for k in self.borders)

    def _torn_across(self, k: int) -> float:
        a, b, trust = self.borders[k]
        return float((LINK * trust * np.abs(self.turns[k][a] - self.turns[k + 1][b])).sum())

    def again(self) -> bool:
        """One round: moves, the closer look and a new count of every slab. False if no move is worth it; then all stays as it is."""
        turns = self.heights.trusted()
        self.moves = self.heights.improve(turns)
        if not self.moves:
            return False
        label, *evidence = closer(self.heights, self.pieces, self.of, self.touching, turns)
        piece, at, number, weight = hints(label, *evidence, self.touching)
        now = {}  # the numbers to expect at first, then those that were counted
        for k, v in zip(self.full, self.shown):
            now[k] = self.turns[k] + np.where(v.place >= 0, NEAR[label[self.start[k] + v.piece, np.maximum(v.place, 0)]], 0)

        def count(k):
            first, last = self.start[k], self.start[k] + len(self.shown[self.full.index(k)].pieces)
            on, beside = (piece >= first) & (piece < last), []
            if k in self.borders:
                a, b, trust = self.borders[k]
                beside.append((a, now[k + 1][b], trust))
            if k - 1 in self.borders:
                a, b, trust = self.borders[k - 1]
                beside.append((b, now[k - 1][a], trust))
            told = piece[on] - first, at[on], number[on], weight[on]
            return counted_again(self.slab(k), self.turns[k], self.flows[k], told, beside, self.seam)

        for half in (self.full[::2], self.full[1::2]):  # the second half is held by what was really counted beside it
            now |= dict(zip(half, self._each(count, half)))
        self.turns = self.confirmed(now)
        self.look()
        return True

    def confirmed(self, now: dict) -> dict:
        """New turns for all slabs, but the present ones in every area of changed patches whose sheets are not clearly torn less by the new ones.

        Heights that share a mistake can outvote one that is right, and then only its sheets can tell.
        """
        sizes = [len(self.turns[k]) for k in self.full]
        start, old = dict(zip(self.full, np.cumsum([0, *sizes]))), np.concatenate([self.turns[k] for k in self.full])
        new = np.concatenate([now[k] for k in self.full])
        changed = old != new

        def within(k):
            a, b, d, up, down, link = self.slab(k).wishes(self.seam)
            on = np.flatnonzero(changed[start[k] + a] | changed[start[k] + b])
            return start[k] + a[on], start[k] + b[on], d[on], up[on] * link[on], down[on] * link[on]  # a step to the next turn only joins

        parts = self._each(within, self.full)
        for k, (a, b, trust) in self.borders.items():
            on = np.flatnonzero(changed[start[k] + a] | changed[start[k + 1] + b])
            parts.append((start[k] + a[on], start[k + 1] + b[on], np.zeros(len(on), int), LINK * trust[on], LINK * trust[on]))
        a, b, d, up, down = (np.concatenate(v) for v in zip(*parts))
        more = _price(new[b] - new[a] - d, up, down) - _price(old[b] - old[a] - d, up, down)
        both = changed[a] & changed[b]
        area = connected_components(coo_matrix((np.ones(both.sum(), bool), (a[both], b[both])), (len(old),) * 2), directed=False)[1]
        worse, better = (np.bincount(area[np.where(changed[a], a, b)], np.maximum(v, 0), len(old)) for v in (more, -more))
        new = np.where(changed & (worse > PAID * better)[area], old, new)
        return dict(zip(self.full, np.split(new, np.cumsum(sizes)[:-1])))


def changes(before: dict, mender: Mender) -> list[dict]:
    """The areas with another number than before, the largest first: heights, turns by the new numbers, turns added, places of all pieces.

    A mistake seldom goes all the way round, so each also has its share of the papyrus between these heights and turns.
    """
    label, known = np.zeros(mender.pieces.shape[:2], int), np.zeros(mender.pieces.shape[:2], bool)
    for k, v in zip(mender.full, mender.shown):
        turn, held, mine = mender.turns[k], v.lines > 0, slice(mender.start[k], mender.start[k] + len(v.pieces))
        added, most, at = turn - before[k], np.zeros(label[mine].shape), np.arange(label.shape[1]) // PLACES
        for by in np.unique(added[held]):
            on, lines = (added == by) & (v.place >= 0), np.zeros(most.shape[::-1])
            np.add.at(lines, (v.place[on], v.piece[on]), v.lines[on])
            lines = _sums(lines, WIDE // 2, 0).T  # a patch may be wider than a place
            label[mine][lines > most] = by
            most = np.maximum(lines, most)
        known[mine] = (most > 0) & (turn[held].min() <= at) & (at <= turn[held].max())
    label[~known] = 0
    ends, out = [end for v in mender.shown for end in v.ends], []
    for by, piece, at in _areas(label, mender.touching):
        if len(at) >= NOTED:
            (low, high), (first, last) = (np.percentile(v, (2, 98)).astype(int).tolist() for v in (piece, at // PLACES))
            inside = (low <= piece) & (piece <= high) & (first <= at // PLACES) & (at // PLACES <= last)
            share = float(inside.sum() / known[low : high + 1, first * PLACES : (last + 1) * PLACES].sum())
            out.append({"z": [ends[low][0], ends[high][1]], "turns": [first, last], "added": by, "places": len(at), "share": share})
    return sorted(out, key=lambda area: -area["places"])


def mended(slab, turns: dict, flows: dict, borders: dict, seam: int, kin=None, threads=4, say=lambda text: None) -> tuple[dict, dict]:
    """A finished count put right: the turn of every patch by the slab's number, and what was found and changed.

    A round of `Mender.again` stays only if all heights together agree better by it.
    """
    mender = Mender(slab, turns, flows, borders, seam, kin, threads)
    first = mender.heights.trusted()
    was = best = mender.agreement, mender.torn, turns
    out = {"turns": first, "agreement": [was[0]] * 2, "torn": [was[1]] * 2, "renumbered": 0.0, "raised": 0, "patches": []}
    if not first or len(mender.heights.full) < 3:
        return turns, out
    for number in range(1, ROUNDS + 1):
        say(f"comparing all heights on the innermost {first} turns, round {number}")
        if not mender.again() or mender.agreement - best[0] < KEEP:
            break
        say(f"{len(mender.moves)} moves: the heights agree better by {mender.agreement - best[0]:.0f}, the sheets are torn {mender.torn / was[1]:.4f} times as much")
        best = mender.agreement, mender.torn, mender.turns
        out |= {"patches": changes(turns, mender), "agreement": [was[0], best[0]], "torn": [was[1], best[1]]}
        lines = [v.lines for v in mender.shown]
        other = sum(size[best[2][k] != turns[k]].sum() for k, size in zip(mender.full, lines))
        out["renumbered"] = float(other / sum(size.sum() for size in lines))
    out["raised"] = raised = -min(0, *(int(turn.min()) for turn in best[2].values()))  # no turn has a number below 0
    for area in out["patches"]:
        area["turns"] = [turn + raised for turn in area["turns"]]
    return {k: turn + raised for k, turn in best[2].items()}, out


def in_words(about: dict | None) -> list[str]:
    """What to say of what `mended` changed."""
    if not about or not about["renumbered"]:
        return []
    said = [f"All heights were compared, and {about['renumbered']:.1%} of the papyrus got another number (--no-mend leaves this out)."]
    if about["raised"]:
        said.append(f"After that all numbers went up by {about['raised']}, because a turn was found inside of turn 0.")
    for area in about["patches"][:NAMED]:
        (low, high), (first, last), added = area["z"], area["turns"], area["added"]
        change = f"{abs(added)} {'higher' if added > 0 else 'lower'}"
        said.append(f"From z {low:.0f} to {high:.0f}, turns {first} to {last} are numbered {change} than before on {area['share']:.0%} of their papyrus.")
    if len(about["patches"]) > NAMED:
        said.append(f"{len(about['patches']) - NAMED} smaller areas like these are listed in roll.json, under mended.")
    return said
