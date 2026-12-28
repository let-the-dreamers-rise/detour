"""Whole turn numbers for many pieces of papyrus at once, from evidence that does not all agree.

Each wish says that piece b lies d turns further out than piece a. Missing it costs `up` for every turn that b ends too far
out and `down` for every turn too far in. The numbers found have the smallest total cost there is. This is the dual of a
minimum-cost flow: the pull on every piece is carried away through wishes that are just met, and where it cannot get out,
the whole group that is stuck moves until another wish is met.
"""

from concurrent.futures import ThreadPoolExecutor
from itertools import pairwise

import numba
import numpy as np

FAR = 1 << 30
HEAVY = 1 << 30  # steps of cost that one wish may weigh at most, so that they fit into four bytes
PAUSE = 100_000_000  # looks at a wish between two reports of the solver, some seconds


@numba.njit(cache=True, nogil=True)
def _arcs(n, a, b):
    """Every wish seen from both its ends: 2e from a[e], 2e + 1 from b[e], grouped by the piece they start from."""
    head = np.zeros(n + 1, np.int64)
    for e in range(len(a)):
        head[a[e] + 1] += 1
        head[b[e] + 1] += 1
    for k in range(n):
        head[k + 1] += head[k]
    at = head[:-1].copy()
    arc = np.empty(2 * len(a), np.int32)
    for e in range(len(a)):
        arc[at[a[e]]] = 2 * e
        at[a[e]] += 1
        arc[at[b[e]]] = 2 * e + 1
        at[b[e]] += 1
    return head, arc


@numba.njit(cache=True, nogil=True, inline="always")
def _out(i, a, b, flow, up, down):
    """Where arc i leads, and how much more pull it can carry there."""
    e = i >> 1
    return (a[e], flow[e] + down[e]) if i & 1 else (b[e], up[e] - flow[e])


@numba.njit(cache=True, nogil=True, inline="always")
def _in(i, a, b, flow, up, down):
    """The piece at the other end of arc i, and how much more pull it could send here."""
    e = i >> 1
    return (a[e], up[e] - flow[e]) if i & 1 else (b[e], flow[e] + down[e])


@numba.njit(cache=True, nogil=True)
def _heights(n, a, b, off, flow, up, down, head, arc, pull, height, queue):
    """Steps from every piece to the nearest one that still takes pull, through wishes that are met."""
    height[:] = FAR
    first, last = 0, 0
    for k in range(n):
        if pull[k] < 0:
            height[k] = 0
            queue[last] = k
            last += 1
    while first < last:
        k = queue[first]
        first += 1
        for q in range(head[k], head[k + 1]):
            if off[arc[q] >> 1] == 0:
                o, room = _in(arc[q], a, b, flow, up, down)
                if room > 0 and height[o] == FAR:
                    height[o] = height[k] + 1
                    queue[last] = o
                    last += 1


@numba.njit(cache=True, nogil=True)
def _carry(n, a, b, off, flow, up, down, head, arc, pull, height, queue, waiting, inside, at, much):
    """Carry pull downhill to pieces that take it (push and relabel), until none can move, which it says, or `much` has been done."""
    done = 0
    while done < much:
        _heights(n, a, b, off, flow, up, down, head, arc, pull, height, queue)
        at[:] = head[:-1]
        first, count = 0, 0
        for k in range(n):
            if pull[k] > 0 and height[k] < FAR:
                waiting[count] = k
                count += 1
                inside[k] = True
        if count == 0:
            return True, done
        work, enough = 0, 6 * n + len(arc) // 2  # then the heights are worth measuring again
        while count > 0 and work < enough:
            k = waiting[first]
            first = (first + 1) % n
            count -= 1
            inside[k] = False
            while pull[k] > 0 and height[k] < FAR:
                if at[k] == head[k + 1]:
                    low = FAR
                    for q in range(head[k], head[k + 1]):
                        if off[arc[q] >> 1] == 0:
                            o, room = _out(arc[q], a, b, flow, up, down)
                            if room > 0:
                                low = min(low, height[o])
                    work += head[k + 1] - head[k] + 12
                    height[k] = FAR if low >= n else low + 1
                    at[k] = head[k]
                    continue
                i = arc[at[k]]
                if off[i >> 1] == 0:
                    o, room = _out(i, a, b, flow, up, down)
                    if room > 0 and height[o] == height[k] - 1:
                        g = min(pull[k], room)
                        flow[i >> 1] += -g if i & 1 else g
                        pull[k] -= g
                        took = pull[o] <= 0
                        pull[o] += g
                        if took and pull[o] > 0 and not inside[o]:
                            waiting[(first + count) % n] = o
                            count += 1
                            inside[o] = True
                        if pull[k] == 0:
                            break
                        if g < room:
                            continue
                at[k] += 1
        for q in range(count):
            inside[waiting[(first + q) % n]] = False
        done += work + len(arc)
    return False, done


@numba.njit(cache=True, nogil=True)
def _move(group, inside, a, b, off, head, arc, x):
    """Moves a group that cannot pass on its pull inwards, just until the next wish between it and the others is met."""
    step = FAR
    for k in group:
        for q in range(head[k], head[k + 1]):
            i = arc[q]
            e = i >> 1
            if not inside[a[e] if i & 1 else b[e]]:
                away = off[e] if i & 1 else -off[e]
                if away > 0:
                    step = min(step, away)
    for k in group:
        x[k] -= step
        for q in range(head[k], head[k + 1]):
            i = arc[q]
            e = i >> 1
            if not inside[a[e] if i & 1 else b[e]]:
                off[e] += -step if i & 1 else step


@numba.njit(cache=True, nogil=True)
def _serve(n, a, b, off, flow, up, down, head, arc, pull, x, inside, came, queue):
    """Serve the pieces with pull left one by one, as long as each needs to look at few others only.

    Pull goes the shortest way to a piece that takes it. Where there is none within reach, all within reach move as one group.
    Returns how much was done.
    """
    work = 0
    for most in (30, 300, 3000, 30000):
        left = 0
        for s in range(n):
            while pull[s] > 0:
                if work > len(arc):
                    return work
                queue[0], inside[s], found = s, True, -1
                first, last = 0, 1
                while first < last <= most and found < 0:
                    k = queue[first]
                    first += 1
                    work += head[k + 1] - head[k]
                    for q in range(head[k], head[k + 1]):
                        i = arc[q]
                        if off[i >> 1] == 0:
                            o, room = _out(i, a, b, flow, up, down)
                            if room > 0 and not inside[o]:
                                inside[o], came[o], queue[last] = True, i, o
                                last += 1
                                if pull[o] < 0:
                                    found = o
                                    break
                if found >= 0:
                    g, o = min(pull[s], -pull[found]), found
                    while o != s:
                        g = min(g, _out(came[o], a, b, flow, up, down)[1])
                        o = _out(came[o] ^ 1, a, b, flow, up, down)[0]
                    pull[s] -= g
                    pull[found] += g
                    o = found
                    while o != s:
                        flow[came[o] >> 1] += -g if came[o] & 1 else g
                        o = _out(came[o] ^ 1, a, b, flow, up, down)[0]
                elif first == last:
                    _move(queue[:last], inside, a, b, off, head, arc, x)
                inside[queue[:last]] = False
                if found < 0 and first < last:
                    left += 1
                    break
        if left == 0:
            break
    return work


@numba.njit(cache=True, nogil=True)
def _begin(n, a, b, d, up, down, x, flow):
    """The arcs and the pull of every piece. From here on `d` holds how far every wish is missed: the largest counts just fit into memory."""
    head, arc = _arcs(n, a, b)
    pull = np.zeros(n, np.int64)
    for e in range(len(a)):
        d[e] = x[b[e]] - x[a[e]] - d[e]
        flow[e] = up[e] if d[e] > 0 else -down[e] if d[e] < 0 else min(max(flow[e], -down[e]), up[e])
        pull[b[e]] += flow[e]
        pull[a[e]] -= flow[e]
    return head, arc, pull


@numba.njit(cache=True, nogil=True)
def _go_on(n, a, b, off, flow, up, down, head, arc, pull, x, much):
    """Moves x on towards the cheapest whole numbers, until it is there, which it says, or until about `much` has been done."""
    height, queue, waiting = np.empty(n, np.int32), np.empty(n, np.int32), np.empty(n, np.int32)
    inside, at, stuck = np.zeros(n, np.bool_), np.empty(n, np.int64), np.zeros(n, np.bool_)
    while much > 0:
        much -= _serve(n, a, b, off, flow, up, down, head, arc, pull, x, inside, waiting, queue)
        if pull.max() <= 0:
            return True
        still, work = _carry(n, a, b, off, flow, up, down, head, arc, pull, height, queue, waiting, inside, at, max(much, 1))
        much -= work
        if not still:
            return False
        # what is stuck, and all that it still reaches, moves inwards as one group
        last = 0
        for k in range(n):
            stuck[k] = pull[k] > 0
            if stuck[k]:
                queue[last] = k
                last += 1
        if last == 0:
            return True
        first = 0
        while first < last:
            k = queue[first]
            first += 1
            for q in range(head[k], head[k + 1]):
                if off[arc[q] >> 1] == 0:
                    o, room = _out(arc[q], a, b, flow, up, down)
                    if room > 0 and not stuck[o]:
                        stuck[o] = True
                        queue[last] = o
                        last += 1
        _move(queue[:last], stuck, a, b, off, head, arc, x)
        much -= n
    return False


def _settle(n, a, b, d, up, down, x, flow, watch=None):
    """Move x to the cheapest whole numbers. Wishes have ends a and b, both costs whole and not below 0. `d` is used up.

    `flow` is the pull that every wish carries. The one of an earlier answer to nearly the same question saves most of the work.
    `watch` is called every few seconds with x, `flow` and the share of the pull that still has to be carried away.
    """
    head, arc, pull = _begin(n, a, b, d, up, down, x, flow)
    whole = max(int(pull[pull > 0].sum()), 1)
    while not _go_on(n, a, b, d, flow, up, down, head, arc, pull, x, max(PAUSE, 4 * len(arc))):
        if watch:
            watch(x, flow, int(pull[pull > 0].sum()) / whole)


def cost(x, a, b, d, up, down) -> float:
    """What the numbers x cost."""
    g = x[b] - x[a] - d
    return float((up * np.maximum(g, 0) + down * np.maximum(-g, 0)).sum())


def _whole(a, b, d, up, down, scale):
    """The wishes that cost something, with costs in whole steps of 1 / `scale`, and which they are; refuses costs without a cheapest answer."""
    a, b, d, up, down = (np.asarray(v) for v in (a, b, d, up, down))
    if not (np.isfinite(up).all() and np.isfinite(down).all() and (up >= 0).all() and (down >= 0).all()):
        raise ValueError("Costs must be finite and not below 0.")
    if max(up.max(initial=0), down.max(initial=0)) * scale > HEAVY:
        raise ValueError(f"Costs must not be above {HEAVY / scale:.3g}.")
    u, v = np.round(up * scale).astype("i4"), np.round(down * scale).astype("i4")
    on = ((u > 0) | (v > 0)) & (a != b)
    return *(k[on].astype("i4") for k in (a, b, d)), u[on], v[on], on


class Wishes:
    """Evidence gathered part by part, in 24 bytes for each wish, for counts that would not fit into memory twice.

    Costs are rounded to 1 / `scale`.
    """

    def __init__(self, scale=20.0):
        self.scale, self.parts = scale, []

    def add(self, a, b, d, up, down, flow=None):
        """Piece b lies d turns further out than piece a; `up` and `down` are the costs of every turn too many and too few.

        `flow` is what each wish carried in the answer to a similar question, see `number_in_parts`. It only saves time.
        """
        *wishes, on = _whole(a, b, d, up, down, self.scale)
        self.parts.append([*wishes, np.zeros(len(wishes[0]), "i4") if flow is None else np.asarray(flow)[on].astype("i4")])

    def __len__(self):
        return sum(len(part[0]) for part in self.parts)

    def number(self, n, start=None, flow=None, watch=None):
        """The cheapest whole number for each of n pieces. A good `start` only saves time. The wishes are used up.

        `watch` is called every few seconds with the numbers so far, what every wish carries by now and the share of the
        disagreement that is left. A count that was stopped goes on from there if it is given the first two as `start` and `flow`.
        """
        parts, self.parts = self.parts, []
        a, b, d, up, down, carried = (np.concatenate([part.pop(0) for part in parts]) for _ in range(6))
        _inside(n, a, b)
        x = np.zeros(n, "i8") if start is None else np.array(start, "i8")
        if flow is not None:
            carried[:] = flow
        _settle(n, a, b, d, up, down, x, carried, watch)
        return x


def _inside(n, a, b):
    if len(a) and (min(a.min(), b.min()) < 0 or max(a.max(), b.max()) >= n):
        raise ValueError(f"A wish names a piece outside 0..{n - 1}.")


def _shifts(count, ga, gb, wish, weight):
    """How far each group should move so that most links between groups are met, strongest pairs of groups first."""
    key = ga.astype("i8") * count + gb
    order = np.lexsort((wish, key))
    key, wish, weight = key[order], wish[order], weight[order]
    edge = np.flatnonzero(np.r_[True, key[1:] != key[:-1], True])
    pairs = []
    for i, j in pairwise(edge):
        c = np.cumsum(weight[i:j])
        middle = int(wish[i + np.searchsorted(c, c[-1] / 2)])
        pairs.append((float(weight[i:j][wish[i:j] == middle].sum()), int(key[i] // count), int(key[i] % count), middle))
    parent, shift = list(range(count)), [0] * count  # shift: against the parent

    def root(k):
        s = 0
        while parent[k] != k:
            s += shift[k]
            k = parent[k]
        return k, s

    for _, p, q, middle in sorted(pairs, reverse=True):
        (i, s), (j, r) = root(p), root(q)
        if i != j:
            parent[j], shift[j] = i, s - middle - r
    return np.array([root(k)[1] for k in range(count)])


def number_in_parts(n, a, b, d, up, down, parts, link, threads=4, scale=20.0, watch=None, begun=None):
    """The same answer as `Wishes.number`, much sooner for millions of pieces: parts are settled first, then ever larger ones.

    `parts` holds the part of every piece, one array for each level, smallest parts first; the last level, all pieces
    together, is added. `link` marks the wishes to go by when finished parts are lined up with each other. What each wish
    carries in the end is returned as well, in steps of 1 / `scale`. `watch` is called during the last level, see `Wishes.number`.
    A count that was stopped there goes on if it is given the first two of what `watch` was told as `begun`.
    """
    a, b, d, u, v, on = _whole(a, b, d, up, down, scale)
    _inside(n, a, b)
    link = np.asarray(link)[on]
    x, flow, before = np.zeros(n, "i8"), np.zeros(len(a), "i4"), None
    levels = [np.asarray(p, "i8") for p in parts] + [np.zeros(n, "i8")]
    if begun:
        x[:], flow[:] = begun
        levels = levels[-1:]
    for part in levels:
        if before is not None:
            q = np.flatnonzero(link & (before[a] != before[b]) & (part[a] == part[b]))
            if len(q):
                wish = x[b[q]] - x[a[q]] - d[q]
                x += _shifts(int(before.max()) + 1, before[a[q]], before[b[q]], wish, u[q].astype(float) + v[q])[before]
        count = int(part.max()) + 1
        order = np.argsort(part, kind="stable")
        first = np.searchsorted(part[order], np.arange(count + 1))
        place = np.empty(n, "i4")
        place[order] = np.arange(n) - np.repeat(first[:-1], np.diff(first))
        home = np.where(part[a] == part[b], part[a], -1)
        wishes = np.argsort(home, kind="stable")
        begin = np.searchsorted(home[wishes], np.arange(count + 1))

        jobs = [(order[first[k] : first[k + 1]], wishes[begin[k] : begin[k + 1]]) for k in np.argsort(-np.diff(begin)) if begin[k] < begin[k + 1]]

        def settle(job, x=x, place=place, watch=watch if count == 1 else None):
            own, e = job
            y, carried = x[own], flow[e]
            _settle(len(own), place[a[e]], place[b[e]], d[e], u[e], v[e], y, carried, watch)
            x[own], flow[e] = y, carried

        with ThreadPoolExecutor(threads) as pool:
            list(pool.map(settle, jobs))
        before = part
    everywhere = np.zeros(len(on), "i4")
    everywhere[on] = flow
    return x, everywhere
