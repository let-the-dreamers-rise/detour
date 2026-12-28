"""Lines: where the rays from the core of the scroll meet the surface map, how they go on from ray to ray, and the pieces they form.

A line is one crossing of one ray with one predicted surface. There are 1,440 rays per turn, and one row of them every few
voxels of height. From the shape of the rays follows where a sheet should cross the next one. There its line is looked for, and
once more where the links around it show it. Lines that go on as each other form patches of up to 8 by 8 rays, and patches whose
common borders are sound are joined up to 32 by 32. `turns.py` then gives every patch the turn of the roll it belongs to.
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numba
import numpy as np
import scipy.ndimage as ndi
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

from .rays import KNOT, RAYS, START, Rays

UNIT = 9.362  # micrometres; the length in which lines, gaps and heights are measured, whatever the voxels of the scan are
MOST = 255  # lines kept on one ray, as many as a byte counts
SKIP = 5.0  # cost of a line that finds no partner on the next ray
STEP = 16.0  # largest distance of a line from where its sheet should cross the next ray
ROUNDS = 2  # how many times the links correct where lines are looked for
AROUND = (16, 8, 64.0)  # rows, rays and units of the parts of the roll whose links are averaged for that
ENOUGH = (20, 200)  # links of a part that are needed for that, and links from which on it counts in full
STEPS = 4  # the average is found in steps of 1 / STEPS of a unit
BLOCK = 8  # rows and rays of the smallest patches
LEAST_LINES = 4  # patches with fewer lines are left out
LEVELS = 2  # how many times four full patches side by side may become one
FULL = 0.9  # share of its rays a patch must hold, and of a common border that must be linked, before patches are joined
SOUND = 0.9  # mean trust of the links on such a border
ORDER = np.array([101, 95, 75, 45, 10])  # links are used in this order of trust, in per cent


@dataclass
class Lines:
    """Radius of every line, its distance along its ray, row by row, ray by ray and from the core outwards."""

    count: np.ndarray  # rows x rays, how many lines each ray has
    radius: np.ndarray
    heights: np.ndarray  # z of every row

    @property
    def start(self) -> np.ndarray:
        """Number of the first line of every ray, and one past the last line of all."""
        return np.r_[0, np.cumsum(self.count.ravel().astype(np.int64))]


@numba.njit(cache=True, nogil=True)
def _runs(volume, layer, corner, way, first, steps, step, least):
    """Middles of the stretches of every ray that lie inside the predicted surface, but for one that the ray begins in.

    `way` holds the points (y, x) of every ray in voxels, `KNOT` units apart.
    """
    rows, rays = way.shape[:2]
    count = np.zeros((rows, rays), np.int32)
    middle = np.zeros((rows, rays, MOST), np.float32)
    d, h, w = volume.shape
    for i in range(rows):
        inside = 0 <= layer[i] < d
        for j in range(rays):
            p, run, c = way[i, j], 0, 0
            for k in range(steps + 1):
                hit = False
                if k < steps and inside:
                    at = (first + k * step) / KNOT
                    m = int(at)
                    at -= m
                    y = int(np.floor(p[m, 0] + at * (p[m + 1, 0] - p[m, 0]) + 0.5)) - corner[0]
                    x = int(np.floor(p[m, 1] + at * (p[m + 1, 1] - p[m, 1]) + 0.5)) - corner[1]
                    hit = 0 <= y < h and 0 <= x < w and volume[layer[i], y, x] > 127
                if hit:
                    run += 1
                elif run:
                    if least <= run < k and c < MOST:
                        middle[i, j, c] = first + (k - (run + 1) / 2) * step
                        c += 1
                    run = 0
            count[i, j] = c
    return count, middle


def find_lines(view, rays: Rays, heights, r0: float = START - 4, r1: float | None = None, step=0.5, least=2, workers=2) -> Lines:
    """All lines at `heights` between two distances along the rays in the surface map seen by `view`, `workers` blocks at a time.

    Each stretch of a ray of at least `least` samples, `step` apart, that lies inside the predicted surface is one line.
    """
    heights = np.asarray(heights, float)
    rows, high, wide = len(heights), 12, 180
    blocks = [(a, b) for b in range(0, RAYS, wide) for a in range(0, rows, high)]  # sector by sector, since a whole round of a wide roll does not fit into memory
    r1 = rays.length - step if r1 is None else min(r1, rays.length - step)
    chunk, steps = np.array(view.chunks), int((r1 - r0) / step) + 1
    knots = slice(int(r0 / KNOT), int(np.ceil(r1 / KNOT)) + 1)

    def read(block):
        z = heights[block[0] : block[0] + high]
        way = rays.at(z, slice(block[1], block[1] + wide)) / view.size - view.half
        layer = np.floor(z / view.size - view.half + 0.5).astype(int)
        p = np.concatenate([way[::3, :, knots], way[-1:, :, knots]]).reshape(-1, 2)  # enough points to know which chunks are needed
        p = np.concatenate([p, (p[1:] + p[:-1]) / 2])
        box = [(int(layer.min()), int(layer.max()) + 1), *((int(np.floor(v.min())) - 3, int(v.max()) + 5) for v in p.T)]
        box = [(max(a, 0), min(b, n)) for (a, b), n in zip(box, view.shape)]
        if any(a >= b for a, b in box):
            return np.zeros(way.shape[:2], np.int32), np.zeros(0, np.float32)
        near = np.concatenate([np.unique(((p + shift) // chunk[1:]).astype(int), axis=0) for shift in 8 * np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]])])
        only = {(k, *q) for k in range(box[0][0] // chunk[0], (box[0][1] - 1) // chunk[0] + 1) for q in map(tuple, near.tolist())}
        volume = view.read(box, only)
        count, middle = _runs(volume, layer - box[0][0], np.array([box[1][0], box[2][0]]), way, float(r0), steps, float(step), least)
        return count, middle[np.arange(MOST) < count[..., None]]

    with ThreadPoolExecutor(workers) as pool:
        done = list(pool.map(read, blocks))
    count = np.zeros((rows, RAYS), np.uint8)
    for (i, j), (c, _) in zip(blocks, done):
        count[i : i + c.shape[0], j : j + wide] = c
    start = np.r_[0, np.cumsum(count.ravel().astype(np.int64))]
    radius = np.zeros(start[-1], np.float32)
    for (i, j), (c, r) in zip(blocks, done):
        at = 0
        for q, n in enumerate(c.sum(1)):
            a = start[(i + q) * RAYS + j]
            radius[a : a + n] = r[at : at + n]
            at += n
    return Lines(count, radius, heights)


@numba.njit(cache=True)
def _pair(a, b, start_a, start_b, onward, cost, back, low, high):
    """Partners on another ray of the lines that should cross it at `a`: the order is kept, and jumps, uneven jumps and lines left alone cost."""
    na, nb = len(a), len(b)
    s = 0
    for x in range(na):
        while s < nb and b[s] < a[x] - STEP:
            s += 1
        low[x] = t = s
        while t < nb and b[t] <= a[x] + STEP:
            t += 1
        high[x] = t
    best, kx, ky = 1e18, -1, -1
    for x in range(na):
        for y in range(low[x], high[x]):
            d = b[y] - a[x]
            own = 0.3 * abs(d)
            least, bx, by = own + SKIP * 0.5 * (x + y), -1, -1
            for u in range(max(0, x - 4), x):
                for v in range(max(low[u], y - 4), min(high[u], y)):
                    t = cost[u, v - low[u]] + own + 0.5 * abs(d - (b[v] - a[u])) + SKIP * 0.5 * ((x - u - 1) + (y - v - 1))
                    if t < least:
                        least, bx, by = t, u, v
            cost[x, y - low[x]] = least
            back[x, y - low[x], 0], back[x, y - low[x], 1] = bx, by
            end = least + SKIP * 0.5 * ((na - 1 - x) + (nb - 1 - y))
            if end < best:
                best, kx, ky = end, x, y
    while kx >= 0:
        onward[start_a + kx] = start_b + ky
        u = back[kx, ky - low[kx], 0]
        ky = back[kx, ky - low[kx], 1]
        kx = u


@numba.njit(parallel=True, cache=True)
def follow(radius, ahead, start, rows, rays, down, along):
    """For every line, the line it goes on as `down` rows further or `along` rays further, where it should lie at `ahead`; -1 where it has none."""
    onward = np.full(len(radius), -1, np.int32)
    for i in numba.prange(rows - down):
        cost, back = np.empty((MOST, 64)), np.empty((MOST, 64, 2), np.int32)
        low, high = np.empty(MOST, np.int64), np.empty(MOST, np.int64)
        for j in range(rays - along):
            c, d = i * rays + j, (i + down) * rays + j + along
            if start[c + 1] > start[c] and start[d + 1] > start[d]:
                a = ahead[start[c] : start[c + 1]].copy()
                for x in range(1, len(a)):  # where rays come very near to each other
                    a[x] = max(a[x], a[x - 1])
                _pair(a, radius[start[d] : start[d + 1]], start[c], start[d], onward, cost, back, low, high)
    return onward


@numba.njit(parallel=True, cache=True)
def before(onward):
    """The other way round: the line that goes on as this one, or -1."""
    b = np.full(len(onward), -1, np.int32)
    for c in numba.prange(len(onward)):
        if onward[c] >= 0:
            b[onward[c]] = c
    return b


@numba.njit(parallel=True, cache=True)
def trust(radius, beside, above, right, up, left, below):
    """How far a link can be trusted, in per cent: it closes the loops with its neighbours on both sides and ends where it should."""
    n = len(radius)
    across, along = np.zeros(n, np.uint8), np.zeros(n, np.uint8)
    for c in numba.prange(n):
        for way in range(2):
            if way == 0:
                on, one, other, previous, ahead = right, up, below, left, beside
            else:
                on, one, other, previous, ahead = up, right, left, below, above
            d = on[c]
            if d < 0:
                continue
            loops = 0
            for q in range(2):
                side = one if q == 0 else other
                a, b = side[c], side[d]
                if a >= 0 and b >= 0 and on[a] >= 0:
                    loops += 1 if on[a] == b else -2
            jump, bend = radius[d] - ahead[c], 0.0
            if previous[c] >= 0:
                bend = max(bend, abs(jump - (radius[c] - ahead[previous[c]])))
            if on[d] >= 0:
                bend = max(bend, abs((radius[on[d]] - ahead[d]) - jump))
            v = 100.0 if loops == 2 else 80.0 if loops == 1 else 50.0 if loops == 0 else 15.0
            v *= min(1.0, 3.0 / max(bend, 3.0)) * min(1.0, 5.0 / max(abs(jump), 5.0))
            if way == 0:
                across[c] = max(1, int(v))
            else:
                along[c] = max(1, int(v))
    return across, along


@numba.njit(parallel=True, cache=True)
def _misses(radius, beside, above, right, up, start, rows, rays, deep):
    """How far from where it should be the middle one of the links ends in every part of the roll, for both ways, and how many links there are.

    Only links that close a loop of four lines count.
    """
    high, wide = AROUND[0], AROUND[1]
    blocks, columns = -(-rows // high), -(-rays // wide)
    middle, count = np.zeros((2, blocks, columns, deep), np.float32), np.zeros((2, blocks, columns, deep), np.int32)
    for b in numba.prange(blocks):
        seen = np.zeros((2, columns, deep, 2 * STEPS * int(STEP) + 1), np.int32)
        for i in range(b * high, min((b + 1) * high, rows)):
            for j in range(rays):
                for c in range(start[i * rays + j], start[i * rays + j + 1]):
                    r, u = right[c], up[c]
                    if r < 0 or u < 0 or up[r] < 0 or up[r] != right[u]:
                        continue
                    for way in range(2):
                        miss = radius[r] - beside[c] if way == 0 else radius[u] - above[c]
                        e = int(np.floor((miss + STEP) * STEPS + 0.5))
                        if 0 <= e < seen.shape[3]:
                            seen[way, j // wide, min(int(radius[c] / AROUND[2]), deep - 1), e] += 1
        for way in range(2):
            for j in range(columns):
                for d in range(deep):
                    n = seen[way, j, d].sum()
                    count[way, b, j, d] = n
                    e = below = 0
                    while below + seen[way, j, d, e] < (n + 1) // 2:
                        below += seen[way, j, d, e]
                        e += 1
                    middle[way, b, j, d] = e / STEPS - STEP
    return middle, count


@numba.njit(parallel=True, cache=True)
def _move(ahead, radius, start, rows, rays, by):
    """Moves every place by what the table `by` holds for its part of the roll, evenly from the middle of one part to the next."""
    blocks, columns, deep = by.shape
    for i in numba.prange(rows):
        x = (i + 0.5) / AROUND[0] - 0.5
        for j in range(rays):
            y = (j + 0.5) / AROUND[1] - 0.5
            for c in range(start[i * rays + j], start[i * rays + j + 1]):
                z = radius[c] / AROUND[2] - 0.5
                a, b, d = int(np.floor(x)), int(np.floor(y)), int(np.floor(z))
                for p in range(2):
                    for q in range(2):
                        for r in range(2):
                            share = (x - a if p else a + 1 - x) * (y - b if q else b + 1 - y) * (z - d if r else d + 1 - z)
                            if share > 0:
                                ahead[c] += share * by[min(max(a + p, 0), blocks - 1), (b + q) % columns, min(max(d + r, 0), deep - 1)]


def _learn(radius, beside, above, start, rows, rays):
    """Moves, in place, where lines are looked for on the next ray and on the next row to where the links around them end.

    The sheets need not run squarely to the rays everywhere. Most links are right in any case, and their middle shows the way to the others.
    """

    def smooth(v):
        return ndi.gaussian_filter(v, (0.5, 1, 1), mode=("nearest", "wrap", "nearest"))

    for _ in range(ROUNDS if len(radius) else 0):
        right, up = follow(radius, beside, start, rows, rays, 0, 1), follow(radius, above, start, rows, rays, 1, 0)
        middle, count = _misses(radius, beside, above, right, up, start, rows, rays, int(radius.max() / AROUND[2]) + 1)
        weight = np.where(count >= ENOUGH[0], np.minimum(count, ENOUGH[1]), 0).astype(float)
        for way, ahead in enumerate((beside, above)):
            total = smooth(weight[way])
            by = np.where(total > 1e-3, smooth(middle[way] * weight[way]) / np.maximum(total, 1e-3), 0)
            _move(ahead, radius, start, rows, rays, by.astype(np.float32))


def expected(lines: Lines, drawn: Rays) -> np.ndarray:
    """Where the sheet of every line should cross the next ray, and the same ray on the next row: as the rays say and the links confirm."""
    ahead = drawn.ahead(lines.heights, lines.start, lines.radius)
    _learn(lines.radius, *ahead, lines.start, *lines.count.shape)
    return ahead


def _links(radius, beside, above, start, rows, rays):
    """The line on the next ray and the one on the next row that every line goes on as, -1 where it has none, and how far each link can be trusted."""
    right, up = follow(radius, beside, start, rows, rays, 0, 1), follow(radius, above, start, rows, rays, 1, 0)
    return right, up, *trust(radius, beside, above, right, up, before(right), before(up))


@numba.njit(cache=True)
def _patches(start, rows, rays, right, up, across, along, order):
    """Joins linked lines inside every block, most trusted links first; two groups join only if they share no ray."""
    n = start[-1]
    parent, held = np.arange(n).astype(np.int32), np.zeros(n, np.uint64)
    for i in range(rows):
        for j in range(rays):
            for c in range(start[i * rays + j], start[i * rays + j + 1]):
                held[c] = np.uint64(1) << np.uint64((i % BLOCK) * BLOCK + j % BLOCK)
    for q in range(len(order) - 1):
        high, low = order[q], order[q + 1]
        for i in range(rows):
            for j in range(rays):
                for c in range(start[i * rays + j], start[i * rays + j + 1]):
                    for way in range(2):
                        if way == 0:
                            if (j + 1) % BLOCK == 0 or right[c] < 0 or not (low <= across[c] < high):
                                continue
                            y = right[c]
                        else:
                            if (i + 1) % BLOCK == 0 or up[c] < 0 or not (low <= along[c] < high):
                                continue
                            y = up[c]
                        x = c
                        while parent[x] != x:
                            parent[x] = parent[parent[x]]
                            x = parent[x]
                        while parent[y] != y:
                            parent[y] = parent[parent[y]]
                            y = parent[y]
                        if x != y and (held[x] & held[y]) == 0:
                            parent[y] = x
                            held[x] |= held[y]
    k, number = 0, np.empty(n, np.int32)
    for c in range(n):
        x = c
        while parent[x] != x:
            x = parent[x]
        parent[c] = x
        if x == c:
            number[c] = k
            k += 1
    for c in range(n):
        if parent[c] != c:
            number[c] = -1 - parent[c]
    for c in range(n):
        if number[c] < 0:
            number[c] = number[-1 - number[c]]
    return number, k


def add_up(a, b, *values):
    """Every pair (a, b) once, in order, with the sums of the values given for it."""
    if not len(a):
        return a.astype(np.int64), b.astype(np.int64), *values
    n = max(int(a.max()), int(b.max())) + 1
    key = a.astype(np.int64) * n + b
    order = np.argsort(key, kind="stable")
    key = key[order]
    first = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
    return key[first] // n, key[first] % n, *[np.add.reduceat(v[order], first) for v in values]


def _join_full(size, row, col, a, b, weight, number):
    """Makes one patch of four full ones side by side whose common borders are all sound, `LEVELS` times over."""
    new, full = np.arange(len(size)), size >= FULL * BLOCK * BLOCK
    row, col = row.copy(), col.copy()
    for level in range(LEVELS):
        x, y = new[a], new[b]
        q = (x != y) & full[x] & full[y]
        q &= (row[x] >> 1 == row[y] >> 1) & (col[x] >> 1 == col[y] >> 1)
        if not q.any():
            break
        x, y, w, c = add_up(np.minimum(x, y)[q], np.maximum(x, y)[q], weight[q], number[q])
        q = (c >= FULL * BLOCK * 2**level) & (w >= SOUND * c)
        x, y, n = x[q], y[q], len(full)
        group = connected_components(sp.coo_matrix((np.ones(len(x)), (x, y)), (n, n)), directed=False)[1]
        met = np.unique(np.r_[x, y])
        members, borders = np.bincount(group[met], minlength=n), np.bincount(group[x], minlength=n)
        corner = np.unique(np.c_[group[met], (row[met] & 1) * 2 + (col[met] & 1)], axis=0)
        corners = np.bincount(corner[:, 0], minlength=n)
        whole = (members == 4) & (corners == 4) & (borders == 4)
        t = met[whole[group[met]]]
        t = t[np.argsort(group[t], kind="stable")].reshape(-1, 4)
        to = np.arange(n)
        to[t] = t[:, :1]
        grown = np.zeros(n, bool)
        grown[t[:, 0]] = True
        kept, again = np.unique(to, return_inverse=True)
        full, row, col, new = grown[kept], row[kept] >> 1, col[kept] >> 1, again[new]
    return new, int(new.max()) + 1 if len(new) else 0


def _between(ids, onward, weight):
    """Links between patches: the pairs, their summed trust (a sound link counts 1) and their number."""
    q = np.flatnonzero(onward >= 0)
    a, b = ids[q], ids[onward[q]]
    e = (a != b) & (a >= 0) & (b >= 0)
    a, b = a[e], b[e]
    return add_up(np.minimum(a, b), np.maximum(a, b), weight[q[e]] / 100.0, np.ones(int(e.sum())))


def _small_table(radius, start, cells):
    """The lines of some rays as a table of their own, with their numbers in the big one."""
    pick = np.concatenate([np.arange(start[c], start[c + 1]) for c in cells]) if len(cells) else np.zeros(0, np.int64)
    count = start[np.asarray(cells) + 1] - start[np.asarray(cells)]
    return np.r_[0, np.cumsum(count)], radius[pick], pick


def _seam(lines: Lines, patch, beside, above):
    """Links from the last ray to ray 0, from where the lines should lie on the next ray and row."""
    rows, rays = lines.count.shape
    cells = (np.arange(rows)[:, None] * rays + np.array([rays - 2, rays - 1, 0, 1])).ravel()
    start, r, pick = _small_table(lines.radius, lines.start, cells)
    on, _, weight, _ = _links(r, beside[pick], above[pick], start, rows, 4)
    col = np.repeat(np.arange(rows * 4), np.diff(start)) % 4
    q = np.flatnonzero((col == 1) & (on >= 0))
    a, b = patch[pick[q]], patch[pick[on[q]]]
    e = (a >= 0) & (b >= 0)
    return add_up(a[e], b[e], weight[q[e]] / 100.0)


@dataclass
class Ring:
    """The patches of all lines of some rows and one whole turn of rays, and what links them."""

    lines: Lines
    patch: np.ndarray  # the patch of every line, -1 where it is too small to use
    patches: int
    row: np.ndarray  # one row and one ray that each patch lies on
    col: np.ndarray
    links: tuple  # patches that go on as each other on the same turn, and the summed trust of the links between them
    seam: tuple  # the same for patches at the last ray and those at ray 0 that they go on as, one turn further in or out

    @classmethod
    def of(cls, lines: Lines, drawn: Rays) -> "Ring":
        r, start = lines.radius, lines.start
        rows, rays = lines.count.shape
        beside, above = expected(lines, drawn)
        right, up, across, along = _links(r, beside, above, start, rows, rays)
        small, k = _patches(start, rows, rays, right, up, across, along, ORDER)
        size = np.bincount(small, minlength=k)
        first = np.empty(k, np.int64)
        u, i = np.unique(small, return_index=True)
        first[u] = i
        cell = np.searchsorted(start, first, side="right") - 1
        joined = [np.concatenate(v) for v in zip(_between(small, right, across), _between(small, up, along))]
        a, b, w, c = add_up(*joined)
        new, patches = _join_full(size, cell // rays // BLOCK, (cell % rays) // BLOCK, a, b, w, c)
        patch = np.where(size[small] >= LEAST_LINES, new[small], -1).astype(np.int32)
        joined = [np.concatenate(v) for v in zip(_between(patch, right, across), _between(patch, up, along))]
        links = add_up(*joined)[:3]
        del right, up, across, along
        row, col = np.zeros(patches, np.int32), np.zeros(patches, np.int32)
        used = np.flatnonzero(patch >= 0)
        cell = np.repeat(np.arange(rows * rays), lines.count.ravel())[used]
        row[patch[used]], col[patch[used]] = cell // rays, cell % rays
        return cls(lines, patch, patches, row, col, links, _seam(lines, patch, beside, above))

    def spans(self):
        """First ray and width of the block of rays that every patch fills or lies in."""
        size = np.bincount(self.patch[self.patch >= 0], minlength=self.patches)
        level = np.ceil(np.log2(np.maximum(size, 1) / BLOCK**2) / 2).clip(0, LEVELS).astype(int)  # a patch of one block holds no more lines
        wide = BLOCK << level
        return self.col // wide * wide, wide

    def order(self):
        """Lines that follow each other outwards on a ray and lie in different patches: the numbers of both."""
        used = np.flatnonzero(self.patch >= 0)
        cell = np.repeat(np.arange(self.lines.count.size, dtype=np.int32), self.lines.count.ravel())[used]
        q = np.flatnonzero((cell[1:] == cell[:-1]) & (self.patch[used[1:]] != self.patch[used[:-1]]))
        return used[q], used[q + 1]


def across_border(lower: Ring, upper: Ring, drawn: Rays):
    """Links between the last row of one ring and the first row of the ring on top of it: patches of both, and their trust."""
    rows, rays = lower.lines.count.shape
    _, r1, p1 = _small_table(lower.lines.radius, lower.lines.start, np.arange((rows - 2) * rays, rows * rays))
    _, r2, p2 = _small_table(upper.lines.radius, upper.lines.start, np.arange(2 * rays))
    r = np.r_[r1, r2]
    both = Lines(np.concatenate([lower.lines.count[-2:], upper.lines.count[:2]]), r, np.r_[lower.lines.heights[-2:], upper.lines.heights[:2]])
    _, on, _, weight = _links(r, *expected(both, drawn), both.start, 4, rays)
    row = np.repeat(np.arange(4 * rays), both.count.ravel()) // rays
    q = np.flatnonzero((row == 1) & (on >= 0))
    a, b = lower.patch[p1[q]], upper.patch[p2[on[q] - len(r1)]]
    e = (a >= 0) & (b >= 0)
    return add_up(a[e], b[e], weight[q[e]] / 100.0)
