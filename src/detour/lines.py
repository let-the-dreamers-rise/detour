"""Lines: where the rays from the scroll's axis meet the surface map, how they go on from ray to ray, and the pieces they form.

A line is one crossing of one ray with one predicted surface. Rays stand at 1,440 angles per turn, one row every few voxels
of height. Lines that go on as each other form patches of up to 8 by 8 rays, and patches whose common borders are sound are
joined up to 32 by 32. `turns.py` then gives every patch the turn of the roll it belongs to.
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numba
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

from .axis import Axis

UNIT = 9.362  # micrometres; the length in which lines, gaps and heights are measured, whatever the voxels of the scan are
RAYS = 1440  # rays per turn
MOST = 256  # lines kept on one ray
SKIP = 5.0  # cost of a line that finds no partner on the next ray
STEP = 16.0  # largest change of radius from one ray to the next
BLOCK = 8  # rows and rays of the smallest patches
LEAST_LINES = 4  # patches with fewer lines are left out
LEVELS = 2  # how many times four full patches side by side may become one
FULL = 0.9  # share of its rays a patch must hold, and of a common border that must be linked, before patches are joined
SOUND = 0.9  # mean trust of the links on such a border
ORDER = np.array([101, 95, 75, 45, 10])  # links are used in this order of trust, in per cent


@dataclass
class Lines:
    """Radius of every line, row by row, ray by ray and from the axis outwards."""

    count: np.ndarray  # rows x rays, how many lines each ray has
    radius: np.ndarray
    heights: np.ndarray  # z of every row

    @property
    def start(self) -> np.ndarray:
        """Number of the first line of every ray, and one past the last line of all."""
        return np.r_[0, np.cumsum(self.count.ravel().astype(np.int64))]


@numba.njit(cache=True, nogil=True)
def _runs(volume, corner, course, first, steps, step, least):
    """Middles of the stretches of every ray that lie inside the predicted surface; course: z, y and x by powers of the radius."""
    rows, rays = course.shape[:2]
    count = np.zeros((rows, rays), np.int32)
    middle = np.zeros((rows, rays, MOST), np.float32)
    d, h, w = volume.shape
    for i in range(rows):
        for j in range(rays):
            p, run, c = course[i, j], 0, 0
            for k in range(steps + 1):
                hit = False
                if k < steps:
                    r = first + k * step
                    z = int(np.floor(p[0, 0] + r * (p[0, 1] + r * p[0, 2]) + 0.5)) - corner[0]
                    y = int(np.floor(p[1, 0] + r * (p[1, 1] + r * p[1, 2]) + 0.5)) - corner[1]
                    x = int(np.floor(p[2, 0] + r * (p[2, 1] + r * p[2, 2]) + 0.5)) - corner[2]
                    hit = 0 <= z < d and 0 <= y < h and 0 <= x < w and volume[z, y, x] > 127
                if hit:
                    run += 1
                elif run:
                    if run >= least and c < MOST:
                        middle[i, j, c] = first + (k - (run + 1) / 2) * step
                        c += 1
                    run = 0
            count[i, j] = c
    return count, middle


def courses(axis: Axis, heights, rays, size: float = 1.0, half: float = 0.0, warp=None) -> np.ndarray:
    """The way of every ray through the map in its voxels: rows x rays x (z, y, x) x powers 0, 1 and 2 of the radius.

    `size` and `half` are those of the map's `View`. `warp` takes points (z, y, x) of the space of the axis to that of a map
    made from another scan; it may bend, but no more than a parabola along a ray.
    """
    heights = np.asarray(heights, float)
    centre = axis.at(heights)
    angle = np.asarray(rays) / RAYS * 2 * np.pi
    reach = 1250.0
    radius = np.array([0.0, reach, 2 * reach])
    x = centre[:, 0, None, None] + np.cos(angle)[None, :, None] * radius
    y = centre[:, 1, None, None] + np.sin(angle)[None, :, None] * radius
    p = np.stack([np.broadcast_to(heights[:, None, None], x.shape), y, x], -1)
    if warp is not None:
        p = np.asarray(warp(p.reshape(-1, 3))).reshape(p.shape)
    p = p / size - half
    a, b, c = p[:, :, 0], p[:, :, 1], p[:, :, 2]
    bend = (c - 2 * b + a) / (2 * reach * reach)
    return np.stack([a, (b - a) / reach - bend * reach, bend], -1)


def find_lines(view, axis: Axis, heights, r0=60.0, r1=2500.0, step=0.5, least=2, warp=None, workers=2) -> Lines:
    """All lines at `heights` between two radii in the surface map seen by `view`, `workers` blocks at a time.

    Each stretch of a ray of at least `least` samples, `step` apart, that lies inside the predicted surface is one line.
    """
    heights = np.asarray(heights)
    rows, high, wide = len(heights), 12, 180
    blocks = [(a, b) for b in range(0, RAYS, wide) for a in range(0, rows, high)]
    chunk, steps = np.array(view.chunks), int((r1 - r0) / step) + 1

    def read(block):
        course = courses(axis, heights[block[0] : block[0] + high], np.arange(block[1], block[1] + wide), view.size, view.half, warp)
        r = np.r_[np.arange(r0, r1, 24.0), r1]
        rim = np.concatenate([course[::3, ::4], course[-1:, ::4]])  # enough rays to know which chunks are needed
        p = np.stack([rim[:, :, d, 0, None] + r * (rim[:, :, d, 1, None] + r * rim[:, :, d, 2, None]) for d in range(3)])
        box = [(max(int(v.min()) - 3, 0), min(int(v.max()) + 5, n)) for v, n in zip(p, view.shape)]
        if any(a >= b for a, b in box):
            return np.zeros(course.shape[:2], np.int32), np.zeros(0, np.float32)
        only = set()
        for shift in np.ndindex(3, 3, 3):
            near = np.stack([((v + 8 * (e - 1)) // c).astype(int).ravel() for v, e, c in zip(p, shift, chunk)], 1)
            only |= set(map(tuple, np.unique(near, axis=0)))
        volume = view.read(box, only)
        count, middle = _runs(volume, np.array([b[0] for b in box]), course, float(r0), steps, float(step), least)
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
    """Partners of the lines of one ray on another: the order is kept, and jumps, uneven jumps and lines left alone cost."""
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
def follow(radius, start, rows, rays, down, along):
    """For every line, the line it goes on as `down` rows further or `along` rays further; -1 where it has none."""
    onward = np.full(len(radius), -1, np.int32)
    for i in numba.prange(rows - down):
        cost, back = np.empty((MOST, 64)), np.empty((MOST, 64, 2), np.int32)
        low, high = np.empty(MOST, np.int64), np.empty(MOST, np.int64)
        for j in range(rays - along):
            c, d = i * rays + j, (i + down) * rays + j + along
            if start[c + 1] > start[c] and start[d + 1] > start[d]:
                a, b = radius[start[c] : start[c + 1]], radius[start[d] : start[d + 1]]
                _pair(a, b, start[c], start[d], onward, cost, back, low, high)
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
def trust(radius, right, up, left, below):
    """How far a link can be trusted, in per cent: it closes the loops with its neighbours on both sides and does not jump."""
    n = len(radius)
    across, along = np.zeros(n, np.uint8), np.zeros(n, np.uint8)
    for c in numba.prange(n):
        for way in range(2):
            if way == 0:
                on, one, other, previous = right, up, below, left
            else:
                on, one, other, previous = up, right, left, below
            d = on[c]
            if d < 0:
                continue
            loops = 0
            for q in range(2):
                side = one if q == 0 else other
                a, b = side[c], side[d]
                if a >= 0 and b >= 0 and on[a] >= 0:
                    loops += 1 if on[a] == b else -2
            jump, bend = abs(radius[d] - radius[c]), 0.0
            if previous[c] >= 0:
                bend = max(bend, abs((radius[d] - radius[c]) - (radius[c] - radius[previous[c]])))
            if on[d] >= 0:
                bend = max(bend, abs((radius[on[d]] - radius[d]) - (radius[d] - radius[c])))
            v = 100.0 if loops == 2 else 80.0 if loops == 1 else 50.0 if loops == 0 else 15.0
            v *= min(1.0, 3.0 / max(bend, 3.0)) * min(1.0, 5.0 / max(jump, 5.0))
            if way == 0:
                across[c] = max(1, int(v))
            else:
                along[c] = max(1, int(v))
    return across, along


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


def _checked(radius, start, rows, rays, down, along):
    """Links of a small table with their trust, one way only."""
    right, up = follow(radius, start, rows, rays, 0, 1), follow(radius, start, rows, rays, 1, 0)
    across, upward = trust(radius, right, up, before(right), before(up))
    return (up, upward) if down else (right, across)


def _seam(lines: Lines, patch):
    """Links from the last ray to ray 0."""
    rows, rays = lines.count.shape
    cells = (np.arange(rows)[:, None] * rays + np.array([rays - 2, rays - 1, 0, 1])).ravel()
    start, r, pick = _small_table(lines.radius, lines.start, cells)
    on, weight = _checked(r, start, rows, 4, 0, 1)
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
    def of(cls, lines: Lines) -> "Ring":
        r, start = lines.radius, lines.start
        rows, rays = lines.count.shape
        right, up = follow(r, start, rows, rays, 0, 1), follow(r, start, rows, rays, 1, 0)
        across, along = trust(r, right, up, before(right), before(up))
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
        return cls(lines, patch, patches, row, col, links, _seam(lines, patch))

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


def across_border(lower: Ring, upper: Ring):
    """Links between the last row of one ring and the first row of the ring on top of it: patches of both, and their trust."""
    rays = lower.lines.count.shape[1]
    rows = lower.lines.count.shape[0]
    s1, r1, p1 = _small_table(lower.lines.radius, lower.lines.start, np.arange((rows - 2) * rays, rows * rays))
    s2, r2, p2 = _small_table(upper.lines.radius, upper.lines.start, np.arange(2 * rays))
    start = np.r_[s1, s1[-1] + s2[1:]]
    on, weight = _checked(np.r_[r1, r2], start, 4, rays, 1, 0)
    row = np.repeat(np.arange(4 * rays), np.diff(start)) // rays
    q = np.flatnonzero((row == 1) & (on >= 0))
    a, b = lower.patch[p1[q]], upper.patch[p2[on[q] - len(r1)]]
    e = (a >= 0) & (b >= 0)
    return add_up(a[e], b[e], weight[q[e]] / 100.0)
