"""Papyrus fibres as threads: where one fibre runs over two patches of lines, both lie on the same sheet, however far apart they are.

The scroll team has made maps of the fibres of some scrolls, which say of every voxel how surely it is fibre (`presence`) and which way
that runs (`nx`, `ny`). To count the turns with them is the idea of SpiraFolia, and `_follow` traces them in its way (saksham-loonker,
MIT licence, see LICENSE-spirafolia.txt). A traced fibre can slip onto the sheet beside its own, and then it ties two turns together. So
a tie counts only where most of the fibres around it agree, as sheetwalk (musicowololo-source) does it with its links.
"""

import itertools
import json
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numba
import numpy as np

from .lines import BLOCK, UNIT, Lines, Ring, add_up
from .rays import RAYS, Finder, Rays
from .volume import Prediction, View, download, web_address

VOXEL = 38.4  # micrometres. The maps are read where their voxels come nearest to this; at half of it they are seven times as large and no more right
HIGH, LOW = 150, 50  # presence at which a fibre begins, and down to which it is followed
GAP = 2  # voxels without any fibre that it is followed across
SHORTEST, LONGEST = 10, 4000  # voxels that a fibre must be long, and up to which it is followed each way
ALIKE = 0.8  # cosine up to which a voxel beside a fibre may run another way and still belong to it
UPRIGHT = 0.7  # fibres of which more than this share of the way goes up or down are left out: they lie on the outer face of the sheet
TILE, OVER = 256, 64  # voxels along each side of the parts of a cross-section that are traced one by one, and how far each reaches into the next
AT_ONCE = 4  # parts that are traced at the same time; each needs 0.2 GB
KEEP = 128 * 2**20  # bytes of each of the three volumes kept in memory, since parts beside each other need the same ones
NEAR = 3.5  # units between a fibre and the line that it lies on
AHEAD = 32  # voxels along a fibre over which two patches are tied, 1.2 mm
MOST = 0.6  # share of the fibres from a patch to the sheets at one place that must lead to the same one of them
LEAST = 2.0  # crossings of fibres with rays that must stand behind a tie


@dataclass
class Fibres:
    """A map of the fibres in a scroll, at one size of its voxels."""

    presence: View
    nx: View
    ny: View

    @classmethod
    def open(cls, address: str, scan: Prediction, pace: float) -> "Fibres":
        """The map that a .lasagna.json file here or on the web describes, made from this scan, which has `pace` voxels in one unit."""
        remote = web_address(address)
        if remote:
            raw = download(remote)
            if raw is None:
                raise FileNotFoundError(f"There is no map of fibres at {address}.")
        else:
            with open(address, "rb") as f:
                raw = f.read()
        groups, folder = json.loads(raw).get("groups", {}), os.path.dirname(remote or address) or "."
        if missing := {"presence", "nx", "ny"} - groups.keys():
            raise ValueError(f"{address} does not describe a map of fibres: it names no {' and no '.join(sorted(missing))}.")

        def view(name):
            (store, _, level), finest = groups[name]["zarr"].rpartition("/"), int(groups[name]["scaledown"])
            volume = Prediction(f"{folder}/{store}", keep=KEEP, finest=int(level))
            depth = max(round(np.log2(VOXEL * pace / UNIT)), finest)
            level = int(level) + depth - finest
            volume.meta(level)
            return View.of(volume, level, depth, pace)

        maps = [view(name) for name in ("presence", "nx", "ny")]
        voxel = round(maps[0].size * pace)  # in voxels of the scan
        if any(abs(m * voxel - s) >= 2 * voxel for m, s in zip(maps[0].shape, scan.shape)):
            raise ValueError(f"The map of fibres {address} and the scan {scan.shape} fill different boxes. Use a map made from this scan.")
        if any((m.shape, m.chunks) != (maps[0].shape, maps[0].chunks) for m in maps):
            raise ValueError(f"The volumes of the map of fibres {address} are not cut into the same chunks.")
        return cls(*maps)

    def read(self, box) -> tuple | None:
        """The three volumes in a box of voxels, the last two only in chunks where there is any fibre; None where there is none."""
        presence, chunks, held = self.presence.read(box), self.presence.chunks, set()
        for index in itertools.product(*(range(a // n, (b - 1) // n + 1) for (a, b), n in zip(box, chunks))):
            part = tuple(slice(max(i * n - a, 0), (i + 1) * n - a) for i, n, (a, _) in zip(index, chunks, box))
            if presence[part].max(initial=0) >= LOW:
                held.add(index)
        return (presence, self.nx.read(box, held), self.ny.read(box, held)) if held else None

    @property
    def received(self) -> int:
        """Bytes downloaded so far."""
        return sum(view.volume.received for view in (self.presence, self.nx, self.ny))


@numba.njit(cache=True, nogil=True, inline="always")
def _way(nx, ny, i, j, k):
    """The direction in which the fibre in a voxel runs, z y x."""
    x, y = (nx[i, j, k] - 127.5) / 127.5, (ny[i, j, k] - 127.5) / 127.5
    z = np.sqrt(max(0.0, 1 - x * x - y * y))
    size = np.sqrt(x * x + y * y + z * z) + 1e-9
    return z / size, y / size, x / size


@numba.njit(cache=True, nogil=True)
def _seeds(presence):
    """The voxels at which a fibre may begin, those that are most surely fibre first."""
    count = np.zeros(257, np.int64)
    for v in presence.ravel():
        if v >= HIGH:
            count[256 - v] += 1
    at = np.cumsum(count)
    out = np.empty((at[-1], 3), np.int32)
    for i in range(presence.shape[0]):
        for j in range(presence.shape[1]):
            for k in range(presence.shape[2]):
                v = presence[i, j, k]
                if v >= HIGH:
                    q = at[255 - v]
                    at[255 - v] += 1
                    out[q, 0], out[q, 1], out[q, 2] = i, j, k
    return out


@numba.njit(cache=True, nogil=True)
def _follow(presence, nx, ny, seeds):
    """Follows the ridge of `presence` both ways from every seed that no earlier fibre covers: points about a voxel apart, and where each fibre begins.

    After `_trace` in SpiraFolia's foliation/fibres.py.
    """
    n0, n1, n2 = presence.shape
    seen = np.zeros(presence.shape, np.uint8)  # 1 beside a fibre, where none begins, and 2 on it, where none enters
    out, first, n = np.empty((4 * len(seeds) + 1000, 3), np.float32), [0], 0
    way, lost, long = np.empty((2, LONGEST, 3), np.float32), np.empty((2, LONGEST), np.int64), np.zeros(2, np.int64)
    for s in range(len(seeds)):
        a, b, c = seeds[s]
        if seen[a, b, c]:
            continue
        for side in range(2):
            p0, p1, p2 = float(a), float(b), float(c)
            d0, d1, d2 = _way(nx, ny, a, b, c)
            if side:
                d0, d1, d2 = -d0, -d1, -d2
            gap = k = 0
            while k < LONGEST:
                if k or side:
                    p0, p1, p2 = p0 + d0, p1 + d1, p2 + d2
                i, j, l = round(p0), round(p1), round(p2)
                if not (1 <= i < n0 - 1 and 1 <= j < n1 - 1 and 1 <= l < n2 - 1):
                    break
                total = s0 = s1 = s2 = e0 = e1 = e2 = 0.0
                for u in range(i - 1, i + 2):
                    for v in range(j - 1, j + 2):
                        for w in range(l - 1, l + 2):
                            q = float(presence[u, v, w])
                            if q < LOW:
                                continue
                            q0, q1, q2 = _way(nx, ny, u, v, w)
                            same = q0 * d0 + q1 * d1 + q2 * d2
                            if abs(same) < ALIKE:
                                continue
                            r0, r1, r2 = u - p0, v - p1, w - p2
                            along = r0 * d0 + r1 * d1 + r2 * d2
                            total += q
                            s0, s1, s2 = s0 + q * (r0 - along * d0), s1 + q * (r1 - along * d1), s2 + q * (r2 - along * d2)
                            q = q if same > 0 else -q
                            e0, e1, e2 = e0 + q * q0, e1 + q * q1, e2 + q * q2
                if total > 0:  # half the way to the middle of the fibre, and half its direction
                    gap = 0
                    p0, p1, p2 = p0 + 0.5 * s0 / total, p1 + 0.5 * s1 / total, p2 + 0.5 * s2 / total
                    size = np.sqrt(e0 * e0 + e1 * e1 + e2 * e2) + 1e-9
                    d0, d1, d2 = d0 + e0 / size, d1 + e1 / size, d2 + e2 / size
                    size = np.sqrt(d0 * d0 + d1 * d1 + d2 * d2) + 1e-9
                    d0, d1, d2 = d0 / size, d1 / size, d2 / size
                    i, j, l = round(p0), round(p1), round(p2)
                    if not (1 <= i < n0 - 1 and 1 <= j < n1 - 1 and 1 <= l < n2 - 1):
                        break
                    if k and seen[i, j, l] == 2 and presence[i, j, l] >= LOW:
                        break
                else:
                    gap += 1
                    if gap > GAP:
                        break
                way[side, k, 0], way[side, k, 1], way[side, k, 2] = p0, p1, p2
                lost[side, k] = gap
                k += 1
            while k and lost[side, k - 1]:
                k -= 1
            long[side] = k
        for side in range(2):
            for k in range(long[side]):
                i, j, l = round(way[side, k, 0]), round(way[side, k, 1]), round(way[side, k, 2])
                for u in range(i - 1, i + 2):
                    for v in range(j - 1, j + 2):
                        for w in range(l - 1, l + 2):
                            seen[u, v, w] = max(seen[u, v, w], 1)
                seen[i, j, l] = 2
        size = long[0] + long[1]
        if size < SHORTEST:
            continue
        if n + size > len(out):
            more = np.empty((2 * (n + size), 3), np.float32)
            more[:n] = out[:n]
            out = more
        for k in range(long[1]):
            out[n + k] = way[1, long[1] - 1 - k]
        for k in range(long[0]):
            out[n + long[1] + k] = way[0, k]
        n += size
        first.append(n)
    return out[:n].copy(), np.array(first)


@numba.njit(cache=True, nogil=True)
def _stretches(first, ray, r, row, start, radius, patch):
    """Every stretch of a fibre on one patch: the fibre, the patch, how often it has passed ray 0 by then, its first and last point there and the rays crossed.

    `ray`, `r` and `row` are where every point of the fibres lies, all with fractions. Where a fibre crosses a ray, it lies on the
    nearest line, if one is `NEAR`.
    """
    room = 0
    for q in range(len(first) - 1):
        for p in range(first[q], first[q + 1] - 1):
            if not np.isnan(ray[p + 1]):
                room += int(abs(ray[p + 1] - ray[p])) + 1
    out, n = np.empty((room, 6), np.int32), 0
    for q in range(len(first) - 1):
        begin, turns = n, np.floor(ray[first[q]] / RAYS)
        for p in range(first[q], first[q + 1] - 1):
            low, high = ray[p], ray[p + 1]
            if np.isnan(high):
                break
            step = 1.0 if high > low else -1.0
            at = np.ceil(low) if high > low else np.floor(low)
            while (high - at) * step > 0:
                f = (at - low) / (high - low)
                i, far, turn = round(row[p] * (1 - f) + row[p + 1] * f), r[p] * (1 - f) + r[p + 1] * f, np.floor(at / RAYS)
                cell = i * RAYS + int(at - turn * RAYS)
                at += step
                if not 0 <= i * RAYS < len(start) - 1:
                    continue
                a, b = start[cell], start[cell + 1]
                k = a + np.searchsorted(radius[a:b], far)
                line, off = -1, NEAR
                for other in (k - 1, k):
                    if a <= other < b and abs(far - radius[other]) <= off:
                        line, off = other, abs(far - radius[other])
                if line < 0 or patch[line] < 0:
                    continue
                if n > begin and out[n - 1, 1] == patch[line] and out[n - 1, 2] == turn - turns and p - out[n - 1, 4] <= AHEAD:
                    out[n - 1, 4] = p
                    out[n - 1, 5] += 1
                else:
                    out[n, 0], out[n, 1], out[n, 2], out[n, 3], out[n, 4], out[n, 5] = q, patch[line], turn - turns, p, p, 1
                    n += 1
    return out[:n].copy()


def _pairs(stretches: np.ndarray, points: np.ndarray, low, high) -> tuple:
    """The patches that a fibre runs over one after the other: both, the passages of ray 0 between them, and the rays crossed on the shorter stretch.

    Kept are only those between which the corner towards 0 lies from `low` up to `high`, so that parts which overlap find none twice.
    """
    fibre, patch, passed, begin, end, rays = stretches.T
    here, step, pairs = np.arange(len(fibre)), 1, [np.zeros((2, 0), int)]
    while len(here):
        here = here[here + step < len(fibre)]
        here = here[(fibre[here + step] == fibre[here]) & (begin[here + step] - end[here] <= AHEAD)]
        pairs.append(np.stack([here, here + step]))
        step += 1
    a, b = np.concatenate(pairs, 1)
    weight = np.minimum(rays[a], rays[b]) / np.bincount(a, minlength=1)[a]
    corner = np.minimum(points[end[a], 1:], points[begin[b], 1:])
    own = (patch[a] != patch[b]) & ((corner >= low) & (corner < high)).all(1)
    return patch[a][own], patch[b][own], (passed[b] - passed[a])[own], weight[own]


def _strongest(a, spot, weight) -> tuple[np.ndarray, np.ndarray]:
    """Whether each tie is the strongest from its patch `a` to the sheets at a spot, and which share it has of all that go there."""
    key = a * (int(spot.max(initial=0)) + 1) + spot
    order = np.lexsort((-weight, key))
    first = np.r_[True, np.diff(key[order]) > 0][: len(a)]
    of = np.cumsum(first) - 1
    best, share = np.empty(len(a), bool), np.empty(len(a))
    best[order], share[order] = first, weight[order] / np.bincount(of, weight[order])[of]
    return best, share


def agreed(a, b, weight, row, ray) -> np.ndarray:
    """Which ties between patches a and b stand: those with `LEAST` crossings that most of the fibres agree on, seen from both ends.

    The patches at one spot of 8 x 8 rows and rays, given by `row` and `ray`, are sheets that lie one behind the other. All fibres
    from a patch to them should end on the same one.
    """
    spot = row.astype(np.int64) // BLOCK * (RAYS // BLOCK) + ray // BLOCK
    (one, share), (other, back) = _strongest(a, spot[b], weight), _strongest(b, spot[a], weight)
    return one & other & (np.minimum(share, back) >= MOST) & (weight >= LEAST)


def _box(rays: Rays, lines: Lines) -> tuple[np.ndarray, np.ndarray]:
    """The lowest and the greatest z, y and x between which all lines lie, in units, with a little room."""
    z, start, ends = np.asarray(lines.heights, float), lines.start, []
    for i in np.unique(np.linspace(0, len(z) - 1, 9).astype(int)):
        cell = start[i * RAYS : (i + 1) * RAYS + 1]
        ray = np.flatnonzero(np.diff(cell))
        ends.append(rays.place(z[i], ray, lines.radius[cell[ray + 1] - 1] + 10.0))
    points = np.concatenate(ends)
    return np.r_[z[0] - 6, points.min(0)], np.r_[z[-1] + 6, points.max(0)]


def tied(fibres: Fibres, rays: Rays, ring: Ring, workers: int = 4) -> tuple:
    """The patches of a ring that fibres tie together.

    Returns the numbers of both patches, how often the way along the fibre from the first to the second passes ray 0 as the angle
    grows, and the number of rays that fibres cross on both. Every pair comes once, with the smaller number first.
    """
    view, lines, start = fibres.presence, ring.lines, ring.lines.start
    low, high = _box(rays, lines)
    finder = Finder(rays, low[0], high[0])
    low = np.maximum(np.floor(low / view.size - view.half).astype(int), 0)
    high = np.minimum(np.ceil(high / view.size - view.half).astype(int) + 1, view.shape)
    low[1:] -= low[1:] % view.chunks[1:]
    up = (lines.heights[-1] - lines.heights[0]) / (len(lines.heights) - 1)

    def trace(corner):
        box = [(int(low[0]), int(high[0])), *((c, min(c + TILE + OVER, int(n))) for c, n in zip(corner, high[1:]))]
        there = fibres.read(box)
        if there is None:
            return None
        points, first = _follow(*there, _seeds(there[0]))
        del there
        ends = points[first[1:] - 1] - points[first[:-1]]
        flat, long = np.abs(ends[:, 0]) <= UPRIGHT * np.linalg.norm(ends, axis=1), np.diff(first)
        points, first = points[np.repeat(flat, long)] + np.float32([a for a, _ in box]), np.r_[0, np.cumsum(long[flat])]
        if not flat.any():
            return None
        places = ((points + view.half) * view.size).astype(np.float32)
        ray, r = finder.find(places, first)
        stretches = _stretches(first, ray, r, (places[:, 0] - lines.heights[0]) / up, start, lines.radius, ring.patch)
        mine = np.add(corner, OVER // 2)
        return _pairs(stretches, points, np.where(np.greater(corner, low[1:]), mine, 0), mine + TILE)

    corners = itertools.product(*(range(int(a), int(b), TILE) for a, b in zip(low[1:], high[1:])))
    with ThreadPoolExecutor(min(workers, AT_ONCE)) as pool:
        found = [pairs for pairs in pool.map(trace, corners) if pairs]
    a, b, passed, weight = (np.concatenate(v) for v in zip(*found)) if found else np.zeros((4, 0), int)
    back = a > b
    a, b, passed = np.where(back, b, a).astype(np.int64), np.where(back, a, b), np.where(back, -passed, passed)
    around = 1 + int(np.abs(passed).max(initial=0))  # so that ties which pass ray 0 another number of times stay apart
    a, b, weight = add_up(a, b * 2 * around + passed + around, weight.astype(float))
    b, passed = b // (2 * around), b % (2 * around) - around
    stands = agreed(a, b, weight, ring.row, ring.col)
    return a[stands], b[stands], passed[stands], weight[stands]
