"""Traces sheets: rays from an axis, crossings with the predicted surface, a contest between sheets, and a self-check."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import pairwise
from multiprocessing import get_context

import numba
import numpy as np
import scipy.sparse as sp
from scipy.interpolate import LinearNDInterpolator
from scipy.ndimage import (
    distance_transform_cdt,
    distance_transform_edt,
    generate_binary_structure,
    grey_dilation,
    label,
)

from .axis import Axis, fit_axis
from .links import build_links, link_risk

RAYS = 1440  # rays per turn
Z_STEP = 8  # voxels between rows
MIN_RADIUS = 300  # no crossings are read closer to the axis than this
REACH = 14.0  # largest path cost followed from a start
STEP = 0.01  # width of the cost queues in the path search; it changes the speed only
MARGIN = -0.10978219679849657  # a point is kept when its own sheet beats every other by this much
SAME = 4.0  # crossings of one ray this close, in voxels, belong to one sheet
PROBES = 12  # points of a trace that are traced again to check it
POINT_SUPPORT = 0.7  # share of the probes that must find a point again
TRACE_SUPPORT = 0.75  # mean support below which the whole trace is refused
AGREEMENT = 0.9  # share of the overlap on which a new window must match the sheet so far
SPIKE = 10.0  # a point this far off the median of its 7 by 7 neighbours is dropped, in voxels
NECK = 1  # a sheet is cut where it hangs together by no more than twice this many grid cells
LEAST_PART = 65_000.0  # smaller parts that are cut off are dropped, in square voxels
LEAST_SHARED = 200  # rays that two sheets must share before the layers between them say anything
WINDOW = (512.0, 1024.0)  # height and width of one window, in voxels


@dataclass
class Sheet:
    """One traced sheet on a (z, ray) grid. `radius` and `score` are NaN where nothing was kept."""

    seed: np.ndarray  # x y z of the crossing the trace started from
    radius: np.ndarray
    score: np.ndarray
    points: np.ndarray  # rows x cols x (x, y, z), NaN where nothing was kept
    bridged: np.ndarray  # True where the point was interpolated across a hole
    directions: np.ndarray  # rows x cols x (x, y, z), the unit vector along each ray, away from the axis
    support: float = 1.0  # share of the self-check that agreed, over the first window
    refused: bool = False  # the self-check failed, so nothing was kept
    windows: int = 1  # windows the sheet was grown through

    @property
    def area(self) -> float:
        """Area of the quads whose four corners are kept, in square voxels."""
        p = self.points
        u, v = p[1:, :-1] - p[:-1, :-1], p[:-1, 1:] - p[:-1, :-1]
        s, t = p[1:, :-1] - p[1:, 1:], p[:-1, 1:] - p[1:, 1:]
        a = np.linalg.norm(np.cross(u, v), axis=-1) / 2 + np.linalg.norm(np.cross(s, t), axis=-1) / 2
        return float(np.nansum(a))


_shared = {}  # what a worker process traces with


def _start_worker(crossings, options):
    _shared.update(crossings=crossings, options=options)


def _trace_one(node):
    return _shared["crossings"].sheet(node, bridge=0, **_shared["options"])


def _parts(kept) -> list[np.ndarray]:
    """The parts of a sheet that hang together by more than a neck, as masks, the largest first."""
    part, count = label(distance_transform_cdt(np.pad(kept, 1), "chessboard")[1:-1, 1:-1] > NECK)
    beside = generate_binary_structure(2, 1)
    while (new := np.where(kept & (part == 0), grey_dilation(part, footprint=beside), 0)).any():
        part += new
    rest, more = label(kept & (part == 0))
    part += np.where(rest > 0, rest + count, 0)
    size = np.bincount(part.ravel(), minlength=count + more + 1)[1:]
    return [part == k + 1 for k in np.argsort(-size, kind="stable")] or [kept]


def _local_median(a, reach: int):
    """Median of the values present within `reach` cells of each cell."""
    padded = np.pad(a, reach, constant_values=np.nan)
    size = 2 * reach + 1
    near = np.sort(np.lib.stride_tricks.sliding_window_view(padded, (size, size)).reshape(a.shape + (-1,)), axis=-1)
    middle = np.maximum(np.isfinite(near).sum(-1) - 1, 0) // 2
    return np.take_along_axis(near, middle[..., None], -1)[..., 0]


class Crossings:
    """Every place where a ray enters and leaves the predicted surface inside `box`, and the links between them."""

    def __init__(self, prediction, box, axis: Axis | None = None):
        self.box = box = tuple((max(a, 0), min(b, n)) for (a, b), n in zip(box, prediction.shape))
        if any(b <= a for a, b in box):
            raise ValueError(f"The box {box} lies outside the prediction, whose shape is {prediction.shape}.")
        (z0, z1), (y0, y1), (x0, x1) = box
        half = tuple((a // 2, b // 2 + 1) for a, b in box)
        mask = prediction.read(1, half)
        self.axis_error = None
        if axis is None:
            axis, self.axis_error = fit_axis(mask, box)
        self.axis = axis
        self.zs = np.arange(z0, z1, Z_STEP)
        self.centre = axis.at(self.zs)
        edge = np.array([(x, y) for x in np.linspace(x0, x1, 30) for y in np.linspace(y0, y1, 30)]) - self.centre.mean(0)
        middle = np.arctan2(edge[:, 1].mean(), edge[:, 0].mean())
        turn = (np.arctan2(edge[:, 1], edge[:, 0]) - middle + np.pi) % (2 * np.pi) - np.pi
        radius = np.hypot(*edge.T)
        js = np.arange(
            int(np.floor((middle + turn.min()) / (2 * np.pi) * RAYS)),
            int(np.ceil((middle + turn.max()) / (2 * np.pi) * RAYS)) + 1,
        )
        self.angle = js / RAYS * 2 * np.pi
        r = np.arange(max(MIN_RADIUS, radius.min() - 20), radius.max() + 20)
        rs, thick, count = [], [], []
        for i, z in enumerate(self.zs):
            x = self.centre[i, 0] + np.cos(self.angle)[:, None] * r
            y = self.centre[i, 1] + np.sin(self.angle)[:, None] * r
            inside = (y >= y0) & (y < y1) & (x >= x0) & (x < x1)
            hit = np.zeros(x.shape, bool)
            row = (y[inside] / 2).round().astype(int) - half[1][0]
            col = (x[inside] / 2).round().astype(int) - half[2][0]
            hit[inside] = mask[z // 2 - half[0][0], row, col] > 0
            e = np.diff(np.pad(hit, ((0, 0), (1, 1))).astype("i1"), axis=1)
            ray, start = np.nonzero(e == 1)
            stop = np.nonzero(e == -1)[1]
            rs.append((start + stop - 1) / 2 + r[0])
            thick.append(stop - start)
            count.append(np.bincount(ray, minlength=len(js)))
        self.r = np.concatenate(rs).astype("f8")
        self.rows, self.cols = len(self.zs), len(js)
        off = np.r_[0, np.cumsum(np.concatenate(count))]
        if not len(self.r):
            raise ValueError(f"No predicted surface in the box {box}.")
        self.cell = np.repeat(np.arange(self.rows * self.cols), np.diff(off))
        self.points = self.position(self.cell // self.cols, self.cell % self.cols, self.r)
        a, b, self.features = build_links(self.r, np.concatenate(thick).astype("f8"), off, self.rows, self.cols)
        cost = -np.log1p(-np.minimum(link_risk(self.features), 0.95)) + 1e-6
        self.graph = sp.csr_matrix((cost, (a, b)), (len(self.r),) * 2)

    def position(self, i, j, r):
        return np.c_[self.centre[i, 0] + np.cos(self.angle[j]) * r, self.centre[i, 1] + np.sin(self.angle[j]) * r, self.zs[i]]

    def nearest(self, seed, tolerance: float = 12.0) -> int:
        d = np.linalg.norm(self.points - np.asarray(seed, float), axis=1)
        k = int(np.argmin(d))
        if d[k] > tolerance:
            raise ValueError(
                f"No predicted surface within {tolerance:g} voxels of the seed {tuple(seed)}; the nearest is {d[k]:.0f} away. "
                "Seeds are x y z in voxels of the prediction, not of the full-resolution scan."
            )
        return k

    def column(self, node: int):
        return np.flatnonzero(self.cell == self.cell[node])

    def sheet(self, node: int, margin: float = MARGIN, bridge: int = 3, check: bool = True, grow: bool = True, keep_refused: bool = False) -> Sheet:
        """The sheet through `node`: one window around it, then window after window for as long as each one agrees."""
        width = max(int(WINDOW[1] / (self.r[node] * 2 * np.pi / RAYS)), 8)
        size = (int(WINDOW[0] / Z_STEP), width)
        i, j = divmod(int(self.cell[node]), self.cols)
        first = [int(np.clip(c - n // 2, 0, max(t - n, 0))) for c, n, t in zip((i, j), size, (self.rows, self.cols))]
        k, s, support = Window(self, first, size).checked(node, margin, check)
        refused = check and support < TRACE_SUPPORT
        if refused and not keep_refused:
            k, s = k[:0], s[:0]
        chosen, score = np.full(self.rows * self.cols, -1), np.full(self.rows * self.cols, np.nan)
        chosen[self.cell[k]], score[self.cell[k]] = k, s
        done = 1
        if grow and not refused:
            done += self._grow(chosen, score, first, size, margin, check)
        return self._finish(node, chosen, score, bridge, support=float(support), refused=bool(refused), windows=done)

    def _grow(self, chosen, score, first, size, margin, check) -> int:
        """Extend a trace into neighbouring half-overlapping windows; returns how many were accepted."""
        step = [max(n // 2, 1) for n in size]
        queue, tried, accepted = [(0, 0)], {(0, 0)}, 0
        while queue:
            at = queue.pop(0)
            for di, dj in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                key = (at[0] + di, at[1] + dj)
                corner = [f + k * t for f, k, t in zip(first, key, step)]
                outside = any(c + n <= t or c >= m for c, n, t, m in zip(corner, size, (0, 0), (self.rows, self.cols)))
                if key in tried or outside:
                    continue
                known = chosen.reshape(self.rows, self.cols)[tuple(slice(max(c, 0), max(c + n, 0)) for c, n in zip(corner, size))]
                known = known[known >= 0]
                if len(known) < 200:
                    continue  # it may be reached again from another side
                tried.add(key)
                window = Window(self, corner, size)
                for start in self._spread(known, 3):
                    k, s, support = window.checked(start, margin, check)
                    if check and support < TRACE_SUPPORT:
                        continue
                    old = chosen[self.cell[k]]
                    both = old >= 0
                    same = np.abs(self.r[old] - self.r[k]) <= SAME
                    if both.sum() < 100 or same[both].mean() < AGREEMENT:
                        continue
                    clash = self.cell[k[both & ~same]]
                    chosen[self.cell[k[~both]]], score[self.cell[k[~both]]] = k[~both], s[~both]
                    chosen[clash], score[clash] = -1, np.nan
                    accepted += 1
                    queue.append(key)
                    break
        return accepted

    def _spread(self, nodes, count):
        """`count` of the nodes: the most central one, then each time the one farthest from those taken."""
        ij = np.c_[self.cell[nodes] // self.cols, self.cell[nodes] % self.cols].astype(float)
        taken = [int(np.argmin(((ij - ij.mean(0)) ** 2).sum(1)))]
        d = ((ij - ij[taken[0]]) ** 2).sum(1)
        while len(taken) < min(count, len(nodes)):
            taken.append(int(d.argmax()))
            d = np.minimum(d, ((ij - ij[taken[-1]]) ** 2).sum(1))
        return nodes[taken]

    def _finish(self, node, chosen, score, bridge, **about) -> Sheet:
        cells = np.flatnonzero(chosen >= 0)
        i, j = cells // self.cols, cells % self.cols
        radius = np.full((self.rows, self.cols), np.nan)
        radius[i, j] = self.r[chosen[cells]]
        spike = np.abs(radius - _local_median(radius, 3)) > SPIKE
        radius[spike] = np.nan
        i, j = np.nonzero(np.isfinite(radius))
        score = np.where(np.isfinite(radius), score.reshape(radius.shape), np.nan)
        bridged = np.zeros(radius.shape, bool)
        if bridge and len(i) > 3 and len(np.unique(i)) > 1 and len(np.unique(j)) > 1:
            hole = np.isnan(radius)
            p, q = np.nonzero(hole & (distance_transform_edt(hole) <= bridge))
            fill = LinearNDInterpolator(np.c_[i, j], radius[i, j])(np.c_[p, q])
            ok = np.isfinite(fill)
            radius[p[ok], q[ok]] = fill[ok]
            bridged[p[ok], q[ok]] = True
        points = np.full(radius.shape + (3,), np.nan)
        p, q = np.nonzero(np.isfinite(radius))
        points[p, q] = self.position(p, q, radius[p, q])
        ray = np.c_[np.cos(self.angle), np.sin(self.angle), np.zeros(self.cols)]
        return Sheet(self.points[node], radius, score, points, bridged, np.broadcast_to(ray, points.shape), **about)

    def stack(self, node: int, **options) -> list[Sheet]:
        """Every sheet that crosses the ray through `node`, from the axis outwards.

        A point claimed by two of them is taken from both, and so are points where two sheets change places:
        sheets cannot pass through each other, so one of the two has jumped there. With `confirm`, points that no
        neighbour confirms are dropped too. A sheet that hangs together by a thin neck is cut there, since the far side
        is often on another layer: its parts come one after the other, the largest first. `jobs` processes share the work.
        """
        confirm, jobs = options.pop("confirm", True), options.pop("jobs", 1)
        nodes = self.column(node)
        nodes = nodes[np.r_[True, np.diff(self.r[nodes]) > SAME]]
        bridge = options.pop("bridge", 3)
        if jobs > 1:
            with ProcessPoolExecutor(jobs, get_context("spawn"), _start_worker, (self, options)) as pool:
                sheets = list(pool.map(_trace_one, nodes))
        else:
            sheets = [self.sheet(m, bridge=0, **options) for m in nodes]
        radius = np.array([s.radius for s in sheets])
        kept = np.isfinite(radius)
        for a in range(len(sheets)):
            gap = radius - radius[a]  # inner sheets must lie below, outer ones above
            kept[a] &= ~((gap[:a] >= -SAME).any(0) | (gap[a + 1 :] <= SAME).any(0))
        if confirm:
            kept = self._confirmed(np.where(kept, radius, np.nan))
        out = []
        for m, s, held in zip(nodes, sheets, kept):
            for order, part in enumerate(_parts(held)):
                chosen = np.full(self.rows * self.cols, -1)
                k = np.flatnonzero(np.isin(self.cell, np.flatnonzero(part)))
                k = k[self.r[k] == s.radius.ravel()[self.cell[k]]]
                chosen[self.cell[k]] = k
                sheet = self._finish(m, chosen, s.score.ravel(), bridge, support=s.support, refused=s.refused, windows=s.windows)
                if order == 0 or sheet.area >= LEAST_PART:
                    out.append(sheet)
        return out

    def _confirmed(self, radius) -> np.ndarray:
        """Which points of a stack of sheets, listed from the axis outwards, are confirmed by a neighbouring sheet.

        Two sheets keep the same number of predicted layers between them for as long as neither changes layer, so a
        neighbour confirms a point where that number is the usual one. A sheet with no neighbour to compare is kept whole.
        """
        kept = np.isfinite(radius)
        sheets = [k for k in range(len(radius)) if kept[k].any()]
        compared, confirmed = np.zeros(len(radius), bool), np.zeros_like(kept)
        for a, b in pairwise(sheets):
            both = kept[a] & kept[b]
            if both.sum() < LEAST_SHARED:
                continue
            low, high = radius[a].ravel()[self.cell] + SAME, radius[b].ravel()[self.cell] - SAME
            count = np.bincount(self.cell[(self.r > low) & (self.r < high)], minlength=both.size).reshape(both.shape)
            count = _local_median(np.where(both, count, np.nan), 2)
            usual = both & (count == np.bincount(count[both].astype(int)).argmax())
            for k in (a, b):
                compared[k] = True
                confirmed[k] |= usual
        return np.where(compared[:, None, None], confirmed, kept)


@numba.njit(cache=True)
def _path_costs(first, other, cost, starts, limit):
    """Cost of the cheapest path from any of `starts` to every node, infinite beyond `limit`; links go both ways.

    Nodes wait in queues, one for each `STEP` of cost, which is faster here than a heap and gives the same costs.
    """
    best, waiting = np.full(len(first) - 1, np.inf), np.zeros(len(first) - 1, np.bool_)
    head, tail = np.full(int(limit / STEP) + 2, -1), np.full(int(limit / STEP) + 2, -1)
    size, used = 6 * len(best) + len(starts), 0
    entry, following = np.empty(size, np.int32), np.empty(size, np.int64)
    for a in starts:
        best[a], waiting[a] = 0.0, True
        entry[used], following[used] = a, used + 1
        used += 1
    if used:
        following[used - 1], head[0], tail[0] = -1, 0, used - 1
    for q in range(len(head)):
        while head[q] >= 0:
            a, head[q] = entry[head[q]], following[head[q]]
            if not waiting[a] or int(best[a] / STEP) != q:
                continue  # it was reached more cheaply in the meantime
            waiting[a] = False
            for k in range(first[a], first[a + 1]):
                t, b = best[a] + cost[k], other[k]
                if t > limit or t >= best[b]:
                    continue
                p = int(t / STEP)
                queued = waiting[b] and int(best[b] / STEP) == p
                best[b] = t
                if queued:
                    continue
                waiting[b] = True
                if used == size:
                    entry, following, size = np.append(entry, np.empty_like(entry)), np.append(following, np.empty_like(following)), 2 * size
                entry[used], following[used] = b, -1
                if head[p] >= 0:
                    following[tail[p]] = used
                else:
                    head[p] = used
                tail[p] = used
                used += 1
    return best


class Window:
    """The crossings and links inside one block of rows and rays. Node numbers are those of the whole box."""

    def __init__(self, crossings: Crossings, corner, size):
        self.all = c = crossings
        i, j = c.cell // c.cols, c.cell % c.cols
        inside = (i >= corner[0]) & (i < corner[0] + size[0]) & (j >= corner[1]) & (j < corner[1] + size[1])
        self.nodes = np.flatnonzero(inside)
        graph = c.graph[self.nodes][:, self.nodes]
        graph = (graph + graph.T).tocsr()  # every link is stored once, so nothing is added up
        self.links = graph.indptr, graph.indices, graph.data
        self.cell, self.r = c.cell[self.nodes], c.r[self.nodes]

    def contest(self, start: int):
        """Crossings reached from `start`, one per ray, and how clearly its sheet wins each (lower is clearer)."""
        rivals = np.flatnonzero((self.cell == self.cell[start]) & (np.abs(self.r - self.r[start]) > SAME))
        d = _path_costs(*self.links, np.array([start]), REACH)
        rival_cost = _path_costs(*self.links, rivals, REACH)
        k = np.flatnonzero(np.isfinite(d))
        k = k[np.argsort(d[k], kind="stable")]
        first = np.zeros(len(k), bool)
        first[np.unique(self.cell[k], return_index=True)[1]] = True
        second = np.full(self.all.rows * self.all.cols, REACH + 2)
        np.minimum.at(second, self.cell[k[~first]], d[k[~first]])
        k = k[first]
        return k, d[k] - np.minimum(np.minimum(rival_cost[k], REACH + 2), second[self.cell[k]])

    def checked(self, node: int, margin: float, check: bool):
        """Kept crossings, their scores and the mean support of the trace.

        The trace is repeated from points spread over it; a point's support is the share of repeats that find it again.
        """
        k, s = self.contest(int(np.searchsorted(self.nodes, node)))
        k, s = k[s <= margin], s[s <= margin]
        if not check:
            return self.nodes[k], s, 1.0
        if len(k) < 50:
            return self.nodes[k], s, 0.0
        found = np.zeros(len(k))
        starts = np.searchsorted(self.nodes, self.all._spread(self.nodes[k], PROBES))
        for p in starts:
            again, t = self.contest(int(p))
            again = again[t <= margin]
            radius = np.full(self.all.rows * self.all.cols, np.nan)
            radius[self.cell[again]] = self.r[again]
            found += np.abs(radius[self.cell[k]] - self.r[k]) <= SAME
        support = found / len(starts)
        keep = support >= POINT_SUPPORT
        return self.nodes[k[keep]], s[keep], support.mean()


def trace(prediction, seeds, box, axis: Axis | None = None, **options) -> list[Sheet]:
    """Trace one sheet from each seed (x, y, z in prediction voxels) inside `box` ((z0, z1), (y0, y1), (x0, x1))."""
    c = Crossings(prediction, box, axis)
    return [c.sheet(c.nearest(s), **options) for s in seeds]
