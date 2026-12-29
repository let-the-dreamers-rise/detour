"""The numbered turns of a roll, as `detour-roll` writes them, or one surface that goes round the roll many times: which turn is
nearest to any point, and how far along the papyrus the point lies there.
"""

import glob
import io
import json
import os
import re

import numpy as np
import tifffile
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from .volume import download, web_address

MANY = 100_000  # points that are looked up at a time
CELLS = 3e7  # cells at most into which the room about the points is cut, to leave out the turns that pass far from all of them


def read(folder: str, name: str) -> bytes:
    """A file of a surface, whose folder may lie on the web."""
    address = web_address(folder)
    if address is None:
        with open(os.path.join(folder, name), "rb") as f:
            return f.read()
    raw = download(f"{address.rstrip('/')}/{name}")
    if raw is None:
        raise FileNotFoundError(f"There is no {name} at {address}.")
    return raw


def surfaces(path: str) -> list[str]:
    """The tifxyz folders that a path stands for: itself, those that lie in it, or those that fit its wildcards, which not every shell fills in."""
    if web_address(path) or os.path.exists(os.path.join(path, "x.tif")):
        return [path]
    pattern = os.path.join(glob.escape(path), "*") if os.path.isdir(path) else path
    found = [os.path.dirname(p) for p in sorted(glob.glob(os.path.join(pattern, "x.tif")))]
    if not found:
        raise ValueError(f"{path} holds no tifxyz surface.")
    return found


def scan_of(folder: str, meta: dict) -> str | None:
    """The id of the scan in whose voxels a surface lies, as its meta.json or else its published name, …-on-<id>-…, gives it."""
    named = re.search(r"-on-(\d{14})-", os.path.basename(folder.rstrip("/")))
    return (meta.get("coordinates") or {}).get("volume_uuid") or (named and named[1])


def surface(folder: str, scale: float = 1.0, heights=None) -> np.ndarray:
    """The points of a tifxyz folder in the scan's voxels, rows x columns x xyz, NaN where there is none.

    All rows are there, also empty ones at the edge, so that whatever else the folder holds for each point fits. With `heights`, the
    lowest and the highest, only the rows between them are kept.
    """
    x, y, z = (tifffile.imread(io.BytesIO(read(folder, f"{k}.tif"))) for k in "xyz")
    z, rows = z * np.float32(scale), np.s_[:]
    if heights is not None:
        within = np.flatnonzero(((z > 0) & (z >= heights[0]) & (z <= heights[1])).any(1))
        rows = np.s_[within[0] : within[-1] + 1] if len(within) else np.s_[:0]
    p = np.stack([x[rows] * float(scale), y[rows] * float(scale), z[rows].astype(float)], -1)
    p[~(p[..., 2] > 0)] = np.nan
    return p


def from_axis(points, axis) -> tuple[np.ndarray, np.ndarray]:
    """The angle of every point about the axis, in turns, and its distance from it."""
    x, y = np.moveaxis(points[..., :2] - axis.at(points[..., 2].ravel()).reshape(*points.shape[:-1], 2), -1, 0)
    return np.arctan2(y, x) / (2 * np.pi), np.hypot(x, y)


def nearest_whole(a, guess):
    """`a` moved by whole turns to the value next to `guess`."""
    return a + np.round(guess - a)


def way_round(points, axis) -> tuple[np.ndarray, np.ndarray]:
    """How far round the roll every point of a sheet lies from its first column, in turns, and the same for whole columns, holes filled."""
    a, radius = from_axis(points, axis)
    seen = np.flatnonzero(np.isfinite(a).any(0))
    mean = np.angle(np.nanmean(np.exp(2j * np.pi * a[:, seen]), axis=0)) / (2 * np.pi)
    step = np.linalg.norm(np.diff(points[:, :, :2], axis=1), axis=-1)
    rate = np.nanmedian(step) / (2 * np.pi * np.nanmedian(radius[:, seen], axis=0))  # turns that one column takes
    first = np.diff(mean)[np.diff(seen) == 1]
    way = np.sign(np.sum((first + 0.5) % 1 - 0.5))
    column = np.empty(len(seen))
    column[0] = mean[0]
    for k in range(1, len(seen)):
        column[k] = nearest_whole(mean[k], column[k - 1] + way * (seen[k] - seen[k - 1]) * (rate[k] + rate[k - 1]) / 2)
    whole = np.interp(np.arange(a.shape[1]), seen, column)
    ends = np.arange(a.shape[1])
    whole[ends < seen[0]] = column[0] - way * rate[0] * (seen[0] - ends[ends < seen[0]])
    whole[ends > seen[-1]] = column[-1] + way * rate[-1] * (ends[ends > seen[-1]] - seen[-1])
    return nearest_whole(a, whole[None]), whole


def first_column(whole) -> int:
    """The column with which a turn begins, 0 or -1: the angle grows from there on. `whole` is the way round of its columns."""
    return 0 if whole[-1] > whole[0] else -1


def nearest_places(points, corners) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The place on each four-cornered piece of a surface that is nearest to its point: the distance, and how far down and across, -0.5 to 0.5."""
    a, b, c, d = np.moveaxis(corners, -2, 0)
    down, across, twist = (c + d - a - b) / 2, (b + d - a - c) / 2, a + d - b - c
    points = points - (a + b + c + d) / 4
    u = v = np.zeros(points.shape[:-1])
    for _ in range(4):  # the two ways are nearly square to each other, so going along one after the other soon ends at the nearest place
        way = down + v[..., None] * twist
        u = np.clip(((points - v[..., None] * across) * way).sum(-1) / np.maximum((way**2).sum(-1), 1e-9), -0.5, 0.5)
        way = across + u[..., None] * twist
        v = np.clip(((points - u[..., None] * down) * way).sum(-1) / np.maximum((way**2).sum(-1), 1e-9), -0.5, 0.5)
    return np.linalg.norm(points - u[..., None] * down - v[..., None] * across - (u * v)[..., None] * twist, axis=-1), u, v


def common_turn(off) -> tuple[float, np.ndarray]:
    """The value that most of `off` lie next to, all of them whole turns apart, and by how many turns each is off it. NaN stays NaN."""
    met = off[np.isfinite(off)]
    first = np.median(met)
    first += np.median((met - first + 0.5) % 1 - 0.5)
    whole = np.round(off - first)
    values, many = np.unique(whole[np.isfinite(whole)], return_counts=True)
    most = values[many.argmax()]
    return first + most, whole - most


class Surfaces:
    """Surfaces whose points carry some values, and what these are at the place that is nearest to any point.

    A four-cornered piece of a surface is known by its first corner, by how many points further the corner below that one is, and by
    the number of its surface.
    """

    def __init__(self, grids):
        """`grids` gives the surfaces one after the other: a grid of points, each with its x, y, z and its values, and the number that each point's surface has."""
        points, pieces, middle, before, self._wide = [], [], [], 0, 0.0
        for grid, number in grids:
            seen, columns = np.isfinite(grid[..., 0]), grid.shape[1]
            row, column = np.nonzero(seen[:-1, :-1] & seen[:-1, 1:] & seen[1:, :-1] & seen[1:, 1:])
            points.append(grid.reshape(-1, grid.shape[2]).astype(np.float32))
            pieces.append(np.stack([row * columns + column, np.full(len(row), columns), number[row, column]]).astype(np.int32))
            corners = self._corners(points[-1][:, :3], *pieces[-1][:2])
            middle.append(corners.mean(-2))
            pieces[-1][0] += before
            before += len(points[-1])
            if len(row):
                self._wide = max(self._wide, np.linalg.norm(corners - middle[-1][:, None], axis=-1).max())
        self._points = np.concatenate(points)
        points.clear()  # they take most of the memory
        self._pieces, self._middle = np.concatenate(pieces, 1), np.concatenate(middle)
        self.heights = np.nanmin(self._points[:, 2]), np.nanmax(self._points[:, 2])

    @staticmethod
    def _corners(points, first, below) -> np.ndarray:
        """The four corners of pieces, along the last axis but one."""
        return points[np.stack([first, first + 1, first + below, first + below + 1], -1)]

    def look_up(self, points, near: float) -> np.ndarray:
        """The values at the place nearest to every point, how far away it lies and the number of its surface: one row each, NaN where none lies within `near` voxels."""
        out, reach = np.full((self._points.shape[1] - 1, len(points)), np.nan), near + self._wide
        here = self._pieces_near(points, reach)
        if not len(here):
            return out
        tree = cKDTree(self._middle[here], balanced_tree=False, compact_nodes=False)
        for k in range(0, len(points), MANY):
            far, piece = tree.query(points[k : k + MANY], k=8, distance_upper_bound=reach)
            met = np.flatnonzero(np.isfinite(far[:, 0]))  # the first of the eight is the nearest
            asked, far, piece = points[k + met], far[met], piece[met]
            first, below, number = self._pieces[:, here[np.where(np.isfinite(far), piece, 0)]]
            found = self._corners(self._points, first, below).astype(float)
            off, u, v = nearest_places(asked[:, None], found[..., :3])
            off[~np.isfinite(far)] = np.inf
            best = (np.arange(len(asked)), off.argmin(1))
            u, v = u[best] + 0.5, v[best] + 0.5
            a, b, c, d = found[best][..., 3:].transpose(1, 2, 0)
            values, off = (1 - u) * ((1 - v) * a + v * b) + u * ((1 - v) * c + v * d), off[best]
            out[:, k + met] = np.where(off <= near, [*values, off, number[best]], np.nan)
        return out

    def _pieces_near(self, points, reach: float) -> np.ndarray:
        """The pieces whose middle can lie within `reach` of one of the points, and some more."""
        low, high = points.min(0) - reach, points.max(0) + reach
        wide = max(reach, (np.prod(high - low) / CELLS) ** (1 / 3))
        met = np.zeros(np.ceil((high - low) / wide).astype(int) + 1, bool)
        met[tuple(((points - low) / wide).astype(int).T)] = True
        met = ndi.binary_dilation(met, np.ones((3, 3, 3)))
        here = np.flatnonzero(((self._middle > low) & (self._middle < high)).all(-1))
        return here[met[tuple(((self._middle[here] - low) / wide).astype(int).T)]]


class Turns(Surfaces):
    """The turns of a roll at some heights, and where any point lies on them: its way round and its place.

    `seam` is 1 where the papyrus winds outwards as the angle grows, and -1 where it winds inwards. The way round is the angle about
    the axis and goes on from turn to turn. The place says how far out along the papyrus a point lies: on turn 7 it grows from 7 to 8.
    With `every`, only every so many-th row and column is kept, and the last ones, which takes less memory.
    """

    def __init__(self, folder: str, axis, scale: float, heights, every: int = 1):
        self.axis, self._every = axis, every
        whole = os.path.exists(os.path.join(folder, "x.tif"))
        super().__init__((self._read_strip if whole else self._read_turns)(folder, scale, heights))

    def _read_strip(self, folder: str, scale: float, heights) -> list:
        points = surface(folder, scale, heights)
        if not np.isfinite(points).any():
            raise ValueError(f"{folder} holds no surface at the heights that are asked.")
        way, whole = way_round(points, self.axis)
        far = from_axis(points, self.axis)[1]
        seen = np.isfinite(far).any(0)
        self.seam = 1 if np.polyfit(whole[seen], np.nanmedian(far[:, seen], 0), 1)[0] > 0 else -1
        place = self.seam * way - (self.seam * whole).min()
        return [(np.dstack([points, way, place]), np.floor(place))]

    def _read_turns(self, folder: str, scale: float, heights):
        paths = sorted(glob.glob(os.path.join(folder, "t[0-9]*")))
        if not paths:
            raise ValueError(f"{folder} holds no turns.")
        found = {}
        for path in paths:
            number = json.loads(read(path, "meta.json"))["turn"]
            points = surface(path, scale, heights)
            if np.isfinite(points).any():
                way, whole = way_round(points, self.axis)
                kept = tuple(np.unique(np.r_[0 : n : self._every, n - 1]) for n in way.shape)
                found[number] = points[np.ix_(*kept)].astype(np.float32), way[np.ix_(*kept)].astype(np.float32), whole
        if not found:
            raise ValueError(f"{folder} holds no surface at the heights that are asked.")
        numbers = sorted(found)
        begins = {t: first_column(found[t][2]) for t in numbers}  # the turn that follows at the other end is the next or the last one
        gaps = {1: [], -1: []}
        for t in numbers:
            for s, seen in gaps.items():
                if t + s in found:
                    a, b = found[t][0][:, -1 - begins[t]], found[t + s][0][:, begins[t + s]]
                    if len(a) == len(b):
                        seen.append(np.linalg.norm(a - b, axis=1))
        self.seam = min(gaps, key=lambda s: np.nanmedian(np.concatenate(gaps[s])))
        start = None
        for t in numbers:
            points, way, whole = found.pop(t)
            here = whole[begins[t]]
            start = here if start is None else nearest_whole(here, start)
            yield np.dstack([points, way - here + start + self.seam * t, t + (self.seam < 0) + self.seam * (way - here)]), np.full(way.shape, t)

    def place(self, points, number: int) -> np.ndarray:
        """The place of every point of turn `number`, of which `points` is the whole surface."""
        way, whole = way_round(points, self.axis)
        return number + (self.seam < 0) + self.seam * (way - whole[first_column(whole)])

    def at(self, points, near: float) -> np.ndarray:
        """The way round by the turn nearest to every point, NaN where none lies within `near` voxels."""
        return self.look_up(points, near)[0]
