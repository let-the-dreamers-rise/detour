"""Scores the turns of a roll against papyrus whose turns are known.

The turns are the folder `turns` that `detour-roll` wrote, or one tifxyz surface that goes round the roll many times, such as the
strip of the official spiral fit. What is known is either one hand-verified sheet that goes round many times as well, or marks
that people set by hand:

    python benchmarks/known_turns.py strip/turns --axis umbilicus.json --sheet 0000_top_band --marks relative_windings.json --scale 4

Along one sheet the turn grows by one each time it has gone round. So for every point the way round that the known sheet has
gone, less the way round by the number that was found there, must be one constant. A point counts as right only if a turn lies
within `--near` micrometres of it and has the right number. `--scale` is how many voxels of the scan one voxel of the known
papyrus is, and `--turns-scale` the same for the turns. To compare two tools fairly, ask both between the same heights (`--z0`,
`--z1`).
"""

import argparse
import glob
import json
import os
import sys

import numpy as np
import tifffile
from scipy.spatial import cKDTree

from detour.axis import load_axis

MANY = 100_000  # points that are looked up at a time


def surface(folder: str, scale: float = 1.0, heights=(0, np.inf)) -> np.ndarray:
    """The points of a tifxyz folder in the scan's voxels, rows x columns x xyz, NaN where there is none. Rows beyond `heights` are left out."""
    z = tifffile.imread(os.path.join(folder, "z.tif")) * np.float32(scale)
    rows = np.flatnonzero(((z > 0) & (z >= heights[0]) & (z <= heights[1])).any(1))
    if not len(rows):
        return np.full((0, z.shape[1], 3), np.nan)
    rows = np.s_[rows[0] : rows[-1] + 1]
    p = np.stack([*(tifffile.imread(os.path.join(folder, f"{k}.tif"))[rows] * float(scale) for k in "xy"), z[rows].astype(float)], -1)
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
    mean = np.angle([np.nanmean(np.exp(2j * np.pi * a[:, c])) for c in seen]) / (2 * np.pi)
    step = np.linalg.norm(np.diff(points[:, :, :2], axis=1), axis=-1)
    rate = np.nanmedian(step) / (2 * np.pi * np.array([np.nanmedian(radius[:, c]) for c in seen]))  # turns that one column takes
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


class Turns:
    """The turns of a roll at some heights, and for every point the way round that its number stands for."""

    def __init__(self, folder: str, axis, scale: float, heights):
        self.axis, self.parts = axis, []
        self.read(folder, axis, scale, heights)
        z = [p[..., 2] for p, _ in self.parts]
        self.heights = min(np.nanmin(v) for v in z), max(np.nanmax(v) for v in z)

    def read(self, folder: str, axis, scale: float, heights):
        if os.path.exists(os.path.join(folder, "x.tif")):
            points = surface(folder, scale, heights)
            if not np.isfinite(points).any():
                raise ValueError(f"{folder} holds no surface at the heights that are asked.")
            way, whole = way_round(points, axis)
            far = from_axis(points, axis)[1]
            seen = np.isfinite(far).any(0)
            self.seam = 1 if np.polyfit(whole[seen], np.nanmedian(far[:, seen], 0), 1)[0] > 0 else -1
            self.parts = [(points, way)]
            return
        paths = sorted(glob.glob(os.path.join(folder, "t[0-9]*")))
        if not paths:
            raise ValueError(f"{folder} holds no turns.")
        found = {}
        for path in paths:
            with open(os.path.join(path, "meta.json")) as f:
                number = json.load(f)["turn"]
            points = surface(path, scale, heights)
            if np.isfinite(points).any():
                found[number] = (points, *way_round(points, axis))
        if not found:
            raise ValueError(f"{folder} holds no surface at the heights that are asked.")
        numbers = sorted(found)
        # a turn begins at the end from which the angle grows; the one that follows it there is the next or the last one
        begins = {t: (0, -1) if found[t][2][-1] > found[t][2][0] else (-1, 0) for t in numbers}
        gaps = {1: [], -1: []}
        for t in numbers:
            for s, seen in gaps.items():
                if t + s in found:
                    a, b = found[t][0][:, begins[t][1]], found[t + s][0][:, begins[t + s][0]]
                    if len(a) == len(b):
                        seen.append(np.linalg.norm(a - b, axis=1))
        self.seam = min(gaps, key=lambda s: np.nanmedian(np.concatenate(gaps[s])))
        start = None
        for t in numbers:
            points, way, whole = found[t]
            here = whole[begins[t][0]]
            start = here if start is None else nearest_whole(here, start)
            self.parts.append((points, way - here + start + self.seam * t))

    def at(self, points, near: float) -> np.ndarray:
        """The way round by the turn nearest to every point, NaN where none lies within `near` voxels."""
        return self.nearest(points, near)[0]

    def nearest(self, points, near: float) -> tuple[np.ndarray, np.ndarray]:
        """The same, and how far away that turn lies."""
        low, high = points.min(0) - near, points.max(0) + near
        pieces = []
        for p, way in self.parts:
            grid = np.dstack([p, way]).astype(np.float32)
            corners = np.stack([grid[:-1, :-1], grid[:-1, 1:], grid[1:, :-1], grid[1:, 1:]], 2).reshape(-1, 4, 4)
            middle = corners[..., :3].mean(1)
            pieces.append(corners[((middle > low - 50) & (middle < high + 50)).all(-1) & np.isfinite(corners).all((1, 2))])
        corners = np.concatenate(pieces)
        out = np.full((2, len(points)), np.nan)
        if not len(corners):
            return out[0], out[1]
        middle = corners[..., :3].mean(1)
        reach = near + np.linalg.norm(corners[..., :3] - middle[:, None], axis=-1).max()
        tree = cKDTree(middle, balanced_tree=False, compact_nodes=False)
        for k in range(0, len(points), MANY):
            asked = points[k : k + MANY]
            far, piece = tree.query(asked, k=8, distance_upper_bound=reach)
            found = corners[np.where(np.isfinite(far), piece, 0)].astype(float)
            off, u, v = nearest_places(asked[:, None], found[..., :3])
            off[~np.isfinite(far)] = np.inf
            best = (np.arange(len(asked)), off.argmin(1))
            u, v = u[best] + 0.5, v[best] + 0.5
            (a, b, c, d), off = found[best][..., 3].T, off[best]
            out[:, k : k + MANY] = np.where(off <= near, [(1 - u) * ((1 - v) * a + v * b) + u * ((1 - v) * c + v * d), off], np.nan)
        return out[0], out[1]


def score_sheet(turns: Turns, points, near: float) -> dict:
    """Share of the known sheet's points where a turn was found, and where it has the right number."""
    way = way_round(points, turns.axis)[0]
    known = np.isfinite(way) & (points[..., 2] >= turns.heights[0]) & (points[..., 2] <= turns.heights[1])
    if not known.any():
        raise ValueError("The known sheet does not reach the heights of the turns.")
    off = turns.at(points[known], near) - way[known]
    met = np.isfinite(off)
    if not met.any():
        return {"points": int(known.sum()), "found": 0.0, "right_of_found": float("nan"), "right_of_all": 0.0}
    first = np.median(off[met])
    first += np.median((off[met] - first + 0.5) % 1 - 0.5)
    whole = np.round(off - first)
    values, many = np.unique(whole[met], return_counts=True)
    right = whole == values[many.argmax()]
    return {"points": int(known.sum()), "found": met.mean(), "right_of_found": right[met].mean(), "right_of_all": right.mean()}


def read_marks(path: str, scale: float) -> list:
    """The points of every collection of marks in the scan's voxels, and the turn that each was given, NaN where it has none."""
    with open(path) as f:
        collections = json.load(f)["collections"].values()
    out = []
    for collection in collections:
        marks = [v for _, v in sorted(collection["points"].items(), key=lambda kv: int(kv[0]))]
        points = np.array([v["p"] for v in marks], float).reshape(-1, 3) * scale
        out.append((points, np.array([np.nan if v.get("wind_a") is None else v["wind_a"] for v in marks], float)))
    return out


def score_marks(turns: Turns, marks: list, near: float) -> dict:
    """Share of the neighbouring marks of every collection whose numbers differ by what was marked: 1, or 0 where the marks carry no numbers."""
    low, high = turns.heights
    marks = [(p[here], n[here]) for p, n in marks if (here := (p[:, 2] >= low) & (p[:, 2] <= high)).sum() > 1]
    if not marks:
        raise ValueError("No two marks lie at the heights of the turns.")
    points = np.concatenate([p for p, _ in marks])
    way, angle = turns.at(points, near), from_axis(points, turns.axis)[0]
    asked = answered = right = first = 0
    for _, numbers in marks:
        here = np.s_[first : first + len(numbers)]
        first += len(numbers)
        step = np.diff(numbers) if np.isfinite(numbers).any() else np.zeros(len(numbers) - 1)
        use = step == 1 if np.isfinite(numbers).any() else np.ones(len(step), bool)
        found = np.diff(way[here]) - ((np.diff(angle[here]) + 0.5) % 1 - 0.5)
        asked += use.sum()
        answered += (use & np.isfinite(found)).sum()
        right += (use & (np.round(found * turns.seam) == step)).sum()
    if not asked:
        raise ValueError("No two marks lie at the heights of the turns.")
    return {"pairs": int(asked), "answered": answered / asked, "right_of_all": right / asked}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("turns", help="the folder `turns` that detour-roll wrote, or one surface that goes round many times")
    p.add_argument("--axis", required=True, help="the scroll's axis, in voxels of the scan")
    p.add_argument("--sheet", action="append", default=[], help="tifxyz folder of a hand-verified sheet")
    p.add_argument("--marks", action="append", default=[], help="JSON file of hand marks with `collections`")
    p.add_argument("--scale", type=float, default=1.0, help="voxels of the scan in one voxel of the sheets and marks")
    p.add_argument("--turns-scale", type=float, default=1.0, help="voxels of the scan in one voxel of the turns")
    p.add_argument("--near", type=float, default=56.0, help="micrometres")
    p.add_argument("--voxel-um", type=float, required=True, help="voxel size of the scan in micrometres")
    p.add_argument("--z0", type=float, default=0.0, help="ask only above this height, in voxels of the scan")
    p.add_argument("--z1", type=float, default=np.inf, help="ask only below this height")
    args = p.parse_args(argv)
    if not args.sheet and not args.marks:
        p.error("give --sheet or --marks")
    near, margin = args.near / args.voxel_um, 500 / args.voxel_um
    known = [(path, score_sheet, surface(path, args.scale, (args.z0, args.z1))) for path in args.sheet]
    known += [(path, score_marks, read_marks(path, args.scale)) for path in args.marks]
    turns = Turns(args.turns, load_axis(args.axis), args.turns_scale, (args.z0 - margin, args.z1 + margin))
    turns.heights = max(turns.heights[0], args.z0), min(turns.heights[1], args.z1)
    for path, score, papyrus in known:
        found = {k: v if isinstance(v, int) else round(float(v), 4) for k, v in score(turns, papyrus, near).items()}
        print(path, json.dumps(found), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
