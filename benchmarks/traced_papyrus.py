"""Holds the turns of a roll against papyrus that people have traced: does a surface lie on it, and does it carry the right turn there?

    python benchmarks/traced_papyrus.py strip benchmarks/pherc0139_traced.npz

The rule is the one by which SpiraFolia compares tools (https://github.com/saksham-loonker/SpiraFolia, bench/surfaces.py and
bench/papyrus.py). It is written anew here from its description, so that the answers can stand beside those on its page.

- Every surface is filled up until its points lie about 2.5 voxels of 9.4 µm apart. A traced point is covered if one of them lies
  within 3 such voxels of it, 28 µm.
- Its turn is right if as many turns lie between any two traced points as between their places on the surfaces. The papyrus was
  traced in pieces whose numbers do not hang together. So each piece may be off by one whole number of its own, the same all over it.

The files hold 100,000 traced points for each of two scrolls, drawn at random from those that the rule asks:

- `pherc0139_traced.npz`: the scroll team's layers w023 to w059 without w041 to w046, which slid from one sheet to the next. They
  lie in a block of 46 x 35 x 26 mm, and no two of them say different turns within 5 voxels of a point. There are two pieces, the
  layers up to w040 and those from w047 on.
- `paris4_traced.npz`: 22 segments made by hand in PHerc. Paris 4, over 7.4 mm of its height, at the places where the surface
  prediction shows their papyrus clearly. Each of them is a piece.

Both are made from open data of the Vesuvius Challenge (CC BY-NC 4.0). As the points are drawn, an answer can be off by about 0.3
percent of the points from that for all of them.
"""

import argparse
import json
import os
import sys

import numpy as np
from scipy.spatial import cKDTree

from detour.axis import load_axis
from detour.numbered import (
    common_turn,
    first_column,
    read,
    scan_of,
    surface,
    surfaces,
    way_round,
)

SHARED = 4  # traced points at most for which one point of a surface can be the nearest


def turns_of(folder: str, heights):
    """The turns of a roll between two heights, one after the other: every point in the scan's voxels, and how far out along the papyrus it lies, in turns."""
    axis = load_axis(os.path.join(folder, "umbilicus.json"))
    with open(os.path.join(folder, "roll.json")) as f:
        outwards = {"out": 1, "in": -1}[json.load(f)["winds"]]
    for path in surfaces(os.path.join(folder, "turns")):
        points = surface(path, heights=heights)
        if np.isfinite(points).any():
            way, whole = way_round(points, axis)
            yield np.dstack([points, json.loads(read(path, "meta.json"))["turn"] + outwards * (way - whole[first_column(whole)])])


def pieces_near(grid, tree, near: float) -> np.ndarray:
    """The four-cornered pieces of a surface that can come within `near` voxels of a point of the tree: the values of their corners, 4 x pieces x values."""
    seen = np.isfinite(grid[..., 0])
    row, column = np.nonzero(seen[:-1, :-1] & seen[:-1, 1:] & seen[1:, :-1] & seen[1:, 1:])
    corners = np.stack([grid[row, column], grid[row, column + 1], grid[row + 1, column], grid[row + 1, column + 1]])
    if not len(row):
        return corners
    middle = corners[..., :3].mean(0)
    reach = near + np.linalg.norm(corners[..., :3] - middle, axis=-1).max(0)
    return corners[:, tree.query(middle, distance_upper_bound=reach.max(), workers=-1)[0] <= reach]


def nearest_values(points, grids, near: float, apart: float) -> np.ndarray:
    """The value of the surface point that is nearest to every one of `points`, NaN where none lies within `near` voxels.

    The surfaces come one after the other, and each is filled up until its points lie about `apart` voxels from each other.
    """
    tree, value, best = cKDTree(points), np.full(len(points), np.nan), np.full(len(points), np.inf)
    for grid in grids:
        a, b, c, d = pieces_near(grid, tree, near)
        parts = max(round(float(np.median(np.linalg.norm((c - a)[:, :3], axis=1))) / apart), 1) if len(a) else 0
        for u, v in np.ndindex(parts, parts):
            u, v = u / parts, v / parts
            filled = (1 - u) * ((1 - v) * a + v * b) + u * ((1 - v) * c + v * d)
            far, asked = tree.query(filled[:, :3], k=SHARED, distance_upper_bound=near, workers=-1)
            place, which = np.nonzero(np.isfinite(far))
            far, asked = far[place, which], asked[place, which]
            order = np.argsort(-far, kind="stable")  # what is written last stays, and that is the nearest
            far, asked, found = far[order], asked[order], filled[place[order], 3]
            closer = far < best[asked]
            best[asked[closer]], value[asked[closer]] = far[closer], found[closer]
    return value


def score(found, known, piece) -> dict:
    """The shares of the traced points that are covered, that have the right turn or are at most one off where they are, and that have the right turn of all."""
    off = np.full(len(found), np.nan)
    for k in np.unique(piece[np.isfinite(found)]):
        off[piece == k] = common_turn(found[piece == k] - known[piece == k])[1]
    met = np.isfinite(off)
    if not met.any():
        return {"points": len(found), "covered": 0.0, "right_where_covered": None, "at_most_one_off": None, "right_of_all": 0.0}
    shares = {"covered": met.mean(), "right_where_covered": (off[met] == 0).mean(), "at_most_one_off": (abs(off[met]) <= 1).mean(), "right_of_all": (off == 0).mean()}
    return {"points": len(found), **{name: round(float(share), 4) for name, share in shares.items()}}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("roll", nargs="+", help="folder that detour-roll or detour-get wrote. Several are scored one after the other")
    p.add_argument("traced", help="file with the traced points of the same scroll")
    args = p.parse_args(argv)
    with np.load(args.traced) as f:
        points, known, piece, scan, um = f["points"].astype(np.float32), f["way"], f["piece"], str(f["scan"]), float(f["voxel_um"])
        near, apart = float(f["near_um"]) / um, float(f["apart_um"]) / um
    for folder in args.roll:
        turns = surfaces(os.path.join(folder, "turns"))
        made_from = scan_of(turns[0], json.loads(read(turns[0], "meta.json")))
        if made_from != scan:
            raise ValueError(f"{folder} lies in the scan {made_from}, and the traced points in {scan}.")
        found = nearest_values(points, turns_of(folder, (points[:, 2].min() - 100, points[:, 2].max() + 100)), near, apart)
        print(folder, json.dumps(score(found, known, piece)), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
