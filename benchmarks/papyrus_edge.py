"""Reads off the raw CT scan how exactly surfaces follow the papyrus. It needs no answer that people made by hand.

    python benchmarks/papyrus_edge.py traced=SEGMENTS detour=strip/turns sheetwalk=WINDINGS@4 --scan SCAN
        --axis strip/umbilicus.json --heights 33280 33792

The inner side of a sheet, the one that was written on, is an edge in the scan: air in front of it, papyrus behind it. A surface
that follows its sheet exactly keeps one distance from this edge. How large the distance is says little, because every tool lays
its surfaces at a depth of its own. What counts is how much it varies from place to place.

- The first surfaces say where to look. They are cut into patches of 0.6 x 0.6 mm. A patch is used if it lies in one block of the
  scan with all its lines, so that it costs little download. With `--share` less than 1, only so many of the blocks are read, drawn at random.
- The lines run square to the patch, away from the axis. The other surfaces are judged on the same lines: where one of them lies
  within 56 µm of the first surface, the scan is read around that place.
- The brightness is averaged over the patch for each distance from the surface. The edge is where it rises most, at most 56 µm away.
- A patch counts where every surface has at least 40% of its lines and where the edge stands out clearly under each of them.

The spread is the width of the middle half of all distances, divided by 1.349. That is their standard deviation if they scatter
like a bell curve, and the few that are far off don't count. If the edge lay anywhere by chance, the spread would be 42 µm.
"""

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy import ndimage as ndi

from detour.axis import load_axis
from detour.lines import UNIT
from detour.numbered import Surfaces, surface, surfaces
from detour.slabs import voxel_size
from detour.volume import Prediction, View

WIDE, NEAR = 600.0, 56.0  # µm: the side of a patch, and how far apart two surfaces may lie that stand for the same sheet
REACH, WITHIN = 10, 6  # steps of UNIT on both sides of a surface: how far the scan is read, and where the edge is looked for
RISE, RANGE = 5.0, 20.0  # grey levels: how much brighter a clear edge gets in one step, and its line from the darkest to the brightest place
SEEN = 0.4  # share of a patch's lines that every surface must have
STEPS = np.arange(-REACH, REACH + 1.0)


def folders(path: str) -> list[str]:
    """The tifxyz folders of a set: one, those in a folder, or those that a text file lists, one in each line."""
    if not path.endswith(".txt"):
        return surfaces(path)
    with open(path) as f:
        return f.read().split()


def patches(grid, um: float) -> np.ndarray:
    """A surface cut into patches: patches x points x xyz, NaN where a point is missing."""
    apart = np.nanmedian(np.linalg.norm(np.diff(grid, axis=1), axis=-1)) * um
    side = max(round(WIDE / apart), 2)
    rows, columns = grid.shape[0] // side, grid.shape[1] // side
    cut = grid[: rows * side, : columns * side].reshape(rows, side, columns, side, 3).swapaxes(1, 2).reshape(-1, side**2, 3)
    return cut[np.isfinite(cut[..., 0]).mean(1) >= SEEN]


def outwards(points, axis) -> np.ndarray:
    """The direction square to every patch, away from the axis."""
    middle = np.nanmean(points, 1)
    off = np.nan_to_num(points - middle[:, None])
    way = np.linalg.eigh(np.einsum("kni,knj->kij", off, off))[1][..., 0]
    return way * np.sign(((middle[:, :2] - axis.at(middle[:, 2])) * way[:, :2]).sum(1, keepdims=True))


def beside(grids, points, way, near: float) -> np.ndarray:
    """How far along its line every point of the patches has to go to the nearest of the surfaces, in voxels, NaN where none lies `near`."""
    off = np.full(points.shape[:2], np.nan)
    there = np.isfinite(points[..., 0])
    places = Surfaces((np.dstack([g, g]), np.zeros(g.shape[:2], int)) for g in grids).look_up(points[there], near)[:3].T
    off[there] = ((places - points[there]) * np.broadcast_to(way[:, None], points.shape)[there]).sum(1)
    return off


def mean_lines(block, corner, view: View, points, way, off, step: float) -> np.ndarray:
    """The brightness over the patches of one block at every step from a surface, patches x steps."""
    at = points[:, :, None] + (off[..., None] + STEPS * step)[..., None] * way[:, None, None]
    index = (at / view.size - view.half)[..., ::-1] - corner
    lines = ndi.map_coordinates(block, np.moveaxis(np.nan_to_num(index), -1, 0), order=1)
    return np.where(np.isfinite(off)[..., None], lines, 0).sum(1) / np.maximum(np.isfinite(off).sum(1), 1)[:, None]


def edges(lines) -> tuple[np.ndarray, np.ndarray]:
    """Where each line gets brighter fastest, in steps from the surface, and whether that is a clear edge."""
    rise = np.diff(lines, axis=1)
    middle = STEPS[:-1] + 0.5
    inside = np.flatnonzero(np.abs(middle) < WITHIN)
    k, row = inside[rise[:, inside].argmax(1)], np.arange(len(rise))
    before, top, after = rise[row, k - 1], rise[row, k], rise[row, k + 1]
    bend = 2 * top - before - after
    aside = np.where(bend > 1e-6, (after - before) / 2 / np.maximum(bend, 1e-6), 0).clip(-0.5, 0.5)  # the top of a parabola through the three
    return middle[k] + aside, (top >= RISE) & (np.ptp(lines, axis=1) >= RANGE)


def spread(values) -> float:
    return float(np.subtract(*np.percentile(values, [75, 25])) / 1.349)


def read_lines(scan: Prediction, um: float, sets: dict, axis, heights, share: float = 1.0, seed: int = 0) -> dict[str, np.ndarray]:
    """The mean line of every patch between two heights under each of the surfaces, and how many of the patch's lines it has, in the last column."""
    level = max(round(np.log2(UNIT / um)), 0)
    view, step = View.of(scan, level, level, 1.0), UNIT / um
    low, high = heights
    grids = {}
    for name, (path, scale) in sets.items():
        found = (surface(p, scale, (low - WIDE / um, high + WIDE / um)) + (scale - 1) / 2 for p in folders(path))  # the middle of a coarse voxel is not that of its first fine one
        grids[name] = [grid for grid in found if np.isfinite(grid[..., 0]).any()]
    first = next(iter(grids))
    cut = {}
    for grid in grids[first]:
        z = grid[..., 2:]
        between = np.where((z >= low) & (z <= high), grid, np.nan)  # the rows of a surface may run across the heights
        for patch in patches(between, um) if min(grid.shape[:2]) > 1 else ():
            cut.setdefault(len(patch), []).append(patch)
    found = {name: [] for name in sets}
    rng = np.random.default_rng(seed)
    for points in map(np.array, cut.values()):
        way = outwards(points, axis)
        far = np.abs(way) * (NEAR / um + REACH * step) + 2 * view.size
        ends = [(end / view.size - view.half)[:, ::-1] // view.chunks for end in (np.nanmin(points, 1) - far, np.nanmax(points, 1) + far)]
        whole = (ends[0] == ends[1]).all(1)
        blocks, of = np.unique(ends[0][whole].astype(int), axis=0, return_inverse=True)
        taken = rng.random(len(blocks)) < share
        points, way, of = (a[taken[of.ravel()]] for a in (points[whole], way[whole], of.ravel()))
        if not len(points):
            continue
        off = {name: np.where(np.isfinite(points[..., 0]), 0.0, np.nan) if name == first else beside(grids[name], points, way, NEAR / um) for name in sets}

        def read(b, points=points, way=way, of=of, off=off, blocks=blocks):
            here, corner = np.flatnonzero(of == b), blocks[b] * view.chunks
            block = view.read(tuple((int(c), int(c + n)) for c, n in zip(corner, view.chunks))).astype(np.float32)
            return here, {name: mean_lines(block, corner, view, points[here], way[here], off[name][here], step) for name in sets}

        lines = {name: np.zeros((len(points), len(STEPS) + 1)) for name in sets}
        with ThreadPoolExecutor(4) as pool:
            for here, some in pool.map(read, np.unique(of)):
                for name in sets:
                    lines[name][here, :-1] = some[name]
        for name in sets:
            lines[name][:, -1] = np.isfinite(off[name]).mean(1)
            found[name].append(lines[name])
    return {name: np.concatenate(some) if some else np.zeros((0, len(STEPS) + 1)) for name, some in found.items()}


def judge(lines: dict[str, np.ndarray]) -> tuple[int, dict[str, dict]]:
    """How many patches count, and for each of the surfaces the middle of its distances to the edge, their spread, both in µm, and the share of patches it has."""
    seen = {name: some[:, -1] >= SEEN for name, some in lines.items()}
    found = {name: edges(some[:, :-1]) for name, some in lines.items()}
    counts = np.all([seen[name] & found[name][1] for name in lines], 0)
    if counts.sum() < 2:
        raise ValueError("Too few patches have a clear edge under all of the surfaces.")
    rows = {}
    for name in lines:
        at = found[name][0][counts] * UNIT
        rows[name] = {"distance": float(np.median(at)), "spread": spread(at), "has": float(seen[name].mean())}
    return int(counts.sum()), rows


def named(text: str) -> tuple[str, tuple[str, float]]:
    """NAME=PATH or NAME=PATH@SCALE."""
    name, _, path = text.partition("=")
    path, _, scale = path.partition("@")
    if not path:
        raise argparse.ArgumentTypeError(f"{text} is not NAME=PATH")
    return name, (path, float(scale or 1))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("sets", nargs="+", type=named, metavar="NAME=PATH", help="surfaces: a tifxyz folder, a folder of them, or a text file that lists some; PATH@4 if they lie in the voxels of a level of the scan that is 4 times as coarse")
    p.add_argument("--scan", required=True, help="the CT scan in whose voxels the surfaces lie")
    p.add_argument("--axis", required=True, help="umbilicus.json with the axis of the roll in the same voxels")
    p.add_argument("--heights", type=float, nargs="+", required=True, metavar="Z", help="pairs of heights between which the surfaces are judged, in voxels")
    p.add_argument("--voxel-um", type=float, help="size of the scan's voxels, if its name does not say it")
    p.add_argument("--share", type=float, default=1.0, help="share of the scan's blocks to read, drawn at random")
    args = p.parse_args(argv)
    if len(args.heights) % 2:
        p.error("--heights needs pairs of heights")
    um = args.voxel_um or voxel_size(args.scan)
    scan, axis, sets = Prediction(args.scan), load_axis(args.axis), dict(args.sets)
    parts = [read_lines(scan, um, sets, axis, pair, args.share) for pair in zip(args.heights[::2], args.heights[1::2])]
    lines = {name: np.concatenate([part[name] for part in parts]) for name in sets}
    many, rows = judge(lines)
    print(f"{many:,} of {len(lines[next(iter(sets))]):,} patches count, {scan.received / 1e6:,.0f} MB of the scan were read")
    print(f"{'':16}{'has':>8}{'distance':>12}{'spread':>10}")
    for name, row in rows.items():
        print(f"{name:16}{row['has']:8.1%}{row['distance']:9.1f} µm{row['spread']:7.1f} µm")


if __name__ == "__main__":
    sys.exit(main())
