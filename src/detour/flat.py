"""The `detour-flat` command: lays surfaces flat with as little stretch as it goes, so that what is written on them comes out in its own shape and size.

A surface is kept as a grid of points, but steps on that grid are no even steps on the papyrus: where a sheet runs aslant between two
rays, or bends, its points lie further apart in one place and closer together in another. Drawn on the grid, a letter there comes out
too wide or too narrow, and an ink model sees it so. Here the grid becomes a net of small triangles, and the net is laid into the plane
so that each of them keeps its shape and size as well as its neighbours let it ("as rigid as possible": Liu and others, A Local/Global
Approach to Mesh Parameterization, 2008).

Papyrus does not stretch. Where a surface cannot be laid flat it is torn, or has slipped to another sheet, so such places count for less and
less, and the sound papyrus beside them keeps its true size.

A place in the plane, and one on the grid, is a complex number here: its column, plus its row times i.
"""

import argparse
import json
import os
import sys
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import tifffile
from numba import njit
from scipy import ndimage as ndi
from scipy.sparse.linalg import splu

from .layers import read_surface
from .numbered import read, scan_of, surfaces
from .tifxyz import surface_area, surface_name, write_surface

EVERY = 4  # rows and columns of the grid of which one is a corner of the net: 0.3 mm apart
LOOSE = 0.01  # what a triangle without papyrus weighs, against 1 for one on papyrus. It has the shape that it has on the grid
THIN = 0.01  # steps of the grid: a triangle that is less long or wide counts as one without papyrus
ROUND = 5  # points in a row and in a column whose steps say how the papyrus goes on beyond its edge
ROUNDS, STILL = 40, 0.002  # rounds at most until the net lies still: until no corner moves by more than this many steps from one to the next
AGAIN, BAD = 5, 0.1  # times that it is laid so. From the second time on a triangle counts half if its longest or shortest line is off by this share
CLOSE = 1e-6  # share of a triangle by which a place may lie outside it, so that none falls between two of them
TRUE = 0.05  # share of its length by which a line in the plane may be too long or too short and still count as true to size
TOO_SMALL = "The surface is too small to be laid flat."


@dataclass
class Net:
    """A surface laid flat. The plane has an even grid with as much between its points as there should be between those of the surface."""

    shape: tuple[int, int]  # rows and columns of the even grid that hold all papyrus
    grid: np.ndarray  # places of the net's corners on the surface's own grid
    place: np.ndarray  # and in the plane
    corners: np.ndarray  # triangles x 3, those on papyrus last
    area: np.ndarray  # of the triangles on papyrus, in squares of the grid
    stretch: np.ndarray  # how many times as long as it should be a line on each of them is in the plane, at least and at most
    before: np.ndarray  # the same on the surface's own grid

    def true(self, before: bool = False) -> float:
        """The share of the papyrus on which every line is as long as it should be, but for a share `TRUE` of its length."""
        stretch = self.before if before else self.stretch
        return float(np.average((stretch[:, 0] >= 1 - TRUE) & (stretch[:, 1] <= 1 + TRUE), weights=self.area))

    def where(self, finer: int = 1) -> np.ndarray:
        """For every point of the even grid, or of one that is so many times as fine, the row and the column of the surface's own grid
        that come to lie there, NaN where nothing does."""
        out = np.full((*((n - 1) * finer + 1 for n in self.shape), 2), np.nan, np.float32)
        _spread(self.place * finer, self.grid, self.corners, out)
        return out


@njit(cache=True)
def _spread(place, grid, corners, out):
    """Writes for every place in the plane that a triangle covers where on the grid it is. Later triangles go over earlier ones."""
    for a, b, c in corners:
        p, q, r = place[a], place[b] - place[a], place[c] - place[a]
        twice = q.real * r.imag - q.imag * r.real  # the area, below 0 where the triangle lies on its back
        if twice == 0:
            continue
        top, left = min(0.0, q.imag, r.imag) + p.imag, min(0.0, q.real, r.real) + p.real
        bottom, right = max(0.0, q.imag, r.imag) + p.imag, max(0.0, q.real, r.real) + p.real
        for y in range(max(int(np.ceil(top)), 0), min(int(np.floor(bottom)) + 1, out.shape[0])):
            for x in range(max(int(np.ceil(left)), 0), min(int(np.floor(right)) + 1, out.shape[1])):
                off = complex(x, y) - p
                v, w = (off.real * r.imag - off.imag * r.real) / twice, (q.real * off.imag - q.imag * off.real) / twice
                if min(v, w, 1 - v - w) >= -CLOSE:
                    there = (1 - v - w) * grid[a] + v * grid[b] + w * grid[c]
                    out[y, x] = there.imag, there.real


def _ways(points: np.ndarray, axis: int) -> np.ndarray:
    """For every point the way from one point to the next along this axis, as a vector: the mean over the papyrus round it, 0 where there is none."""
    steps = np.diff(points, axis=axis, append=np.nan)
    there = np.isfinite(steps)
    total, share = (ndi.uniform_filter(np.where(there, part, 0), (ROUND, ROUND, 1)) for part in (steps, 1.0))
    return np.where(share > 0.5 / ROUND**2, total / np.maximum(share, 0.5 / ROUND**2), 0)


def read_at(values: np.ndarray, where: np.ndarray) -> np.ndarray:
    """What a surface holds at places between its points, which `Net.where` gives. `values` are its points (rows x columns x xyz) or marks at
    them (rows x columns, true or false).

    A place whose nearest point is none of the papyrus is none either, so holes neither grow nor shrink. At an edge the papyrus goes on from its
    nearest point as evenly as it came there. A mark is that of the nearest point.
    """
    some = np.isfinite(where[..., 0])
    row, column = where[some].T.astype(float)
    near = np.rint(row).astype(int), np.rint(column).astype(int)
    found = values[near]
    if values.dtype != bool:
        between = np.stack([ndi.map_coordinates(part, (row, column), np.float32, 1, mode="nearest") for part in np.moveaxis(values, -1, 0)], -1)
        beyond = found + sum(_ways(values, k)[near] * (at - near[k])[:, None] for k, at in enumerate((row, column)))
        found = np.where(np.isfinite(between), between, beyond)
    out = np.full((*where.shape[:2], *values.shape[2:]), False if values.dtype == bool else np.nan, found.dtype)
    out[some] = found
    return out


def _corners(points: np.ndarray, rows: np.ndarray, columns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Where in space the corners of a net in these rows and columns lie, and the share of each of its cells that is papyrus.

    A corner beside the papyrus lies where that would come to if it went on from its nearest point as it came there, so that a cell
    which holds only an edge of it has the right shape too. NaN for a corner further away.
    """
    near = ndi.distance_transform_edt(np.isnan(points[..., 0]), return_distances=False, return_indices=True)[:, rows[:, None], columns]
    off = rows[:, None] - near[0], columns - near[1]
    places = points[near[0], near[1]] + sum(_ways(points, k)[near[0], near[1]] * off[k][..., None] for k in (0, 1))
    places[np.maximum(abs(off[0]), abs(off[1])) > EVERY] = np.nan
    whole = np.isfinite(points[..., 0]) * 1.0
    whole = np.minimum(np.minimum(whole[1:, 1:], whole[1:, :-1]), np.minimum(whole[:-1, 1:], whole[:-1, :-1]))
    held = np.add.reduceat(np.add.reduceat(whole, rows[:-1], 0), columns[:-1], 1)
    return places, held / np.outer(np.diff(rows), np.diff(columns))


def _sides(places: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """For every triangle the length of its first side, and how far along that side and how far off it the third corner lies."""
    first, second = (places[corners[:, k]] - places[corners[:, 0]] for k in (1, 2))
    long = np.linalg.norm(first, axis=1)
    along = (first * second).sum(1) / long
    return np.stack([long, along, np.sqrt(np.maximum((second**2).sum(1) - along**2, 0))])


def lay_flat(points: np.ndarray, spacing: float) -> Net:
    """Lays a surface (rows x columns x xyz, NaN where there is none) into the plane, its rows level on the whole. `spacing` is what should lie
    between two points."""
    rows, columns = (np.unique(np.r_[0:n:EVERY, n - 1]) for n in points.shape[:2])
    if min(len(rows), len(columns)) < 2:
        raise ValueError(TOO_SMALL)
    grid, corner = (1j * rows[:, None] + columns).ravel(), np.arange(len(rows) * len(columns)).reshape(len(rows), len(columns))
    a, b, c, d = (part.ravel() for part in (corner[:-1, :-1], corner[:-1, 1:], corner[1:, :-1], corner[1:, 1:]))
    corners = np.r_[np.c_[a, b, c], np.c_[d, c, b]]
    places, held = _corners(points.astype(float) / spacing, rows, columns)
    held = np.tile(held.ravel(), 2)
    with np.errstate(invalid="ignore", divide="ignore"):
        sides = _sides(places.reshape(-1, 3), corners)
        there = (held > 0) & (sides[0] > THIN) & (sides[2] > THIN)
    if not there.any():
        raise ValueError(TOO_SMALL)
    order = np.argsort(there, kind="stable")
    corners, sides, there, held = corners[order], sides[:, order], there[order], held[order]
    long, along, off = np.where(there, sides, _sides(np.c_[grid.real, grid.imag], corners))
    area = long * off / 2 * np.where(there, held, LOOSE)
    # applied to the places of all corners, `slope` gives how they change along the first side of every triangle, less i times how
    # they change square to it: the direction of this number is the way in which the triangle lies turned in the plane
    weights = np.r_[-1 / long - 1j * (along / long - 1) / off, 1 / long + 1j * along / long / off, -1j / off]
    slope = sp.csr_matrix((weights, (np.tile(np.arange(len(corners)), 3), corners.T.ravel())), (len(corners), len(grid)))

    def stretch(place):
        mean, apart = np.abs(slope @ place) / 2, np.abs(slope.conj() @ place) / 2
        return np.c_[mean - apart, mean + apart]

    free, place = slope[:, 1:], grid - grid[0]  # the first corner stays where it is
    for again in range(AGAIN):
        # papyrus does not stretch: what will not lie flat is a tear, or a jump to another sheet, and must not pull at what lies beside it
        off = abs(stretch(place) - 1).max(1) if again else 0
        pull = free.conj().T @ sp.diags(area / (1 + (off / BAD) ** 2))
        solve = splu((pull @ free).tocsc().real.copy(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options={"SymmetricMode": True}).solve
        for _ in range(ROUNDS):
            turned = free @ place[1:]
            right = pull @ (turned / np.maximum(np.abs(turned), THIN))
            last, place = place, np.r_[0, solve(np.c_[right.real, right.imag]) @ [1, 1j]]
            if np.abs(place - last).max() <= STILL:
                break

    first, second = corners[there, :2].T  # the two lie in one row, but not always in the order of its columns
    along = np.sum((place[second] - place[first]) * np.sign((grid[second] - grid[first]).real))
    place *= along.conjugate() / abs(along)
    low, high = (complex(end(place.real), end(place.imag)) for end in (np.min, np.max))
    net = Net((int((high - low).imag) + 2, int((high - low).real) + 2), grid, place - low, corners, area[there], stretch(place)[there], stretch(grid)[there])
    seen = read_at(np.isfinite(points[..., 0]), net.where())
    (top, bottom), (left, right) = (np.flatnonzero(seen.any(k))[[0, -1]].tolist() for k in (1, 0))
    net.place -= complex(left, top)
    net.shape = bottom - top + 1, right - left + 1
    return net


def laid_flat(points: np.ndarray, filled: np.ndarray | None, spacing: float) -> tuple[np.ndarray, np.ndarray | None, Net]:
    """A surface and the marks at its points, if it has any, on the even grid of the plane, and the net that brought them there."""
    net = lay_flat(points, spacing)
    where = net.where()
    return read_at(points, where), None if filled is None else read_at(filled, where), net


def flatten(path: str, out: str) -> tuple[str, float, float]:
    """Writes a surface, here or on the web, laid flat into the folder `out`. Returns its name, and how much of it is true to size and was before."""
    meta, (points, spacing) = json.loads(read(path, "meta.json")), read_surface(path)
    marks, name, scan = os.path.join(path, "filled.tif"), surface_name(path), scan_of(path, meta)
    points, filled, net = laid_flat(points, tifffile.imread(marks) > 0 if os.path.exists(marks) else None, spacing)
    more = {key: meta[key] for key in ("turn", "missing_cm2") if key in meta}
    if scan:
        more["coordinates"] = {"volume_uuid": scan, "scale_factor": 1.0}
    um = (meta["area_cm2"] / meta["area_vx2"]) ** 0.5 * 1e4 * meta.get("coordinates", {}).get("scale_factor", 1) if {"area_cm2", "area_vx2"} <= set(meta) else None
    write_surface(
        points,
        os.path.join(out, name),
        spacing,
        "detour-flat",
        meta.get("target_volume", ""),
        1.0,
        um,
        surface_area(points, 2),
        packed="zlib",
        filled=filled,
        true_to_size=round(net.true(), 4),
        **more,
    )
    return name, net.true(), net.true(before=True)


def run(args) -> Iterator[tuple[str, float, float]]:
    found = [path for given in args.surfaces for path in surfaces(given)]
    if len({surface_name(path) for path in found}) < len(found):
        raise ValueError("Two of the surfaces have the same name. Give their folders one by one, with an --out for each.")
    with ProcessPoolExecutor(min(args.workers, len(found))) as pool:
        yield from pool.map(flatten, found, [args.out] * len(found))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="detour-flat", description="Lay surfaces flat, so that what is written on them has its true shape and size.")
    p.add_argument("surfaces", nargs="+", help="tifxyz folders, or folders of them such as the turns that detour-roll writes")
    p.add_argument("-o", "--out", required=True, help="folder for the flat surfaces, each under its own name")
    p.add_argument("--workers", type=int, default=os.cpu_count() or 1, help="surfaces at the same time (default: one for every processor)")
    args = p.parse_args(argv)
    try:
        for name, now, before in run(args):
            print(f"{name}: {now:.0%} of it within {TRUE:.0%} of its true size, {before:.0%} before", flush=True)
    except (ValueError, OSError, KeyError) as e:
        print(f"detour-flat: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
