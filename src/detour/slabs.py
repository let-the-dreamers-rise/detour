"""Slabs: a scroll cut into pieces of 19 mm of height, each small enough to have all its turns counted at once.

Every line of the surface map in a slab gets its turn by one exact optimisation. Where sheets touch, a slab can still lose a
turn. What the other slabs say about that comes in later, as a weak hint and as links across the borders.
"""

import argparse
import os
import re
from dataclasses import dataclass, replace

import numpy as np

from .axis import Axis, load_axis
from .barcode import HIGH, SURE, place, strip_codes
from .between import BACKWARDS, BEYOND, Judge, Pairs, in_the_open, read_between
from .fibres import Fibres
from .lines import BLOCK, UNIT, Lines, Ring, find_lines
from .rays import KNOT, Rays
from .sense import once_round
from .turns import number_in_parts
from .volume import Prediction, View

SPACE = 8  # units between rows
ROWS = 256  # rows of a slab
PART = 128  # rows of the parts that are counted first; a rest at the top with fewer is added to the slab below
FINE = 4  # radii are kept in two bytes, in steps of 1 / FINE of a unit, which is as fine as lines are found
LINK = 62.5  # what it costs to part two patches by a turn, for every fully trusted link between them
FIBRE = 150.0  # what it costs to part two patches by a turn, for every ray that fibres cross on both
HINT = 0.15  # what it costs to be a turn off what the other slabs say, for every line of a patch
SCALE = 4.0  # costs are rounded to 1 / SCALE


@dataclass
class Scroll:
    """A surface map and the scan it was made from, with lengths in units of `UNIT` micrometres."""

    map: View
    scan: View
    axis: Axis | None  # None until it is found
    pace: float  # voxels of the scan in one unit
    finer: int  # voxels of the scan along one of the map's finest level
    fibres: Fibres | None = None  # a map of the papyrus fibres, where the count is to follow them, too


def voxel_size(name: str) -> float | None:
    """Micrometres in a voxel, from the published name of a scan, such as 20250728140407-9.362um-1.2m-113keV-masked.zarr."""
    found = re.search(r"-(\d+(?:\.\d+)?)um-", os.path.basename(name.rstrip("/")))
    return float(found[1]) if found else None


def _nearest_level(volume: Prediction, start: int, um: float, wanted: float) -> View:
    """The level whose voxels come nearest to `wanted` micrometres; one of level 0 holds 2 ** `start` voxels of the scan on each side."""
    depth = max(round(np.log2(wanted / um)), start)
    volume.meta(depth - start)
    return View.of(volume, depth - start, depth, UNIT / um)


def scroll_options(p: argparse.ArgumentParser):
    """Adds the two files of a scroll that every command which works on a whole roll asks for."""
    by_hand = "OME-Zarr surface prediction of a whole scroll, which needs --scan: a folder, an https:// address or s3://bucket/key"
    p.add_argument("map", metavar="scroll", help=f"name of a scroll in the scroll team's catalog, such as PHerc0139, or an {by_hand}")
    p.add_argument("--scan", help="the CT scan that the prediction was made from")


def open_scroll(map_path: str, scan_path: str, axis_path: str | None = None, um: float | None = None) -> Scroll:
    um = um or voxel_size(scan_path)
    if not um or um <= 0:
        raise ValueError("The scan's name does not say how large its voxels are. Give their size with --voxel-um.")
    surfaces, scan = Prediction(map_path), Prediction(scan_path)
    named = re.search(r"-L(\d)\b", os.path.basename(surfaces.path))
    start = int(named[1]) if named else 0
    if any(abs(m * 2**start - s) >= 2 ** (start + 1) for m, s in zip(surfaces.shape, scan.shape)):
        raise ValueError(
            f"The map {surfaces.shape} (level {start}) and the scan {scan.shape} fill different boxes. Use the scan the map was made from."
        )
    pace = UNIT / um
    axis = load_axis(axis_path, pace) if axis_path else None
    return Scroll(_nearest_level(surfaces, start, um, UNIT), _nearest_level(scan, 0, um, 2 * UNIT), axis, pace, 2**start)


def slab_heights(scroll: Scroll, low: float | None = None, high: float | None = None) -> list[np.ndarray]:
    """Heights of the rows of every slab between two heights, or wherever the axis is known, in units."""
    low = max(scroll.axis.z[0] if low is None else low, 0)
    high = min(scroll.axis.z[-1] if high is None else high, scroll.map.shape[0] * scroll.map.size)
    mm = max(high - low, 0) * UNIT / 1000
    rows = int(max(high - low, 0) / SPACE) // BLOCK * BLOCK
    if rows < HIGH:
        raise ValueError(f"The heights asked for hold {mm:.1f} mm of the map. At least {HIGH * SPACE * UNIT / 1000:.1f} mm are needed.")
    cuts = list(range(ROWS, rows, ROWS))
    if cuts and rows - cuts[-1] < PART:
        cuts.pop()
    return np.split(low + SPACE * np.arange(rows, dtype=float), cuts)


def reach(scroll: Scroll, heights) -> float:
    """Distance from the axis within which nearly all of the map lies, seen on its coarsest level."""
    view, z = scroll.map, np.asarray(heights)[::16]
    while coarser := view.coarser():
        view = coarser
    plane, first = np.unique(np.clip(z / view.size, 0, view.shape[0] - 1).astype(int), return_index=True)
    k, y, x = np.nonzero(view.read(((0, 0), (0, view.shape[1]), (0, view.shape[2])), planes=plane))
    if not len(k):
        raise ValueError("The map is empty at these heights.")
    centre = scroll.axis.at(z[first])[k]
    return float(np.percentile(np.hypot((x + 0.5) * view.size - centre[:, 0], (y + 0.5) * view.size - centre[:, 1]), 99.9)) + 2 * view.size


@dataclass
class Slab:
    """The lines at some heights and what is known about the turns between them."""

    ring: Ring
    pairs: Pairs  # patches that follow each other, with the readings named `names`
    up: np.ndarray  # what a pair costs on every ray when it lies more than 0, 1, 2 and 3 turns apart
    down: np.ndarray  # and when it lies less than that apart
    fibres: tuple | None = None  # patches that fibres tie together, see `fibres.tied`

    @classmethod
    def read(cls, scroll: Scroll, rays: Rays, heights, judge: Judge, names, light, workers: int) -> "Slab | None":
        """Finds the lines on the rays and reads what lies between them; None where no two lines follow each other.

        `names` are the readings to keep, and `light` is called with the lines for the brightness of air and of papyrus. Lines
        that lie outside the papyrus are left in no patch.
        """
        lines = find_lines(scroll.map, rays, heights, r1=rays.length - BEYOND - KNOT, workers=workers)
        lines.radius = (np.round(lines.radius * FINE) / FINE).astype(np.float32)
        ring = Ring.of(lines, rays) if len(lines.radius) else None
        if ring is None or not len(ring.order()[0]):
            return None
        pairs = read_between(ring, scroll.scan, rays, *light(lines), workers=workers)
        slab = cls(ring, pairs.only(names), *judge.costs(pairs, judge.odds(pairs, ring)))
        slab = slab.without(in_the_open(pairs, ring))
        return slab if len(slab.pairs.inner) else None

    def without(self, gone: np.ndarray) -> "Slab":
        """The same slab with these patches (true or false for each) empty and nothing known about them."""
        ring, p = self.ring, self.pairs

        def kept(a, b, *more):
            q = ~(gone[a] | gone[b])
            return tuple(v[..., q] for v in (a, b, *more))

        *pairs, up, down = kept(p.inner, p.outer, p.rays, p.readings.T, self.up, self.down)
        patch = np.where((ring.patch >= 0) & gone[ring.patch], -1, ring.patch)
        ring = replace(ring, patch=patch, links=kept(*ring.links), seam=kept(*ring.seam))
        return Slab(ring, Pairs(*pairs[:3], pairs[3].T, p.names), up, down, self.fibres and kept(*self.fibres))

    def arrays(self) -> dict:
        r, p = self.ring, self.pairs
        out = {"count": r.lines.count, "radius": np.round(r.lines.radius * FINE).astype(np.uint16), "heights": r.lines.heights}
        out |= {"patch": r.patch, "patches": r.patches, "row": r.row, "col": r.col}
        out |= {f"link{k}": v for k, v in enumerate(r.links)} | {f"seam{k}": v for k, v in enumerate(r.seam)}
        out |= {"inner": p.inner, "outer": p.outer, "rays": p.rays, "readings": p.readings.astype("f2"), "names": p.names}
        return out | {"up": self.up.astype("f4"), "down": self.down.astype("f4")}

    @classmethod
    def of(cls, v: dict) -> "Slab":
        """The slab whose `arrays` these are."""
        lines = Lines(v["count"], v["radius"].astype(np.float32) / FINE, v["heights"])
        links, seam = (tuple(v[f"{name}{k}"] for k in range(3)) for name in ("link", "seam"))
        ring = Ring(lines, v["patch"], int(v["patches"]), v["row"], v["col"], links, seam)
        return cls(ring, Pairs(v["inner"], v["outer"], v["rays"], v["readings"], v["names"].tolist()), v["up"], v["down"])

    def wishes(self, seam: int | None):
        """All evidence as `turns.number` takes it, and which of it are links from ray to ray and from row to row.

        Without `seam` nothing is said of the way from the last ray to ray 0.
        """
        (a, b, w), p = self.ring.links, self.pairs
        parts = [(a, b, np.zeros(len(a), int), LINK * w, LINK * w, np.ones(len(a), bool))]
        if seam is not None:
            a, b, w = self.ring.seam
            parts.append((a, b, np.full(len(a), seam), LINK * w, LINK * w, np.ones(len(a), bool)))
        for turn, (up, down) in enumerate(zip(self.up, self.down)):
            k = np.flatnonzero((up > 0) | (down > 0))
            parts.append((p.inner[k], p.outer[k], np.full(len(k), turn), up[k] * p.rays[k], down[k] * p.rays[k], np.zeros(len(k), bool)))
        if self.fibres:
            a, b, passed, weight = self.fibres if seam is not None else (v[self.fibres[2] == 0] for v in self.fibres)
            parts.append((a, b, (seam or 0) * passed.astype(int), FIBRE * weight, FIBRE * weight, np.zeros(len(a), bool)))
        return [np.concatenate(v) for v in zip(*parts)]

    def count(self, seam: int, workers: int = 4, watch=None, begun=None) -> tuple[np.ndarray, np.ndarray]:
        """The turn of every patch by the evidence of this slab alone, and what each of its `wishes` carries. The innermost turn found is 0.

        For `watch` and `begun` see `number_in_parts`.
        """
        (*wishes, link), row, col = self.wishes(seam), self.ring.row, self.ring.col
        parts = [row // PART * 8 + col // 180, col // 360]
        turn, flow = number_in_parts(self.ring.patches, *wishes, parts, link, threads=workers, scale=SCALE, watch=watch, begun=begun)
        return turn - turn[self.pairs.inner].min(), flow

    def winding(self) -> np.ndarray:
        """What lies outside a sheet and is that sheet again, one way round back and one way round further on, and all that lies outside one."""
        (a, b, w), (c, d, v), p = self.ring.links, self.ring.seam, self.pairs
        over = np.arange(len(self.up) + 1)[:, None] - np.arange(len(self.up))
        costs = (np.maximum(over, 0) @ self.up + np.maximum(-over, 0) @ self.down) * p.rays
        return once_round(self.ring.patches, (a, b, LINK * w), (c, d, LINK * v), p.inner, p.outer, costs, BACKWARDS * p.rays)

    def codes(self, turn: np.ndarray, seam: int, high: int = HIGH) -> np.ndarray:
        """The strip's readings at every place, by this count, for every `high` rows."""
        p, r = self.pairs, self.ring
        ray, wide = r.spans()
        small = np.where(wide[p.inner] <= wide[p.outer], p.inner, p.outer)  # of two blocks that share rays, one lies in the other
        step, rows = turn[p.outer] - turn[p.inner], len(r.lines.heights)
        return strip_codes(p.readings, p.rays, turn[p.inner], step, r.row[small], ray[small], wide[small], rows, seam, high)

    def sizes(self) -> np.ndarray:
        """How many lines each patch holds."""
        return np.bincount(self.ring.patch[self.ring.patch >= 0], minlength=self.ring.patches)

    def corrected(self, turn: np.ndarray, short: np.ndarray, sure: np.ndarray, seam: int):
        """The count put right by the turns it is `short` of at every place, and as hints where that is certain.

        A hint is a patch, its turn, and what it costs to be a turn off.
        """
        lines = self.sizes()
        at = np.clip(place(turn, self.ring.col, seam), 0, len(short) - 1)
        turn = turn + np.where(turn >= 0, short[at], short[0])
        k = np.flatnonzero((sure[at] >= SURE) & (lines > 0))
        return turn, (k, turn[k], HINT * lines[k])
