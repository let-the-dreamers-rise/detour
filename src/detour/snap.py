"""The `detour-snap` command: sets surfaces onto their papyrus, by the edge of the sheet that the CT scan itself shows.

However a surface was made, it waves to and fro beside its sheet by a few hundredths of a millimetre. In the scan the sheet has an
edge: where the gap before it ends, the brightness rises steeply. That edge is looked for beside every place of a surface, first
over a wide patch and then closer by, and the surface is moved along its normals until it keeps one distance from it, the one that
it has on the whole already. Where the scan shows no edge near by, the surface stays where it is.

Neighbouring turns pass through the same parts of the scan, so all surfaces are read side by side, band after band down the
scroll. What a band gave is kept in the folder `work` until all surfaces are written, so a run that was stopped goes on from there.
"""

import argparse
import os
import sys
import time
import zlib
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from numba import njit
from scipy.ndimage import gaussian_filter, map_coordinates

from .layers import (
    Flat,
    brightness,
    filled_in,
    prepared,
    read_surface,
    rows_between,
    scan_options,
    write_changed,
)
from .volume import Prediction, web_address
from .work import Work

UM = 19.2  # micrometres per voxel of the scan's level that is read: half of it sets hardly better, and is eight times as much to download
EACH = 96.0  # micrometres on each side of the small squares of a surface beside each of which the mean brightness is taken
FINE = 9.6  # micrometres from one depth to the next
REACH = 56.0  # micrometres to each side of where the edge lies on the whole within which it is looked for, and by which a surface moves at most
OFF = 40.0  # micrometres to each side of the surface within which it has to lie on the whole
CLOSE = 24.0  # micrometres to each side of the edge of the wide patch within which that of the small one is looked for
DEPTHS = np.arange(-11, 12) * FINE  # along the normals, which point at the reader: as far as all of these reach together
WIDE, NEAR = 3.0, 1.2  # squares over which the brightness is evened out for the wide patch and for the small one
EVEN, LAST = 2.0, 1.0  # squares over which the edges that they give are evened out
CLEAR = 0.05  # share of the step from gap to papyrus by which the brightness has to rise from one depth to the next at a clear edge
MOST = 7.0  # times as steep as that: what is steeper still counts no more
KNOWN = 0.6  # mean weight of the small patches from which on they alone say where the edge lies
HELD = 0.2  # mean weight of the wide patches from which on a surface goes all the way to its edge. With less it goes less far
SOME = 0.1  # share of a surface that has to have a clear edge, or it stays as it is
HIGH, LONG = 24, 96  # rows and columns of squares that are read together
MARGIN, BAND = 24, 192  # rows of squares that are worked out together, and those above and below that are needed for it
BESIDE = 6  # rows of points above and below a part of a surface that its normals need


@njit(cache=True, nogil=True)
def _add_up(block, low, points, normal, depths, wide, total, held):
    """Adds the brightness at every depth beside each pixel to the square of `wide` x `wide` pixels that it lies in, and counts the pixels there."""
    for i in range(points.shape[0]):
        for j in range(points.shape[1]):
            if not np.isfinite(points[i, j, 0]):
                continue
            held[i // wide, j // wide] += 1
            for k in range(len(depths)):
                x = points[i, j, 0] + depths[k] * normal[i, j, 0] - low[0]
                y = points[i, j, 1] + depths[k] * normal[i, j, 1] - low[1]
                z = points[i, j, 2] + depths[k] * normal[i, j, 2] - low[2]
                total[i // wide, j // wide, k] += brightness(block, x, y, z)


def _steepest(rise: np.ndarray, about: np.ndarray, within: float) -> tuple[np.ndarray, np.ndarray]:
    """The depth near the one given for every square at which the brightness rises most, to a fraction of a step, and how much it does there."""
    rise = np.where(np.abs(DEPTHS - about[..., None]) <= within, rise, -np.inf)
    at = np.clip(rise.argmax(-1), 1, len(DEPTHS) - 2)
    before, here, after = (np.take_along_axis(rise, (at + k)[..., None], -1)[..., 0] for k in (-1, 0, 1))
    bend = 2 * here - before - after
    top = np.isfinite(bend) & (bend > 0)
    part = np.where(top, np.where(top, after - before, 0) / (2 * np.where(top, bend, 1)), 0)
    return DEPTHS[at] + np.clip(part, -0.5, 0.5) * FINE, here


def _evened(values: np.ndarray, weight: np.ndarray, wide: float) -> tuple[np.ndarray, np.ndarray]:
    """The mean of the values round every square, near and heavy ones counting most, and the mean weight there."""
    total = gaussian_filter(weight, wide, truncate=3)
    return gaussian_filter(values * weight, wide, truncate=3) / np.maximum(total, 1e-9), total


def edges(bright: np.ndarray, share: np.ndarray) -> np.ndarray:
    """Where the edge of the papyrus lies beside every square of a surface, in micrometres along its normals, how well the scan shows it round
    there (from 0, not at all, to 1), and how clear it is at the square itself (from 0, not clear, to `MOST`).

    `bright` holds the brightness at every depth beside each square, and `share` how much of the square is papyrus. All three are given twice:
    for the edge that faces the reader, and for the one on the other side, on which a surface can lie as well.
    """
    out = np.zeros((3, 2, *share.shape), np.float32)
    if not share.any():
        return out
    gap, papyrus = np.percentile(bright[share > 0], (5, 95))
    clear = max(CLEAR * (papyrus - gap), 1e-3)
    rises = []
    for wide in (WIDE, NEAR):
        held = gaussian_filter(share, wide, truncate=3)
        even = gaussian_filter(bright * share[..., None], (wide, wide, 0), truncate=3) / np.maximum(held, 1e-6)[..., None]
        rises.append(np.gradient(even, axis=-1))
    for k, side in enumerate((-1, 1)):
        middle = np.full(share.shape, DEPTHS[np.where(np.abs(DEPTHS) <= OFF, np.tensordot(share, side * rises[0], 2), -np.inf).argmax()])
        at, steep = _steepest(side * rises[0], middle, REACH)
        first, known = _evened(at, np.clip(steep / clear - 1, 0, MOST) * (share > 0), EVEN)
        first = np.where(known > 1e-4, first, middle)
        out[1, k] = np.minimum(known / HELD, 1)
        at, steep = _steepest(side * rises[1], first, CLOSE)
        out[2, k] = np.clip(steep / clear - 1, 0, MOST) * (share > 0)
        second, known = _evened(at, out[2, k], LAST)
        known = np.minimum(known / KNOWN, 1)
        out[0, k] = known * second + (1 - known) * first
    return out


class Surface:
    """A surface cut into small squares, and the brightness beside those of the band that is being worked out."""

    def __init__(self, path: str, level: int, um: float, heights: tuple[float, float] | None):
        points, self.spacing = read_surface(path)
        self.path, self.level, self.voxel, self.rows = path, level, um / 2**level, rows_between(points, heights, path)
        self.wide, self.depths = max(round(EACH / um), 1), (DEPTHS / um).astype(np.float32)
        self.pixels = Flat(points[self.rows], self.spacing, level).shape
        self.shape = tuple(-(-n // self.wide) for n in self.pixels)
        self.mark = zlib.crc32(points[self.rows])
        self.held = points[self.rows].copy() if web_address(path) else None  # they would have to be downloaded again
        self.share = np.zeros((min(self.shape[0], BAND) + 2 * MARGIN, self.shape[1]), np.float32)
        self.bright = np.zeros((*self.share.shape, len(DEPTHS)), np.uint8)

    def points(self) -> np.ndarray:
        """All points. Those of a surface on this computer are read anew each time, since a whole scroll of them takes much room."""
        return read_surface(self.path)[0][self.rows] if self.held is None else self.held

    def begin(self, top: int, first: int):
        """Turns to the band whose first row is `top`. The squares above the row `first` have been read with the band before it."""
        held = first - top + MARGIN if top else 0
        for kept in (self.share, self.bright):
            kept[:held] = kept[BAND : BAND + held].copy()
            kept[held:] = 0
        self.top, step = top, 2**self.level / self.spacing
        if first < self.shape[0]:
            above = max(int(first * self.wide * step) - BESIDE, 0)
            self.flat = Flat(self.points()[above : int((top + BAND + MARGIN) * self.wide * step) + BESIDE + 2], self.spacing, self.level)
            self.above = above / step

    def take(self, scan: Prediction, row: int, col: int):
        """Reads the brightness beside the squares of one part."""
        rows, cols = (np.arange(at * self.wide, min((at + many) * self.wide, n)) for at, many, n in zip((row, col), (HIGH, LONG), self.pixels))
        found = self.flat.around(scan, rows - self.above, cols, self.depths)
        if found is None:
            return
        held = np.zeros([-(-len(n) // self.wide) for n in (rows, cols)], np.float32)
        total = np.zeros((*held.shape, len(DEPTHS)), np.float32)
        _add_up(*found, self.depths, self.wide, total, held)
        down = row - self.top + MARGIN
        here = np.s_[down : down + len(held), col : col + held.shape[1]]
        self.bright[here] = np.rint(total / np.maximum(held, 1)[..., None])
        self.share[here] = held / self.wide**2 * self.bright[here].all(-1)  # where the scan ends it is 0, which would look like an edge

    def settle(self) -> np.ndarray:
        """What `edges` finds beside the squares of the band, once they and those in its margins have been read."""
        found = edges(self.bright.astype(np.float32), self.share)[:, :, MARGIN : MARGIN + min(BAND, self.shape[0] - self.top)]
        return np.round(found, 1).astype(np.float16)

    def set(self, found: np.ndarray) -> tuple[np.ndarray, dict]:
        """The points of the surface set onto its papyrus, and what is to be said of it. `found` is what `settle` gave for all bands."""
        points, side = self.points(), int(found[2].sum((1, 2), np.float64).argmax())
        there = np.isfinite(points[..., 0])
        edge, held, clear = found[:, side].astype(np.float32)
        rows, cols = ((np.arange(n) * 2.0**-self.level * self.spacing - (self.wide - 1) / 2) / self.wide for n in points.shape[:2])
        at = np.meshgrid(rows, cols, indexing="ij")
        about = {"clear": round(float(map_coordinates((clear > 0) * 1.0, at, np.float32, 0, mode="nearest")[there].mean()), 3)}
        if about["clear"] < SOME:
            return points, about
        low, usual, high = np.percentile(edge[clear > 0], (25, 50, 75))
        moves = map_coordinates(held * np.clip(edge - usual, -REACH, REACH), at, np.float32, 1, mode="nearest")
        about |= {
            "edge_um": round(float(usual), 1),
            "faces": ("reader", "back")[side],
            "strayed_um": round(float(high - low) / 1.349, 1),
            "moved_um": round(float(np.percentile(np.abs(moves[there]), 95)), 1),
        }
        normal = Flat(points, self.spacing, self.level).normal
        return points + (moves / self.voxel)[..., None] * normal, about


def run(args) -> Iterator[tuple[str, dict]]:
    begin = time.monotonic()
    named, scan, level, um, heights = prepared(args)
    with ThreadPoolExecutor(args.workers) as pool:
        sheets = dict(zip(named, pool.map(lambda path: Surface(path, level, um, heights), named.values())))
        inputs = {"set of surfaces": {name: s.mark for name, s in sheets.items()}, "scan": scan.path, "level of the scan": level}
        work, rows = Work(os.path.join(args.out, "work"), inputs, packed=True), max(s.shape[0] for s in sheets.values())
        bands = [f"band_{k:03d}" for k in range(-(-rows // BAND))]
        done = next((k for k, band in enumerate(bands) if not os.path.exists(work.path(f"{band}.npz"))), len(bands))
        first = max(done * BAND - MARGIN, 0)  # row of squares from which on the scan is still to be read
        for k, band in list(enumerate(bands))[done:]:
            top, last = k * BAND, min((k + 1) * BAND + MARGIN, rows)
            here = {name: s for name, s in sheets.items() if top < s.shape[0]}
            list(pool.map(lambda s, top=top, first=first: s.begin(top, first), here.values()))
            for row in range(first, last, HIGH):
                parts = sorted((col / s.shape[1], name, col) for name, s in here.items() if row < s.shape[0] for col in range(0, s.shape[1], LONG))
                list(pool.map(lambda part, row=row: sheets[part[1]].take(scan, row, part[2]), parts))
            first = last
            work.put(band, **dict(zip(here, pool.map(Surface.settle, here.values()))))
            mm = [n * EACH / 1000 for n in (min(top + BAND, rows), rows)]
            print(f"{time.monotonic() - begin:6.0f} s  {mm[0]:.0f} of {mm[1]:.0f} mm at {um:.1f} µm", file=sys.stderr, flush=True)

        def write(name: str) -> dict:
            s = sheets[name]
            points, about = s.set(np.concatenate([work.part(band, name) for band in bands[: -(-s.shape[0] // BAND)]], 2))
            filled = filled_in(s.path)
            write_changed(s.path, os.path.join(args.out, name), points, s.spacing, "detour-snap", None if filled is None else filled[s.rows], s.voxel, snapped=about)
            return about

        some = False
        for name, about in zip(sheets, pool.map(write, sheets)):
            some |= about["clear"] >= SOME
            yield name, about
    work.close(bands)
    if not some:
        raise ValueError("The scan shows no edge of papyrus beside these surfaces, so they are as they were. Is it the scan in which they lie?")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="detour-snap", description="Set surfaces onto their papyrus, by the edge of the sheet that the scan shows.")
    scan_options(p, "folder for the surfaces that are set, each under its own name", UM)
    args = p.parse_args(argv)
    try:
        for name, about in run(args):
            if about["clear"] < SOME:
                print(f"{name}: only {about['clear']:.0%} of it has a clear edge, so it stays as it was", flush=True)
            else:
                print(f"{name}: strayed by {about['strayed_um']:.0f} µm from its papyrus, {about['clear']:.0%} of which has a clear edge; ", end="")
                print(f"95% of it moved by less than {about['moved_um']:.0f} µm", flush=True)
    except (ValueError, OSError, KeyError, TypeError) as e:
        print(f"detour-snap: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
