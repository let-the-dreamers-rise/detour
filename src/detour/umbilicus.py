"""The `detour-axis` command: finds the axis of a scroll, its umbilicus, in the surface map.

Heat the roll evenly in the computer and keep its outside cold. Heat runs easily along the papyrus and badly from sheet to
sheet, so a place gets the warmer, the more sheets lie round it, whatever shape the roll was pressed into. The axis is a path
through the warmest places of all cross-sections that moves as little as it can from one to the next.
"""

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import scipy.ndimage as ndi

from .axis import Axis, control_points
from .catalog import map_and_scan
from .lines import UNIT
from .rays import LEAK, PLANES, Section, _balance, _corners, _flow
from .slabs import Scroll, open_scroll, scroll_options
from .volume import View

EVERY = 512.0  # units from one cross-section to the next, 4.8 mm
NEAREST = 96.0  # and where the axis runs more to the side than upwards, one more between them as long as they are further apart than this
FINEST = 3.0  # the map is read on its finest level whose voxels are at least this large
PIXELS = 4  # voxels of that level in one cell of a cross-section, along each side
NEAR = 53.0  # units, half a millimetre: how far round a cell its sheets are counted
SURE = 0.5  # where at least this share of the most ordered sheet lies there is papyrus for certain
DENSE = 0.6  # and everywhere else with at least this share of the sheet that such places hold
ORDER = 0.28  # sheets in a piece of packing run all ways: less than this share of them is ordered
GAP = 107.0  # units; gaps in the roll up to twice as wide are closed
RIM = 107.0  # units, a millimetre from the outside inwards: here no heat runs along the sheets, or a roll that is broken open cools its core
WHOLE = 0.3  # a cross-section with less of the roll than this share of the usual area belongs to its frayed ends
WARM = 0.99  # the axis runs through places at least this warm, as a share of the warmest one in the cross-section
COOLER = 5e-4  # to be cooler by this share weighs as much
MOVE = 107.0  # as to lie this many units further to the side than the place below
PLACES = 600  # most places that are looked at in a cross-section


def _disc(r: float) -> np.ndarray:
    n = max(round(r), 1)
    return np.hypot(*np.mgrid[-n : n + 1, -n : n + 1]) <= n + 0.3


def roll(section: Section) -> np.ndarray:
    """The cells that belong to the roll, with the gaps inside it; none where the map is empty.

    Sheets count as ordered where they run the same way all round: where they run all ways, they cancel out. That is so in packing
    material, but also in papyrus where the map breaks up. So whole pieces are told apart, and not cells.
    """
    near, way = NEAR / section.size, section.sheet * section.clear * (section.ty + 1j * section.tx) ** 2
    ordered = np.hypot(ndi.gaussian_filter(way.real, near), ndi.gaussian_filter(way.imag, near))
    much, some = ndi.gaussian_filter(section.sheet, near), ordered > 0.02
    if not some.any():
        return some
    sure = ordered > SURE * np.quantile(ordered[some], 0.99)
    piece, pieces = ndi.label(ndi.binary_opening(much > DENSE * np.median(much[sure]), _disc(near)))
    held = [ndi.sum_labels(v, piece, np.arange(1, pieces + 1)) for v in (ordered, much)]
    papyrus = np.r_[False, held[0] > ORDER * held[1]]
    disc = _disc(GAP / section.size)
    rim = len(disc)
    whole = np.pad(papyrus[piece] if papyrus.any() else piece > 0, rim)
    whole = ndi.binary_opening(ndi.binary_fill_holes(ndi.binary_closing(whole, disc)), disc)[rim:-rim, rim:-rim]
    piece, pieces = ndi.label(whole)
    return piece == 1 + np.argmax(ndi.sum_labels(ordered, piece, np.arange(1, pieces + 1))) if pieces else whole


def warmth(section: Section, inside: np.ndarray) -> np.ndarray:
    """How warm every corner of the cells gets, as a share of the warmest, when all that is `inside` is heated and the rest kept cold."""
    corners = _corners(*inside.shape)
    cold = np.ones([n + 1 for n in inside.shape], bool)
    cold[1:-1, 1:-1] = False
    cold.ravel()[corners[:, ~inside.ravel()]] = True
    deep = ndi.binary_erosion(inside, _disc(RIM / section.size))
    flow = np.where(inside.ravel(), _flow(section.ty, section.tx, LEAK + deep * section.clear**2, LEAK), 0.0)
    heating = np.bincount(corners.ravel(), np.tile(inside.ravel() / 4, 4), cold.size)
    heat = np.nan_to_num(_balance(flow, corners, cold, np.zeros(cold.shape))(heating))
    return heat / heat.max()


def calmest(places: list, cost: list, heights: np.ndarray, usual: float = EVERY) -> np.ndarray:
    """One of the `places` (y, x) of every cross-section, so that what they cost and how far they move comes to the least.

    `usual` is the distance between two cross-sections. Where they are closer together, each costs less.
    """
    gap = np.diff(heights)
    share = (np.r_[gap[:1], gap] + np.r_[gap, gap[-1:]]) / (2 * usual) if len(gap) else np.ones(1)
    least, came = cost[0] * share[0], []
    for k in range(1, len(places)):
        move = ((places[k][:, None] - places[k - 1][None]) ** 2).sum(-1) / MOVE**2 * EVERY / gap[k - 1]
        came.append((least + move).argmin(1))
        least = (least + move).min(1) + cost[k] * share[k]
    at = [int(least.argmin())]
    for below in reversed(came):
        at.append(int(below[at[-1]]))
    return np.array([p[i] for p, i in zip(places, reversed(at))])


def cross_section(view: View, z: float) -> tuple[np.ndarray, Section]:
    """The map around one height: its planes, growing in z, and how the sheets run in them."""
    planes = np.floor((z + np.array(PLANES)) / view.size - view.half + 0.5).astype(int)
    h, w = (n // PIXELS * PIXELS for n in view.shape[1:])
    images = view.read(((0, 0), (0, h), (0, w)), planes=np.unique(np.clip(planes, 0, view.shape[0] - 1)))
    corner = (view.half - 0.5) * view.size
    return images, Section.of(images, corner, corner, PIXELS * view.size, PIXELS)


def level_for_sections(view: View) -> View:
    """The finest level of the map that is coarse enough to look at whole cross-sections."""
    while view.size < FINEST and (coarser := view.coarser()):
        view = coarser
    return view


def find_axis(view: View, low: float = 0.0, high: float = np.inf, workers: int = 2) -> Axis:
    """The axis of the roll in the map seen by `view`, from a little below one height to a little above another, or wherever there is a roll."""
    view = level_for_sections(view)
    low, high = max(low - EVERY, 0.0), min(high + EVERY, view.shape[0] * view.size)
    none = ValueError("The map shows no roll at these heights, so it has no axis there.")
    if low >= high:
        raise none
    count = max(round((high - low) / EVERY), 1)
    step = (high - low) / count

    def look(z):
        section = cross_section(view, z)[1]
        inside = roll(section)
        if not inside.any():
            return 0, None, None
        warm = warmth(section, inside)
        y, x = np.nonzero(warm >= WARM)
        cooler = 1 - warm[y, x]
        kept = np.argsort(cooler, kind="stable")[np.unique(np.linspace(0, len(y) - 1, min(len(y), PLACES)).astype(int))]
        return int(inside.sum()), np.c_[y, x][kept] * section.size + section.top, cooler[kept] / COOLER

    seen, more, usual = {}, low + step * (np.arange(count) + 0.5), None
    with ThreadPoolExecutor(workers) as pool:
        while len(more):
            seen.update(zip(more, pool.map(look, more)))
            if usual is None:
                usual = np.median([area for area, *_ in seen.values() if area] or [0])
                if not usual:
                    raise none
            z = np.array(sorted(h for h, (area, *_) in seen.items() if area > WHOLE * usual))
            at = calmest([seen[h][1] for h in z], [seen[h][2] for h in z], z, step)
            gap = np.diff(z)
            steep = (np.hypot(*np.diff(at, axis=0).T) > gap) & (gap > NEAREST)
            more = [h for h in (z[:-1] + gap / 2)[steep] if h not in seen]
    y, x = np.pad(at, ((1, 1), (0, 0)), "edge").T
    return Axis(np.r_[z[0] - step / 2, z, z[-1] + step / 2], x, y, "the warmest places of the map")


def write_axis(path: str, scroll: Scroll):
    """Writes the axis as an umbilicus file in voxels of the scan, which it names."""
    points, scan = control_points(scroll.axis, scroll.pace), scroll.scan.volume
    about = {"tool": "detour-axis", "total_points": len(points), "voxelsize_um": round(UNIT / scroll.pace, 4), "volume": os.path.basename(scan.path)}
    about |= dict(zip(("volume_slices", "volume_height", "volume_width"), map(int, scan.shape)))
    with open(path, "w") as f:
        json.dump({"control_points": points, "metadata": about}, f, indent=2)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="detour-axis", description="Find the axis of a scroll, its umbilicus, in the surface map. No hand marks are needed.")
    scroll_options(p)
    p.add_argument("-o", "--out", default="umbilicus.json", help="file for the axis, in voxels of the scan (default: %(default)s)")
    p.add_argument("--z0", type=float, default=0.0, help="lowest height, in voxels of the scan (default: where the roll begins)")
    p.add_argument("--z1", type=float, default=np.inf, help="greatest height (default: where the roll ends)")
    p.add_argument("--voxel-um", type=float, help="voxel size of the scan in micrometres, if its name does not say it")
    p.add_argument("--workers", type=int, default=os.cpu_count() or 1, help="threads (default: one for every processor)")
    args = p.parse_args(argv)
    begin = time.monotonic()
    try:
        if args.workers < 1:
            raise ValueError("--workers must be at least 1.")
        if args.z0 >= args.z1:
            raise ValueError("--z1 must be greater than --z0.")
        scroll = open_scroll(*map_and_scan(args.map, args.scan), um=args.voxel_um)
        scroll.axis = find_axis(scroll.map, args.z0 / scroll.pace, args.z1 / scroll.pace, args.workers)
        write_axis(args.out, scroll)
    except (ValueError, OSError, KeyError, TypeError) as e:
        print(f"detour-axis: {e}", file=sys.stderr)
        return 1
    z = scroll.axis.z * scroll.pace
    print(f"{args.out}: the axis from z {z[0]:.0f} to {z[-1]:.0f} at {len(z) - 2} heights, in {time.monotonic() - begin:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
