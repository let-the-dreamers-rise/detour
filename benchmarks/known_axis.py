"""Measures how far axes of a scroll, its umbilicus files, lie off the middle of its turns, and how far from each other.

    python benchmarks/known_axis.py MAP --scan SCAN hand_made.json found.json

From the middle of a roll a straight ray meets as many sheets as the ray that runs the opposite way. So at every height 64 rays
leave each axis and count the sheets they cross, out to the line of equal heat that holds half of the roll (heated as `detour-axis`
does it). The axis lies half of the difference off the middle, in sheets, for the half of the way round where that is largest. A
place outside the line is no place for an axis: it counts as infinitely far off. The line comes from DETOUR's own heat, which may
favour DETOUR a little.
"""

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from detour.axis import load_axis
from detour.lines import UNIT
from detour.slabs import open_scroll
from detour.umbilicus import PIXELS, cross_section, level_for_sections, roll, warmth

WAYS = 64  # rays that leave a place
HELD = 0.5  # share of the roll inside the line at which they end


def off_the_middle(sheets: np.ndarray, held: np.ndarray, y: float, x: float) -> float:
    """By how many sheets a place is off the middle of the lines in `sheets`, a picture in which `held` marks what lies inside the line."""
    if not held[round(y), round(x)]:
        return np.inf
    angle = 2 * np.pi * np.arange(WAYS)[:, None] / WAYS
    along = np.arange(0, np.hypot(*held.shape), 0.5)
    at = [np.clip(np.round(p + f(angle) * along).astype(int), 0, n - 1) for p, f, n in ((y, np.sin, held.shape[0]), (x, np.cos, held.shape[1]))]
    begins = np.diff(sheets[tuple(at)].astype(np.int8), axis=1, prepend=1) > 0
    met = np.where(np.logical_and.accumulate(held[tuple(at)], axis=1), begins, False).sum(1)
    more = met[: WAYS // 2] - met[WAYS // 2 :]
    sides = np.where(np.tri(WAYS // 2, dtype=bool), more, -more)  # row by row the directions of another half of the way round
    return float(np.abs(np.median(sides, axis=1)).max() / 2)


def measure(view, axes: list, z: float) -> list[float] | None:
    """How far off the middle every axis is at one height; none where the map shows no roll."""
    images, section = cross_section(view, z)
    inside = roll(section)
    if not inside.any():
        return None
    warm = warmth(section, inside)
    held = np.repeat(np.repeat(warm[:-1, :-1] > np.quantile(warm[warm > 0], 1 - HELD), PIXELS, 0), PIXELS, 1)
    places = [axis.at(z)[0, ::-1] / view.size - view.half for axis in axes]
    return [off_the_middle(images[len(images) // 2] > 0, held, *np.clip(place, 0, np.array(held.shape) - 1)) for place in places]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("map", help="surface prediction of the whole scroll")
    p.add_argument("axes", nargs="+", help="umbilicus files in voxels of the scan; the distances are from the first one")
    p.add_argument("--scan", required=True, help="the CT scan that the prediction was made from")
    p.add_argument("--voxel-um", type=float, help="voxel size of the scan in micrometres, if its name does not say it")
    p.add_argument("--every", type=float, default=10.0, help="millimetres from one height to the next (default: %(default)s)")
    p.add_argument("--workers", type=int, default=2, help="threads")
    args = p.parse_args(argv)
    scroll = open_scroll(args.map, args.scan, um=args.voxel_um)
    view, axes = level_for_sections(scroll.map), [load_axis(path, scroll.pace) for path in args.axes]
    low, high = max(a.z[0] for a in axes), min(a.z[-1] for a in axes)
    step = args.every * 1000 / UNIT
    heights = np.arange(low + step / 2, high, step)
    with ThreadPoolExecutor(args.workers) as pool:
        found = list(pool.map(lambda z: measure(view, axes, z), heights))
    heights, off = heights[[f is not None for f in found]], np.array([f for f in found if f is not None])
    print(f"{len(heights)} heights, z {low * scroll.pace:.0f} to {high * scroll.pace:.0f}")
    for k, (path, axis) in enumerate(zip(args.axes, axes)):
        apart = np.hypot(*(axis.at(heights) - axes[0].at(heights)).T) * UNIT / 1000
        far = f"{np.median(off[:, k]):.1f} sheets off the middle, 90% of the heights within {np.quantile(off[:, k], 0.9, method='inverted_cdf'):.1f}"
        print(f"{path}: {far}" + (f"; {np.median(apart):.2f} mm from the first axis, 90% within {np.quantile(apart, 0.9):.2f}" if k else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
