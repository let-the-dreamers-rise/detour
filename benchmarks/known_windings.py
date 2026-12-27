"""Scores turn numbers for the official spiral fitter against papyrus whose turns are known.

The turn numbers are a folder of ray crossings, such as `windings` that `detour-roll` wrote or `winding_inference` that the
official neural model did. What is known is a hand-verified sheet that goes round the roll many times:

    python benchmarks/known_windings.py strip/windings --axis umbilicus.json --sheet 0000_top_band --scale 4 --voxel-um 2.4

The fitter learns from pairs of crossings on one ray, by how much their numbers differ. So here a pair is right if its numbers
differ by as many turns as lie between its two places on the known sheet. A crossing is asked only if it lies within `--near`
micrometres of that sheet. The answer lists the pairs by how many turns lie between them.
"""

import argparse
import json
import os
import sys

import numpy as np

from detour.axis import load_axis
from detour.numbered import Turns, from_axis

APART = (1, 2, 3, 5, 10, 15)  # turns between the two crossings of a pair
MOST = 40  # crossings of one ray between which pairs are looked for


def read_windings(folder: str, axis, scale: float, heights) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The crossings between two heights: points in the scan's voxels, the ray of each, and its number.

    The numbers of a ray count outwards, as the fitter takes them: where they were written inwards, they change their sign.
    """
    with open(os.path.join(folder, "manifest.json")) as f:
        shards = json.load(f)["shards"]
    out, rays = [], 0
    for shard in shards:
        origin, step, first, along, number = (
            np.load(os.path.join(folder, shard["name"], f"{name}.npy"))
            for name in ("ray_origin_zyx", "ray_step_zyx", "crossing_offsets", "crossing_t", "crossing_level")
        )
        ray = np.repeat(np.arange(len(origin)), np.diff(first))
        points = (origin[ray].astype(float) + along[:, None] * step[ray].astype(float))[:, ::-1] * scale
        far = from_axis(points, axis)[1]
        inwards = far[first[1:] - 1] < far[first[:-1]]
        here = (points[:, 2] >= heights[0]) & (points[:, 2] <= heights[1])
        out.append((points[here], ray[here] + rays, np.where(inwards[ray], -1, 1)[here] * number[here].astype(int)))
        rays += len(origin)
    points, ray, number = (np.concatenate(v) for v in zip(*out))
    return points, ray, number


def score_windings(sheet: Turns, points, ray, number, near: float) -> dict:
    """How many crossings lie on the known sheet, and for every distance in turns how many pairs there are and which share of them is right."""
    way, _, off, _ = sheet.look_up(points, near)
    on = np.flatnonzero(np.isfinite(way))
    turn = np.round(way[on] - from_axis(points[on], sheet.axis)[0]).astype(int)
    on = on[order := np.lexsort((off[on], turn, ray[on]))]
    turn = turn[order]
    first = np.r_[True, (np.diff(ray[on]) != 0) | (np.diff(turn) != 0)][: len(on)]  # where a ray meets one turn twice, the nearer crossing counts
    on, turn = on[first], turn[first]
    angle, pairs, right = from_axis(points[on], sheet.axis)[0], dict.fromkeys(APART, 0), dict.fromkeys(APART, 0)
    for s in range(1, min(MOST, len(on) - 1) + 1):
        a = np.flatnonzero(ray[on[s:]] == ray[on[:-s]])
        b = a + s
        over_the_seam = np.round(angle[b] - angle[a])
        between = sheet.seam * (turn[b] - turn[a] + over_the_seam)
        said = number[on[b]] - number[on[a]]
        for k in APART:
            asked = np.abs(between) == k
            pairs[k] += int(asked.sum())
            right[k] += int((said == between)[asked].sum())
    shares = {k: {"pairs": pairs[k], "right": round(right[k] / pairs[k], 4)} for k in APART if pairs[k]}
    return {"rays": len(np.unique(ray)), "crossings": len(points), "on_the_sheet": len(on), "turns_apart": shares}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("windings", nargs="+", help="folder with a manifest.json of ray crossings; several are scored one after the other")
    p.add_argument("--axis", required=True, help="the scroll's axis, in voxels of the scan")
    p.add_argument("--sheet", required=True, help="tifxyz folder of a hand-verified sheet")
    p.add_argument("--scale", type=float, default=1.0, help="voxels of the scan in one voxel of the sheet")
    p.add_argument("--windings-scale", type=float, help="voxels of the scan in one voxel of the crossings (default: like the sheet)")
    p.add_argument("--near", type=float, default=56.0, help="micrometres")
    p.add_argument("--voxel-um", type=float, required=True, help="voxel size of the scan in micrometres")
    p.add_argument("--z0", type=float, default=0.0, help="ask only above this height, in voxels of the scan")
    p.add_argument("--z1", type=float, default=np.inf, help="ask only below this height")
    args = p.parse_args(argv)
    axis, margin = load_axis(args.axis), 500 / args.voxel_um
    sheet = Turns(args.sheet, axis, args.scale, (args.z0 - margin, args.z1 + margin))
    for folder in args.windings:
        crossings = read_windings(folder, axis, args.windings_scale or args.scale, (args.z0, args.z1))
        if not len(crossings[0]):
            raise ValueError(f"{folder} has no crossings between these heights.")
        print(folder, json.dumps(score_windings(sheet, *crossings, args.near / args.voxel_um)), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
