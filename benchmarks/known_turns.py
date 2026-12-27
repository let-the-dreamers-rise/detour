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
import json
import sys

import numpy as np

from detour.axis import load_axis
from detour.numbered import Turns, common_turn, from_axis, surface, way_round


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
    right = common_turn(off)[1] == 0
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
