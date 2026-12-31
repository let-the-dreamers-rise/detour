"""Carries surfaces from the voxels of one CT scan of a scroll into those of another scan of the same scroll.

    python benchmarks/other_scan.py layers=SEGMENTS set=SET --scan SCAN --to OTHER --axis umbilicus.json -o carried

So surfaces that were made or set with the help of one scan can be judged in another one that had no part in it: papyrus_edge.py
takes carried/layers, carried/set and carried/umbilicus.json as they are.

The scroll team's catalog says how the scans lie to each other. `--map` takes another map: a json file whose "matrix" has three or
four rows of four numbers, which turn x, y, z and 1 in voxels of the first scan into voxels of the other.
"""

import argparse
import json
import os
import re
import sys

import numpy as np
from papyrus_edge import folders, named

from detour.axis import Axis, control_points, load_axis
from detour.catalog import map_between
from detour.numbered import surface
from detour.slabs import voxel_size
from detour.tifxyz import surface_name, write_surface

BESIDE = 1000.0  # µm above and below the heights that are asked for, from which rows come along


def carried(points, matrix) -> np.ndarray:
    """Points x, y, z, in any shape, in voxels of the other scan."""
    return points @ matrix[:3, :3].T + matrix[:3, 3]


def carry(folder: str, scale: float, matrix, heights: tuple[float, float], out: str, scan: str, um: float) -> bool:
    """Writes one surface in voxels of the other scan. False where nothing of it lies between the heights there."""
    points = carried(surface(folder, scale) + (scale - 1) / 2, matrix)  # the middle of a coarse voxel is not that of its first fine one
    rows = np.flatnonzero(((points[..., 2] >= heights[0]) & (points[..., 2] <= heights[1])).any(1))
    if len(rows) < 2:
        return False
    points = points[rows[0] : rows[-1] + 1].astype(np.float32)
    spacing = float(np.nanmedian(np.linalg.norm(np.diff(points, axis=1), axis=-1)))
    write_surface(points, os.path.join(out, surface_name(folder)), spacing, "other_scan.py", "", 1.0, um, packed="zlib", coordinates={"volume_uuid": scan, "scale_factor": 1.0})
    return True


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("sets", nargs="+", type=named, metavar="NAME=PATH", help="surfaces, as papyrus_edge.py takes them")
    p.add_argument("--scan", required=True, help="the CT scan in whose voxels the surfaces lie")
    p.add_argument("--to", required=True, help="the other scan")
    p.add_argument("--axis", help="umbilicus.json with the axis of the roll in voxels of the first scan, to be carried over too")
    p.add_argument("--map", help="json file with the map between the scans (default: the one of the scroll team's catalog)")
    p.add_argument("--heights", type=float, nargs=2, default=(-np.inf, np.inf), metavar="Z", help="carry only what lies near these heights, in voxels of the other scan")
    p.add_argument("-o", "--out", required=True, help="folder for the carried surfaces")
    args = p.parse_args(argv)
    if args.map:
        with open(args.map) as f:
            matrix = np.array(json.load(f)["matrix"], float)
    else:
        matrix = map_between(args.scan, args.to)
    if matrix is None:
        p.error("the scroll team's catalog has no map between these two scans; give one with --map")
    um, scan = voxel_size(args.to), re.search(r"\d{14}", os.path.basename(args.to.rstrip("/")))[0]
    heights = args.heights[0] - BESIDE / um, args.heights[1] + BESIDE / um
    for name, (path, scale) in args.sets:
        some = sum(carry(folder, scale, matrix, heights, os.path.join(args.out, name), scan, um) for folder in folders(path))
        print(f"{name}: {some} surfaces")
    if args.axis:
        axis = load_axis(args.axis)
        x, y, z = carried(np.c_[axis.x, axis.y, axis.z], matrix).T
        with open(os.path.join(args.out, "umbilicus.json"), "w") as f:
            json.dump({"control_points": control_points(Axis(z, x, y, args.axis))}, f)


if __name__ == "__main__":
    sys.exit(main())
