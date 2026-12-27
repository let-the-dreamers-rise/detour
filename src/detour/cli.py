"""The `detour` command."""

import argparse
import json
import os
import sys
import time

from .axis import load_axis
from .scan import matching_level, on_mask_edge
from .tifxyz import write_flat, write_tifxyz
from .tracer import MARGIN, Crossings
from .volume import Prediction


def _parser():
    p = argparse.ArgumentParser(prog="detour", description="Trace papyrus sheets through a surface prediction, routing around contacts.")
    p.add_argument("prediction", help="OME-Zarr surface prediction: a folder, an https:// address or s3://bucket/key")
    p.add_argument("-o", "--out", required=True, help="folder for the traced sheets")
    p.add_argument("--seed", nargs=3, type=float, action="append", metavar=("X", "Y", "Z"), help="start point; repeat for more sheets")
    p.add_argument("--seeds", help='JSON file with a list of [x, y, z] or {"xyz": [x, y, z], "name": "..."}')
    p.add_argument("--stack", action="store_true", help="trace every sheet that crosses the ray through the first seed")
    p.add_argument("--size", nargs=3, type=int, default=(512, 1024, 1024), metavar=("Z", "Y", "X"), help="box around the seeds (default 512 1024 1024)")
    p.add_argument("--box", nargs=6, type=int, metavar=("Z0", "Z1", "Y0", "Y1", "X0", "X1"), help="box to trace in, instead of --size")
    p.add_argument("--scan", help="the CT scan the prediction was made from; leaves out surfaces that only follow the scan's mask and writes flat.tif")
    p.add_argument("--axis", help="umbilicus JSON with control_points, a file or an address; without it the centre is fitted to the sheets")
    p.add_argument("--coords", type=float, default=1.0, help="seeds, axis and output are this many times finer than the prediction, e.g. 4")
    p.add_argument("--voxel-um", type=float, help="voxel size of the output coordinates in micrometres, to report cm2")
    p.add_argument("--margin", type=float, default=MARGIN, help="how clearly a sheet must win a point; lower keeps less and is safer")
    p.add_argument("--no-grow", dest="grow", action="store_false", help="stay in one window of 512 by 1024 voxels around each start")
    p.add_argument("--keep-refused", action="store_true", help="also write sheets that fail the self-check")
    p.add_argument("--keep-unconfirmed", action="store_true", help="with --stack, also keep points that no neighbouring sheet confirms")
    p.add_argument("--jobs", type=int, default=1, help="with --stack, trace this many sheets at once; each one needs its own memory")
    p.add_argument("--bridge", type=int, default=3, help="fill holes up to this many grid cells from traced points; 0 turns it off")
    return p


def run(args) -> list[dict]:
    seeds = [{"xyz": s} for s in args.seed or []]
    if args.seeds:
        with open(args.seeds) as f:
            seeds += [s if isinstance(s, dict) else {"xyz": s} for s in json.load(f)]
    if not seeds:
        raise ValueError("Give at least one start point with --seed or --seeds.")
    if args.coords <= 0:
        raise ValueError("--coords must be above 0.")
    if args.jobs < 1:
        raise ValueError("--jobs must be at least 1.")
    xyz = [[v / args.coords for v in s["xyz"]] for s in seeds]
    if args.box:
        box = tuple(zip(args.box[::2], args.box[1::2]))
    else:
        zyx = [sorted(s[k] for s in xyz) for k in (2, 1, 0)]
        box = tuple((int(v[0] - n / 2), int(v[-1] + n / 2)) for v, n in zip(zyx, args.size))
    prediction = Prediction(args.prediction)
    scan = level = None
    if args.scan:
        scan = Prediction(args.scan)
        level = matching_level(scan, prediction.shape)
    t = time.time()
    crossings = Crossings(prediction, box, load_axis(args.axis, args.coords) if args.axis else None)
    note = "" if crossings.axis_error is None else f", sheets tilt {crossings.axis_error:.0f} degrees from the rays"
    print(f"{len(crossings.r):,} crossings in {time.time() - t:.0f} s ({crossings.axis.source}{note})", file=sys.stderr)
    if crossings.axis_error is not None and crossings.axis_error > 30:
        print("warning: the rays cross the sheets at a slant; pass --axis or use a smaller box", file=sys.stderr)
    options = {"margin": args.margin, "bridge": args.bridge, "grow": args.grow, "keep_refused": args.keep_refused}
    if args.stack:
        sheets = crossings.stack(crossings.nearest(xyz[0]), confirm=not args.keep_unconfirmed, jobs=args.jobs, **options)
        names = [f"stack_{i:03d}" for i in range(len(sheets))]
    else:
        nodes = [crossings.nearest(s) for s in xyz]
        sheets = [crossings.sheet(n, **options) for n in nodes]
        names = [str(s.get("name", f"sheet_{i:03d}")) for i, s in enumerate(seeds)]
    if len(set(names)) < len(names) or any(os.path.basename(n) != n or n in ("", ".", "..") for n in names):
        raise ValueError("Seed names must be different from each other and must not contain a path.")
    metas = []
    for name, sheet in zip(names, sheets):
        if sheet.refused:
            print(f"{name}: failed the self-check (support {sheet.support:.2f}). Start on a flatter, clearer spot of the sheet.", file=sys.stderr)
            if not args.keep_refused:
                continue
        if scan and on_mask_edge(scan, level, sheet):
            print(f"{name}: left out, it follows the edge of the scan's mask and not papyrus.", file=sys.stderr)
            continue
        try:
            meta = write_tifxyz(sheet, os.path.join(args.out, name), args.coords, args.voxel_um, args.prediction)
            if scan:
                write_flat(sheet, os.path.join(args.out, name), scan, level)
        except ValueError as e:
            print(f"{name}: skipped. {e}", file=sys.stderr)
            continue
        size = f"{meta['area_cm2']:.2f} cm2" if args.voxel_um else f"{meta['area_vx2']:.0f} square voxels"
        print(f"{name}: {size}", flush=True)
        metas.append(meta)
    return metas


def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    try:
        metas = run(args)
    except (ValueError, OSError, KeyError, TypeError) as e:
        print(f"detour: {e}", file=sys.stderr)
        return 1
    if not metas:
        print("detour: nothing was traced from these seeds", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
