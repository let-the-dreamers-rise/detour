"""Writes what villa's spiral fitter has to be told before it can start on a scroll, beside the turn numbers (`windings.py`).

The fitter lays one ideal spiral onto all sheets. Which way the papyrus winds, how many turns there are and where the outermost
one lies is up to the person who starts it. Once every turn has its number, all three are known.
"""

import json
import os
import re

import numpy as np

from .lines import UNIT
from .rays import Rays
from .tifxyz import even_columns, write_surface

WIDELY = 0.5  # the outermost turn is the last one that was found over at least this share of what the median turn was
OUTSIDE = 10  # turns from which the distance to the next one outside is taken
UNUSED = ("normals", "gradient_magnitude")  # inputs that the fitter asks for on its own settings and a new scroll does not have


def fit_grid(pace: float) -> int:
    """How many voxels of the scan one of the fitter spans. Its settings are made for about 9.6 µm, so a finer scan is taken 2, 4 or more times coarser."""
    return 2 ** max(round(np.log2(pace)), 0)


def outer_shell(radius) -> tuple[int, np.ndarray]:
    """The outermost turn that goes most of the way round, and its distance from the core along every ray, for `radius` (turns x rows x rays).

    Where that turn was not found, it is put as many steps outside the last one that was as their numbers differ. So the
    shell has one number all the way round, which is what the fitter takes it for. NaN marks rays without any turn.
    """
    covered = np.isfinite(radius).mean((1, 2))
    if not covered.any():
        raise ValueError("No turn was found, so the roll has no outermost one.")
    last = int(np.flatnonzero(covered >= WIDELY * np.median(covered[covered > 0]))[-1])
    met = np.isfinite(radius[: last + 1])
    turn = last - met[::-1].argmax(0)
    step = np.diff(radius[max(last - OUTSIDE, 0) : last + 1], axis=0)
    known = np.isfinite(step).any((0, 1))
    apart = np.full(radius.shape[2], np.nanmedian(step) if known.any() else 0.0)
    apart[known] = np.nanmedian(step[:, :, known], axis=(0, 1))
    return last, np.where(met.any(0), np.take_along_axis(radius, turn[None], 0)[0] + (last - turn) * apart, np.nan)


def write_fit_inputs(out: str, scroll, map_path: str, seam: int, radius, heights, rays: Rays, columns) -> dict:
    """Writes the fitter's input file, its settings, the axis and the outermost turn into the folder that holds `windings`; returns the input file.

    `radius` (turns x rows x rays) belongs to `heights` and to the rays numbered `columns`. The fitter works in voxels of
    `fit_grid`, and so do all files here but the surface, which like every other surface is in voxels of the scan.
    """
    grid = fit_grid(scroll.pace)
    last, r = outer_shell(radius)
    r, columns, z = np.c_[r, r[:, :1]], np.r_[columns, columns[:1]], np.asarray(heights, float)[:, None]  # closed all the way round
    points = np.dstack([rays.place(z, columns, r)[..., ::-1], np.where(np.isfinite(r), z, np.nan)]) * scroll.pace
    apart = float(np.median(np.diff(heights))) * scroll.pace
    write_surface(even_columns(points, apart), os.path.join(out, "outer_shell"), apart, "detour-roll", map_path, scroll.finer, packed="zlib", turn=last)
    axis, scale = scroll.axis, scroll.pace / grid
    scan = os.path.basename(scroll.scan.volume.path)
    named = re.match(r"\d{14}(?=-)", scan)
    herculaneum = re.search(r"PHerc\w+", scroll.scan.volume.path)
    manifest = {
        "schema_version": 1,
        "volume_uuid": (named[0] if named else scan) + (f"-L{grid.bit_length() - 1}" if grid > 1 else ""),
        "scroll": {
            "name": herculaneum[0] if herculaneum else scan,
            "voxel_size_um": round(UNIT / scroll.pace * grid, 4),
            "base_shape_zyx": [-(-n // grid) for n in scroll.scan.volume.shape],
            "spiral_outward_sense": "CW" if seam > 0 else "ACW",
            "num_windings": last + 1,
        },
        "umbilicus": {"path": "umbilicus.json"},
        "winding_inference": "windings",
    }
    settings = {"z_begin": int(np.ceil(heights[0] * scale)), "z_end": int(heights[-1] * scale)}
    settings |= {f"input_use_{name}": False for name in UNUSED}
    points = [{"x": x * scale, "y": y * scale, "z": z * scale} for x, y, z in zip(axis.x, axis.y, axis.z)]
    for name, value in (("spiral-inputs", manifest), ("spiral-settings", settings), ("umbilicus", {"control_points": points})):
        with open(os.path.join(out, f"{name}.json"), "w") as f:
            json.dump(value, f, indent=2)
    return manifest
