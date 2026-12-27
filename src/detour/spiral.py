"""Writes what villa's spiral fitter has to be told before it can start on a scroll, beside the turn numbers (`windings.py`).

The fitter lays one ideal spiral onto all sheets. Which way the papyrus winds, how many turns there are, where the outermost
one lies and which turn a sheet belongs to is up to the person who starts it. Once every turn has its number, all of it is known.
"""

import hashlib
import json
import os
import re
import uuid

import numpy as np

from .axis import control_points
from .lines import UNIT
from .rays import RAYS, Rays
from .tifxyz import even_columns, write_surface

WIDELY = 0.5  # the outermost turn is the last one that was found over at least this share of what the median turn was
OUTSIDE = 10  # turns from which the distance to the next one outside is taken
UNUSED = ("normals", "gradient_magnitude")  # inputs that the fitter asks for on its own settings and a new scroll does not have
SIDES, NEAR_SIDE = (0.25, 0.75), 0.1  # numbered points lie this close to a quarter or three quarters of a turn, far from where turns begin
BETWEEN = 8  # rows of a turn from one numbered point to the next


def fit_level(pace: float) -> int:
    """How many times the scan is halved for the fitter, whose settings are made for voxels of about 9.6 µm."""
    return max(round(np.log2(pace)), 0)


def place_on_turn(turn, ray, seam: int):
    """How far out along the papyrus a point lies, by its turn and its ray, `RAYS` a whole turn: on turn 7 it grows from 7 to 8."""
    along = np.asarray(ray) / RAYS
    return turn + (along if seam > 0 else 1 - along)


def fitted_turn(place, x, y, seam: int):
    """The fitter's number of the turn at a point `x`, `y` from the axis, and how far round that turn the point is, from 0 to 1.

    `place` says how far out along the papyrus the point lies. Both begin their turns on the x axis where the papyrus winds
    outwards. Where it winds inwards the fitter looks at the scroll in a mirror, and so begins on the other side.
    """
    begin = 0.0 if seam > 0 else 0.5
    round_it = (begin + seam * np.arctan2(y, x) / (2 * np.pi)) % 1
    return np.rint(place + 1 - begin - round_it), round_it


def outer_turn(radius) -> tuple[int, np.ndarray, np.ndarray]:
    """The outermost turn that goes most of the way round, its distance from the core along every ray, and that of the turn after it.

    `radius` is turns x rows x rays. Where a turn was not found, it is put as many steps outside the last one that was as
    their numbers differ. NaN marks rays without any turn.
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
    r = np.where(met.any(0), np.take_along_axis(radius, turn[None], 0)[0] + (last - turn) * apart, np.nan)
    return last, r, r + apart


def numbered_points(points, ray, turn: int, seam: int, axis) -> np.ndarray:
    """Points of a turn (rows x columns x xyz) with the fitter's number of each: rows of x, y, z, number.

    They lie in the middle of the widest stretches without a gap, so that they stay on the sheet when the fitter thins it.
    """
    away = points[..., :2] - axis.at(np.nan_to_num(points[..., 2]).max(1))[:, None]
    number, round_it = fitted_turn(place_on_turn(turn, ray, seam), away[..., 0], away[..., 1], seam)
    inside = number > 0
    out = []
    for i in range(BETWEEN // 2, len(points), BETWEEN):
        for side in SIDES:
            edge = np.flatnonzero(np.diff(np.r_[False, inside[i] & (np.abs(round_it[i] - side) < NEAR_SIDE), False]))
            if len(edge):
                k = np.argmax(edge[1::2] - edge[::2])
                j = (edge[2 * k] + edge[2 * k + 1]) // 2
                out.append([*points[i, j], number[i, j]])
    return np.array(out).reshape(-1, 4)


def write_numbers(path: str, numbered: dict, belong: dict) -> None:
    """Writes the points of `numbered` (a list of x, y, z, number for every name) as marks of absolute turns, as VC3D does by hand.

    `belong` says which scan the coordinates belong to, as `tifxyz.frame` does.
    """
    collections, first = {}, 1
    for name, points in numbered.items():
        if not len(points):
            continue
        digest = hashlib.sha256(np.ascontiguousarray(points).tobytes()).hexdigest()
        marks = {str(first + k): {"p": [x, y, z], "wind_a": w, "creation_time": 0} for k, (x, y, z, w) in enumerate(points.tolist())}
        about = {"uuid": str(uuid.uuid5(uuid.NAMESPACE_OID, digest)), "name": name, "color": [1.0, 0.5, 0.0]}
        collections[str(len(collections) + 1)] = about | {"metadata": {"winding_is_absolute": True}, "points": marks}
        first += len(points)
    with open(path, "w") as f:
        json.dump({"vc_pointcollections_json_version": "1", **belong, "collections": collections}, f)


def write_fit_inputs(out: str, scroll, map_path: str, seam: int, radius, heights, rays: Rays, columns, flags: dict | None = None) -> dict:
    """Writes the fitter's input file, its settings, the axis and the outermost turn into the folder that holds `windings`; returns the input file.

    `radius` (turns x rows x rays) belongs to `heights` and to the rays numbered `columns`. All is in voxels of the scan but
    what the settings hold and `windings`: the fitter works on the scan halved `fit_level` times. `flags` are the two properties
    of the scan in the team's catalog that settle which way the papyrus winds, which the fitter holds against the direction given.
    """
    level, axis = fit_level(scroll.pace), scroll.axis
    last, r, beyond = outer_turn(radius)
    z = np.asarray(heights, float)[:, None]
    away = rays.place(z, columns, r)[..., ::-1] - axis.at(z[:, 0])[:, None]
    r = np.where(fitted_turn(place_on_turn(last, columns, seam), away[..., 0], away[..., 1], seam)[0] == last + 1, r, beyond)
    r, columns = np.c_[r, r[:, :1]], np.r_[columns, columns[:1]]  # closed all the way round
    points = np.dstack([rays.place(z, columns, r)[..., ::-1], np.where(np.isfinite(r), z, np.nan)]) * scroll.pace
    apart = float(np.median(np.diff(heights))) * scroll.pace
    write_surface(even_columns(points, apart), os.path.join(out, "outer_shell"), apart, "detour-roll", map_path, scroll.finer, packed="zlib", turn=last)
    scan = os.path.basename(scroll.scan.volume.path)
    named = re.match(r"\d{14}(?=-)", scan)
    herculaneum = re.search(r"PHerc\w+", scroll.scan.volume.path)
    manifest = {
        "schema_version": 1,
        "volume_uuid": named[0] if named else scan,
        "scroll": {
            "name": herculaneum[0] if herculaneum else scan,
            "voxel_size_um": round(UNIT / scroll.pace, 4),
            "base_shape_zyx": list(scroll.scan.volume.shape),
            "spiral_outward_sense": "CW" if seam > 0 else "ACW",
            "num_windings": last + 1,
        }
        | (flags or {}),
        "umbilicus": {"path": "umbilicus.json"},
        "winding_inference": "windings",
    }
    scale = scroll.pace / 2**level
    settings = {"fit_volume_level": level, "z_begin": int(np.ceil(heights[0] * scale)), "z_end": int(heights[-1] * scale)}
    settings |= {f"input_use_{name}": False for name in UNUSED}
    for name, value in (("spiral-inputs", manifest), ("spiral-settings", settings), ("umbilicus", {"control_points": control_points(axis, scroll.pace)})):
        with open(os.path.join(out, f"{name}.json"), "w") as f:
            json.dump(value, f, indent=2)
    return manifest
