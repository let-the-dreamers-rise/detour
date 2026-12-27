"""A small artificial scroll on disk, for the tests of `detour-roll` and of the modules that it is made of."""

import json
import os

import numcodecs
import numpy as np

from detour.lines import UNIT

UM = 2 * UNIT  # one voxel is two units
SHAPE, TURNS, PITCH, CORE, WIDE = (768, 300, 300), 10, 18.0, 66.0, 48
NODES = 20  # values per turn from which the papyrus takes its thickness and its brightness
THICK, LIGHT = np.random.default_rng(5).normal(size=(2, TURNS * NODES + 2))


def axis_at(z):
    """Centre of the roll at height z, x and y in voxels."""
    return 150.0 + 0.004 * z, 146.0 - 0.003 * z


def radius(turn, angle, winds):
    """Radius of a turn in units, by its number and the angle in turns."""
    return CORE + PITCH * (turn + (1 - angle if winds == "in" else angle)) + 1.5 * np.sin(6 * np.pi * angle)


def write_level(folder, volume, chunk, codec):
    os.makedirs(f"{folder}/0")
    meta = {"zarr_format": 2, "shape": volume.shape, "chunks": [chunk] * 3, "dtype": "|u1", "order": "C", "filters": None}
    meta |= {"compressor": codec and codec.get_config(), "fill_value": 0, "dimension_separator": "/"}
    with open(f"{folder}/0/.zarray", "w") as f:
        json.dump(meta, f)
    for i in np.ndindex(*[-(-n // chunk) for n in volume.shape]):
        part = volume[tuple(slice(c * chunk, (c + 1) * chunk) for c in i)]
        if part.any():
            full = np.zeros([chunk] * 3, "u1")
            full[tuple(slice(n) for n in part.shape)] = part
            os.makedirs(f"{folder}/0/{i[0]}/{i[1]}", exist_ok=True)
            with open(f"{folder}/0/{i[0]}/{i[1]}/{i[2]}", "wb") as f:
                f.write(codec.encode(full) if codec else full.tobytes())


def write_scroll(folder, winds, missing=None, twice=None):
    """A scan of a small roll whose papyrus changes along the strip but not with height, the map of its inner face, and its axis.

    `missing` and `twice` are a turn and the angles between which the map shows nothing of it, or both of its faces. Returns
    the arguments of `detour-roll` that name the three files.
    """
    scan, surface, rng = np.zeros(SHAPE, "u1"), np.zeros(SHAPE, "u1"), np.random.default_rng(6)
    y, x = np.mgrid[: SHAPE[1], : SHAPE[2]]
    for z in range(0, SHAPE[0], WIDE):
        cx, cy = axis_at(z + WIDE / 2)
        r, a = 2 * np.hypot(x - cx, y - cy), np.arctan2(y - cy, x - cx) / (2 * np.pi) % 1
        along = (r - radius(0, a, winds)) / PITCH
        turn = np.floor(along + 0.25)
        depth, strip = (along - turn) * PITCH, (turn + (1 - a if winds == "in" else a)) * NODES
        on = (turn >= 0) & (turn < TURNS)
        k = np.clip(strip, 0, TURNS * NODES).astype(int)
        thick, light = (np.where(on, v[k] + (v[k + 1] - v[k]) * (strip - k), 0) for v in (THICK, LIGHT))
        sheet = on * np.clip((depth + 3) / 2, 0, 1) * np.clip((10 + 1.5 * thick - depth) / 2, 0, 1)
        noise = rng.normal(0, 4, (WIDE, *r.shape))
        scan[z : z + WIDE] = np.where(r < CORE + PITCH * (TURNS + 1) + 30, np.clip(48 + (64 + 10 * light) * sheet + noise, 1, 255), 0)
        shown = on & (np.abs(depth) < 2)
        for part, change in ((missing, False), (twice, True)):
            if part:
                here = (turn == part[0]) & (part[1] < a) & (a < part[2])
                shown = shown | here & (np.abs(depth - 8) < 2) if change else shown & ~here
        surface[z : z + WIDE] = 255 * shown
    names = [f"{folder}/20260101000000-surface-1-surface-L0-th0.5.zarr", f"{folder}/20260101000000-{UM:.3f}um-1m-80keV-masked.zarr"]
    write_level(names[0], surface, 64, numcodecs.Blosc(cname="zstd", clevel=1))
    write_level(names[1], scan, 128, None)
    points = [dict(zip("xyz", (*axis_at(z), z))) for z in (0, 400, 767)]
    with open(f"{folder}/axis.json", "w") as f:
        json.dump({"control_points": points}, f)
    return [names[0], "--scan", names[1], "--axis", f"{folder}/axis.json"]
