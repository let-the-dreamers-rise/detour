"""A small artificial scroll on disk, for the tests of `detour-roll` and of the modules that it is made of."""

import json
import os

import numcodecs
import numpy as np

from detour.lines import UNIT

UM = 2 * UNIT  # one voxel is two units
SHAPE, TURNS, PITCH, CORE, WIDE = (768, 300, 300), 10, 18.0, 66.0, 48
EDGE = CORE + PITCH * (TURNS + 1) + 9  # where the first line is that the map can show outside the roll
APART = 6.0  # between the two lines of a sheet that is shown twice. In real maps, lines 8 units apart are mostly two sheets pressed together
NODES = 20  # values per turn from which the papyrus takes its thickness and its brightness
THICK, LIGHT = np.random.default_rng(5).normal(size=(2, TURNS * NODES + 2))


LONG, CURVED = 100.0, 170.0  # half the length of the slit that is the core of the pressed roll, and the radius of the arc it lies on, in voxels


def axis_at(z, pressed=False):
    """Centre of the roll at height z, x and y in voxels."""
    return 150.0 + 0.004 * z + 85 * pressed, 146.0 - 0.003 * z + 20 * pressed


def round_the_core(x, y, z, pressed=False):
    """Distance from the core in units and angle in turns of points given in voxels.

    The core is the axis, or in the pressed roll a slit on an arc, which is measured as if it were straight. All sheets of that roll
    lie one inside the other at even distances, but rays from its middle run along them where they leave the slit.
    """
    cx, cy = axis_at(z, pressed)
    u, v = x - cx, y - cy
    if pressed:
        turned, end = np.arctan2(u, v + CURVED), LONG / CURVED
        side, over = np.sign(turned), np.abs(turned) > end
        a, b = u - side * CURVED * np.sin(end), v + CURVED - CURVED * np.cos(end)  # from the nearer end of the slit
        u, v = (
            np.where(over, side * (LONG + a * side * np.cos(end) - b * np.sin(end)), turned * CURVED),
            np.where(over, a * side * np.sin(end) + b * np.cos(end), np.hypot(u, v + CURVED) - CURVED),
        )
    out = np.maximum(np.abs(u) - LONG, 0) if pressed else u
    return 2 * np.hypot(out, v), np.arctan2(v, u) / (2 * np.pi) % 1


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


def write_scroll(folder, winds, missing=None, twice=None, pressed=False, edge=0):
    """A scan of a small roll whose papyrus changes along the strip but not with height, the map of its inner face, and its axis.

    `missing` and `twice` are a turn and the angles between which the map shows nothing of it, or both of its faces. The `pressed`
    roll is half as high and wider. `edge` is a number of lines that the map shows outside the roll, where there is no papyrus.
    Returns the arguments of `detour-roll` that name the three files.
    """
    shape = (SHAPE[0] // 2, SHAPE[1], SHAPE[2] + 170) if pressed else SHAPE
    scan, surface, rng = np.zeros(shape, "u1"), np.zeros(shape, "u1"), np.random.default_rng(6)
    y, x = np.mgrid[: shape[1], : shape[2]]
    for z in range(0, shape[0], WIDE):
        r, a = round_the_core(x, y, z + WIDE / 2, pressed)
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
                shown = shown | here & (np.abs(depth - APART) < 2) if change else shown & ~here
        for k in range(edge):
            shown = shown | (np.abs(r - EDGE - 9 * k) < 2)
        surface[z : z + WIDE] = 255 * shown
    names = [f"{folder}/20260101000000-surface-1-surface-L0-th0.5.zarr", f"{folder}/20260101000000-{UM:.3f}um-1m-80keV-masked.zarr"]
    write_level(names[0], surface, 64, numcodecs.Blosc(cname="zstd", clevel=1))
    write_level(names[1], scan, 128, None)
    points = [dict(zip("xyz", (*axis_at(z, pressed), z))) for z in (0, 200, shape[0] - 1)]
    with open(f"{folder}/axis.json", "w") as f:
        json.dump({"control_points": points}, f)
    return [names[0], "--scan", names[1], "--axis", f"{folder}/axis.json"]
