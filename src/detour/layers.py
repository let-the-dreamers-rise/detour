"""The `detour-layers` command: lays surfaces flat in the scan, layer by layer, as the public ink models read them.

Every surface becomes an OME-Zarr of layers that lie one pixel apart along its normal, with one voxel of the chosen level of the
scan to a pixel. As in the published flat volumes, a higher layer lies nearer to the reader of the sheet. Only the parts of the
scan beside the surface are read, and a run that was stopped goes on where it was.
"""

import argparse
import json
import os
import sys
import time

import numcodecs
import numpy as np
import tifffile
from numba import config, njit, prange, set_num_threads
from scipy.ndimage import distance_transform_edt, gaussian_filter

from .slabs import voxel_size
from .volume import Prediction

LAYERS = 21  # the public ink models for 9 µm scans read 17 layers and were taught on the middle of 21
UM = 9.6  # and on this many micrometres per pixel
CHUNK = 128
TILE = 4  # chunks side by side that are read together
CALM = 1.0  # nodes over which the direction of the normals is evened out
SEARCH = 8  # pixels between the places around which parts of the scan are fetched, and how far around them


def read_surface(folder: str) -> tuple[np.ndarray, float]:
    """Points of a tifxyz folder in voxels of its scan (rows x columns x xyz, NaN where there is none) and their distance."""
    with open(os.path.join(folder, "meta.json")) as f:
        meta = json.load(f)
    points = np.stack([tifffile.imread(os.path.join(folder, f"{k}.tif")) for k in "xyz"], -1).astype(np.float32)
    if min(points.shape[:2]) < 2:
        raise ValueError(f"{folder} holds no surface.")
    points[(points[..., 0] <= 0) | (points[..., 2] < 0)] = np.nan
    factor = meta.get("coordinates", {}).get("scale_factor", 1)
    return points / factor, 1 / meta["scale"][0] / factor


def normals(points: np.ndarray) -> np.ndarray:
    """Unit normals of a surface that point at its reader: with rows running down the page and columns to the right, out of the page."""
    missing = ~np.isfinite(points[..., 0])
    whole = points[tuple(distance_transform_edt(missing, return_distances=False, return_indices=True))] if missing.any() else points
    calm = np.stack([gaussian_filter(whole[..., k], CALM, mode="nearest") for k in range(3)], -1)
    out = np.cross(np.gradient(calm, axis=0), np.gradient(calm, axis=1))
    return (out / np.maximum(np.linalg.norm(out, axis=-1, keepdims=True), 1e-9)).astype(np.float32)


def between(nodes: np.ndarray, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """Values at fractional places on a grid of nodes, NaN where a node they rest on has none."""
    i, j = (np.clip(np.floor(v).astype(int), 0, n - 2) for v, n in zip((rows, cols), nodes.shape))
    s, t = (rows - i)[:, None, None].astype(np.float32), (cols - j)[None, :, None].astype(np.float32)
    out = np.zeros((len(rows), len(cols), nodes.shape[2]), np.float32)
    for a, b in np.ndindex(2, 2):
        weight = (s if a else 1 - s) * (t if b else 1 - t)
        out += np.where(weight > 0, weight * nodes[i + a][:, j + b], 0)
    return out


@njit(parallel=True, cache=True)
def look_up(block, low, points, normal, offsets, out):
    """Brightness of `block`, whose first voxel is `low` (x y z), at points moved by each offset along their normals."""
    depth, height, width = block.shape
    for i in prange(points.shape[0]):
        for j in range(points.shape[1]):
            if not np.isfinite(points[i, j, 0]):
                continue
            for k in range(len(offsets)):
                x = points[i, j, 0] + offsets[k] * normal[i, j, 0] - low[0]
                y = points[i, j, 1] + offsets[k] * normal[i, j, 1] - low[1]
                z = points[i, j, 2] + offsets[k] * normal[i, j, 2] - low[2]
                a, b, c = int(np.floor(z)), int(np.floor(y)), int(np.floor(x))
                if a < 0 or b < 0 or c < 0 or a + 1 >= depth or b + 1 >= height or c + 1 >= width:
                    continue
                z, y, x = z - a, y - b, x - c
                value = 0.0
                for p in range(8):
                    d, e, f = p >> 2, (p >> 1) & 1, p & 1
                    weight = (z if d else 1 - z) * (y if e else 1 - y) * (x if f else 1 - x)
                    value += weight * block[a + d, b + e, c + f]
                out[k, i, j] = int(value + 0.5)


def parts_beside(size, points: np.ndarray, normal: np.ndarray, offsets: np.ndarray) -> set:
    """Indices (z, y, x) of the chunks of a scan within `SEARCH` voxels of points moved by each offset along their normals."""
    at = (points[None] + offsets[:, None, None] * normal[None]).reshape(-1, 3)[:, ::-1]
    low, high = (np.floor((at + away) / size).astype(int) for away in (-SEARCH, SEARCH))
    found = set()
    for step in np.ndindex(*((high - low).max(0) + 1)):
        found |= set(map(tuple, np.unique(np.minimum(low + step, high), axis=0).tolist()))
    return found


class Stack:
    """The layers of one surface as an OME-Zarr that is filled part by part."""

    def __init__(self, folder: str, surface: str, level: int, um: float, layers: int, heights=None):
        self.folder, self.name, self.layers = folder, os.path.basename(os.path.normpath(surface)), layers
        points, spacing = read_surface(surface)
        if heights is not None:
            rows = np.flatnonzero(((points[..., 2] >= heights[0]) & (points[..., 2] <= heights[1])).any(1))
            if len(rows) < 2:
                raise ValueError(f"{surface} has nothing between the heights {heights[0]:.0f} and {heights[1]:.0f}.")
            points = points[rows[0] : rows[-1] + 1]
        size = 2**level
        self.points, self.normal = (points - (size - 1) / 2) / size, normals(points)
        self.step = size / spacing  # nodes for every pixel
        self.shape = tuple(int((n - 1) / self.step) + 1 for n in points.shape[:2])
        self.offsets = np.arange(layers) - (layers - 1) / 2
        self.codec = numcodecs.Blosc("zstd", 3, numcodecs.Blosc.SHUFFLE)
        os.makedirs(os.path.join(folder, "0"), exist_ok=True)
        array = {"zarr_format": 2, "shape": [layers, *self.shape], "chunks": [layers, CHUNK, CHUNK], "dtype": "|u1", "order": "C"}
        array |= {"compressor": self.codec.get_config(), "fill_value": 0, "filters": None, "dimension_separator": "/"}
        axes = [{"name": k, "type": "space", "unit": "micrometer"} for k in "zyx"]
        scale = [{"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [um] * 3}]}]
        self._settle(array, {"multiscales": [{"version": "0.4", "name": self.name, "axes": axes, "datasets": scale}]})

    def _settle(self, array: dict, about: dict):
        """Writes what describes the array, or checks it where the folder holds a stack already."""
        path = os.path.join(self.folder, "0", ".zarray")
        if os.path.exists(path):
            with open(path) as f:
                if json.load(f) != array:
                    raise ValueError(f"{self.folder} holds layers of another surface or size. Choose another output folder, or delete it.")
        for name, content in ((".zgroup", {"zarr_format": 2}), (".zattrs", about), ("0/.zarray", array)):
            with open(os.path.join(self.folder, *name.split("/")), "w") as f:
                json.dump(content, f, indent=2)

    def tiles(self, row: int) -> list[int]:
        """First chunks of the parts of one row of chunks."""
        return list(range(0, -(-self.shape[1] // CHUNK), TILE)) if row * CHUNK < self.shape[0] else []

    def chunk(self, row: int, col: int) -> str:
        return os.path.join(self.folder, "0", "0", str(row), str(col))

    def fill(self, scan: Prediction, level: int, row: int, first: int) -> bool:
        """Reads one part from the scan and writes its chunks; False where they were there already."""
        cols = [c for c in range(first, first + TILE) if c * CHUNK < self.shape[1]]
        if all(os.path.exists(self.chunk(row, c)) for c in cols):
            return False
        i = np.arange(row * CHUNK, min((row + 1) * CHUNK, self.shape[0])) * self.step
        j = np.arange(first * CHUNK, min((first + TILE) * CHUNK, self.shape[1])) * self.step
        points, normal = between(self.points, i, j), between(self.normal, i, j)
        out = np.zeros((self.layers, CHUNK, TILE * CHUNK), np.uint8)
        seen = np.isfinite(points[..., 0])
        if seen.any():
            few = np.zeros_like(seen)
            few[:: SEARCH // 2, :: SEARCH // 2] = few[-1] = few[:, -1] = True
            few = few & seen if (few & seen).any() else seen
            along = np.unique(np.append(np.arange(self.offsets[0], self.offsets[-1], SEARCH), self.offsets[-1]))
            chunks = parts_beside(scan.meta(level)["chunks"], points[few], normal[few], along)
            reach = self.offsets[-1] + 2
            low, high = np.floor(points[seen].min(0) - reach).astype(int), np.ceil(points[seen].max(0) + reach).astype(int)
            block = scan.read(level, tuple((int(low[k]), int(high[k]) + 1) for k in (2, 1, 0)), chunks)
            look_up(block, low.astype(np.float32), points, normal, self.offsets.astype(np.float32), out[:, : len(i), : len(j)])
        for c in cols:
            path = self.chunk(row, c)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            part = np.ascontiguousarray(out[:, :, (c - first) * CHUNK : (c - first + 1) * CHUNK])
            with open(path + ".part", "wb") as f:
                f.write(self.codec.encode(part))
            os.replace(path + ".part", path)
        return True


def nearest_level(scan: Prediction, voxel_um: float, um: float) -> int:
    """The level of the scan whose voxels come nearest to `um` micrometres."""
    level = 0
    while abs(np.log(voxel_um * 2 ** (level + 1) / um)) < abs(np.log(voxel_um * 2**level / um)):
        try:
            scan.meta(level + 1)
        except FileNotFoundError:
            break
        level += 1
    return level


def run(args) -> list[str]:
    begin = time.monotonic()
    names = [os.path.basename(os.path.normpath(s)) for s in args.surfaces]
    if len(set(names)) < len(names):
        raise ValueError("Two of the surfaces have the same name. Give them different output folders.")
    if args.layers < 1 or args.workers < 1:
        raise ValueError("--layers and --workers must be at least 1.")
    set_num_threads(min(args.workers, config.NUMBA_NUM_THREADS))
    voxel = args.voxel_um or voxel_size(args.scan)
    if not voxel or voxel <= 0:
        raise ValueError("The scan's name does not say how large its voxels are. Give their size with --voxel-um.")
    scan = Prediction(args.scan)
    level = nearest_level(scan, voxel, args.um)
    um = voxel * 2**level
    if np.dtype(scan.meta(level)["dtype"]) != np.uint8:
        raise ValueError(f"The scan holds {np.dtype(scan.meta(level)['dtype'])} values. The ink models take 8 bits, so give the 8-bit scan.")
    heights = None if args.z0 is None and args.z1 is None else (args.z0 or 0, np.inf if args.z1 is None else args.z1)
    stacks = [Stack(os.path.join(args.out, f"{n}.zarr"), s, level, um, args.layers, heights) for n, s in zip(names, args.surfaces)]
    rows = max(-(-s.shape[0] // CHUNK) for s in stacks)
    for row in range(rows):
        # neighbouring turns pass through the same parts of the scan, so all of them are read side by side
        jobs = sorted((first / s.shape[1], k, first) for k, s in enumerate(stacks) for first in s.tiles(row))
        for _, k, first in jobs:
            stacks[k].fill(scan, level, row, first)
        print(f"{time.monotonic() - begin:6.0f} s  {row + 1} of {rows} rows of parts at {um:.1f} µm", file=sys.stderr, flush=True)
    return [s.folder for s in stacks]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="detour-layers", description="Lay surfaces flat in the scan, layer by layer, ready for the public ink models.")
    p.add_argument("surfaces", nargs="+", help="tifxyz folders in voxels of the scan, such as the turns that detour-roll writes")
    p.add_argument("--scan", required=True, help="the CT scan that the surfaces belong to: a folder, an https:// address or s3://bucket/key")
    p.add_argument("-o", "--out", required=True, help="folder for the stacks, one <name>.zarr for every surface")
    p.add_argument("--layers", type=int, default=LAYERS, help=f"number of layers (default: {LAYERS})")
    p.add_argument("--um", type=float, default=UM, help=f"wanted micrometres per pixel; the nearest level of the scan is taken (default: {UM})")
    p.add_argument("--z0", type=float, help="lowest height to lay flat, in voxels of the scan (default: all)")
    p.add_argument("--z1", type=float, help="greatest height")
    p.add_argument("--voxel-um", type=float, help="voxel size of the scan in micrometres, if its name does not say it")
    p.add_argument("--workers", type=int, default=os.cpu_count() or 1, help="threads (default: one for every processor)")
    args = p.parse_args(argv)
    try:
        folders = run(args)
    except (ValueError, OSError, KeyError, TypeError) as e:
        print(f"detour-layers: {e}", file=sys.stderr)
        return 1
    print("\n".join(folders))
    return 0


if __name__ == "__main__":
    sys.exit(main())
