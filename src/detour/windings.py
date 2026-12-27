"""Writes turn numbers in the format that villa's spiral fitter reads, so that no turn has to be marked by hand."""

import copy
import hashlib
import json
import os

import numba
import numpy as np

from .rays import Rays

FORMAT = "winding_inference_crossings"
VERSION = 1
SHARD = 128  # rows of the grid in one shard
STRAIGHT = 3.0  # how far a straight piece may pass from the points it stands for, in the unit of the rays; two sheets lie about 20 apart
SCHEDULE = ("fingerprint", "elapsed_seconds", "export_workers", "rays_per_task")  # fields the fingerprint leaves out


def fingerprint(manifest: dict) -> str:
    """The digest by which the fitter recognises a store; it leaves out how long the store took to write."""
    view = {k: v for k, v in copy.deepcopy(manifest).items() if k not in SCHEDULE}
    for shard in view.get("shards", []):
        shard.pop("elapsed_seconds", None)
    return hashlib.sha256(json.dumps(view, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _save(folder: str, name: str, value: np.ndarray) -> dict:
    path = os.path.join(folder, f"{name}.npy")
    np.save(path, value, allow_pickle=False)
    with open(path, "rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else hashlib.sha256(f.read()).hexdigest()
    return {"file": f"{name}.npy", "sha256": digest, "shape": list(value.shape), "dtype": value.dtype.str}


@numba.njit(cache=True)
def _chords(points, first, off):
    """First and last point of straight pieces that follow each other along every ray, so that none leaves a point in between by more than `off`."""
    out, n = np.empty((len(points), 2), np.int64), 0
    for q in range(len(first) - 1):
        a, end = first[q], first[q + 1] - 1
        while a < end:
            b = a + 1
            while b < end:
                dy, dx = points[b + 1, 0] - points[a, 0], points[b + 1, 1] - points[a, 1]
                size = max(np.hypot(dy, dx), 1e-9)
                far, before, straight = 0.0, 0.0, True
                for c in range(a + 1, b + 1):
                    y, x = points[c, 0] - points[a, 0], points[c, 1] - points[a, 1]
                    along = (y * dy + x * dx) / size
                    far = max(far, abs(y * dx - x * dy) / size)
                    straight &= before < along < size
                    before = along
                if far > off or not straight:
                    break
                b += 1
            out[n, 0], out[n, 1] = a, b
            n += 1
            a = b
    return out[:n]


def write_windings(folder: str, radius, zs, rays: Rays, first_turn: int = 0, scale: float = 1.0, every: tuple[int, int] = (4, 4)) -> dict:
    """Write where every so many of the `rays` meet the sheet and on which turn, for `radius` (turns x rows x rays, NaN where nothing was traced).

    The format knows straight rays only, so a bent one is written as straight pieces that share their ends. Rays that meet the
    sheet fewer than twice say nothing about turns and are left out. `scale` multiplies coordinates, e.g. 4 where the
    prediction is 4 times coarser than the scan. Returns the manifest.
    """
    rows, cols = np.arange(0, radius.shape[1], every[0]), np.arange(0, radius.shape[2], every[1])
    shards = []
    for start in range(0, len(rows), SHARD):
        part = rows[start : start + SHARD]
        r = np.moveaxis(radius[:, part][:, :, cols], 0, -1).reshape(-1, len(radius))
        met = np.isfinite(r)
        kept = np.flatnonzero(met.sum(1) >= 2)
        if not len(kept):
            continue
        ray, turn = np.nonzero(met[kept])
        t = r[kept][ray, turn]
        order = np.lexsort((t, ray))
        ray, turn, t = ray[order], turn[order], t[order]
        z = np.asarray(zs, float)[part[kept[ray] // len(cols)]]
        points = rays.place(z, cols[kept[ray] % len(cols)], t)
        a, b = _chords(points, np.r_[0, np.cumsum(met[kept].sum(1))], STRAIGHT).T
        way = points[b] - points[a]
        way /= np.maximum(np.hypot(*way.T), 1e-9)[:, None]
        many = b - a + 1
        piece = np.repeat(np.arange(len(a)), many)
        q = np.arange(many.sum()) - np.repeat(np.r_[0, np.cumsum(many)[:-1]], many) + a[piece]
        values = {
            "ray_origin_zyx": np.c_[z[a], points[a]].astype("<f4") * np.float32(scale),
            "ray_step_zyx": np.c_[np.zeros(len(a)), way].astype("<f4"),
            "crossing_offsets": np.r_[0, np.cumsum(many)].astype("<i8"),
            "crossing_t": ((points[q] - points[a][piece]) * way[piece]).sum(1).astype("<f4") * np.float32(scale),
            "crossing_level": (turn[q] + first_turn).astype("<i2"),
            "seed_winding": (turn[a] + first_turn).astype("<i2"),
        }
        name = f"rows_{part[0]:05d}"
        os.makedirs(os.path.join(folder, name), exist_ok=True)
        arrays = {k: _save(os.path.join(folder, name), k, v) for k, v in values.items()}
        shards.append({"name": name, "num_retained_rays": len(a), "num_crossings": len(q), "arrays": arrays})
    if not shards:
        raise ValueError("No ray meets the sheet twice, so there are no turns to write.")
    manifest = {
        "artifact_type": FORMAT,
        "format_version": VERSION,
        "coordinate_order": "zyx",
        "coordinate_space": "reference zarr scale-0 voxels",
        "source": "detour-roll",
        "num_rays": sum(s["num_retained_rays"] for s in shards),
        "num_crossings": sum(s["num_crossings"] for s in shards),
        "shards": shards,
    }
    manifest["fingerprint"] = fingerprint(manifest)
    with open(os.path.join(folder, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
    return manifest
