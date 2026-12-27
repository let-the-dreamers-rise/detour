"""Writes turn numbers in the format that villa's spiral fitter reads, so that no turn has to be marked by hand."""

import copy
import hashlib
import json
import os

import numpy as np

FORMAT = "winding_inference_crossings"
VERSION = 1
SHARD = 128  # rows of the grid in one shard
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


def write_windings(folder: str, radius, zs, centre, angle, first_turn: int = 0, scale: float = 1.0, every: tuple[int, int] = (4, 4)) -> dict:
    """Write one ray from the axis for every `every` rows and rays of `radius` (turns x rows x rays, NaN where no sheet was traced).

    A ray lists where it meets the sheet and on which turn. Rays that meet it fewer than twice say nothing about turns and
    are left out. `scale` multiplies coordinates, e.g. 4 where the prediction is 4 times coarser than the scan. Returns the manifest.
    """
    rows, cols = np.arange(0, radius.shape[1], every[0]), np.arange(0, radius.shape[2], every[1])
    way = np.c_[np.zeros(len(cols)), np.sin(angle[cols]), np.cos(angle[cols])]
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
        i, j = part[kept // len(cols)], kept % len(cols)
        values = {
            "ray_origin_zyx": np.c_[zs[i], centre[i, 1], centre[i, 0]].astype("<f4") * np.float32(scale),
            "ray_step_zyx": way[j].astype("<f4"),
            "crossing_offsets": np.r_[0, np.cumsum(met[kept].sum(1))].astype("<i8"),
            "crossing_t": t[order].astype("<f4") * np.float32(scale),
            "crossing_level": (turn[order] + first_turn).astype("<i2"),
            "seed_winding": (met[kept].argmax(1) + first_turn).astype("<i2"),
        }
        name = f"rows_{part[0]:05d}"
        os.makedirs(os.path.join(folder, name), exist_ok=True)
        arrays = {k: _save(os.path.join(folder, name), k, v) for k, v in values.items()}
        shards.append({"name": name, "num_retained_rays": len(kept), "num_crossings": len(t), "arrays": arrays})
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
