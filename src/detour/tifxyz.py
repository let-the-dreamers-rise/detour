"""Writes a traced sheet as a tifxyz folder, the mesh format that VC3D and villa open."""

import hashlib
import json
import os
import re
import uuid

import numpy as np
import tifffile

from .scan import flat_image

SPACING = 8.0  # voxels between output columns, as between rows


def even_grid(sheet):
    """Points, scores and ray directions on a grid with even column spacing, cropped to the traced part; NaN marks no surface."""
    p, s = sheet.points, np.where(sheet.bridged, 0.0, sheet.score)
    step = np.linalg.norm(np.diff(p, axis=1), axis=-1)
    seen = np.isfinite(step).any(0)
    if not seen.any():
        raise ValueError("The trace is too small to write as a surface.")
    width = np.interp(np.arange(len(seen)), np.flatnonzero(seen), [np.nanmedian(step[:, j]) for j in np.flatnonzero(seen)])
    along = np.r_[0, np.cumsum(width)]
    valid = np.isfinite(p[..., 0])
    cols = np.flatnonzero(valid.any(0))
    rows = np.flatnonzero(valid.any(1))
    u = np.arange(along[cols[0]], along[cols[-1]] + 1e-6, SPACING)
    f = np.interp(u, along, np.arange(len(along)))
    j = np.minimum(np.floor(f + 1e-9).astype(int), len(along) - 2)
    t = np.clip(f - j, 0, 1)[None, :, None]
    layers = np.dstack([p, s, sheet.directions])[rows[0] : rows[-1] + 1]
    left, right = layers[:, j], layers[:, j + 1]
    # a column that falls on a ray needs only that ray, so holes do not grow
    out = np.where(t < 1e-6, left, np.where(t > 1 - 1e-6, right, (1 - t) * left + t * right))
    return out[..., :3], out[..., 3], out[..., 4:]


def write_flat(sheet, folder: str, scan, level: int):
    """Write flat.tif, the scan's own voxels along the sheet, so that its fibres can be checked by eye."""
    points, _, directions = even_grid(sheet)
    zoom = int(SPACING)
    image = np.pad(flat_image(scan, level, points, directions, zoom), (0, zoom))  # VC3D wants whole multiples of the grid
    tifffile.imwrite(os.path.join(folder, "flat.tif"), image, compression="zlib")


def identity(folder: str, points: np.ndarray) -> dict:
    """Name and id of a sheet. VC3D's importer refuses an id that is not a real UUID; this one follows the points."""
    digest = hashlib.sha256(np.ascontiguousarray(points).tobytes()).hexdigest()
    return {"uuid": str(uuid.uuid5(uuid.NAMESPACE_OID, digest)), "name": os.path.basename(os.path.normpath(folder))}


def frame(prediction: str, coords: float) -> dict:
    """The scan that the coordinates belong to and their scale in it. VC3D opens no sheet without them.

    Both are read from the published name of a prediction, <scan id>-...-L<level>-..., and left out under any other name.
    """
    name = re.match(r"(\d{14})-.*-L(\d)\b", os.path.basename(prediction.rstrip("/")))
    return {"coordinates": {"volume_uuid": name[1], "scale_factor": coords / 2 ** int(name[2])}} if name else {}


def write_tifxyz(sheet, folder: str, scale: float = 1.0, voxel_um: float | None = None, source: str = "") -> dict:
    """Write x.tif, y.tif, z.tif, score.tif and meta.json. `scale` multiplies coordinates, e.g. 4 for the full scan."""
    p, s, _ = even_grid(sheet)
    p = p * scale
    ok = np.isfinite(p).all(-1)
    os.makedirs(folder, exist_ok=True)
    for k, name in enumerate("xyz"):
        tifffile.imwrite(os.path.join(folder, f"{name}.tif"), np.where(ok, p[..., k], -1).astype("f4"))
    tifffile.imwrite(os.path.join(folder, "score.tif"), np.where(ok & np.isfinite(s), s, 0).astype("f4"))
    area = sheet.area * scale**2
    meta = {
        "format": "tifxyz",
        "type": "seg",
        **identity(folder, np.where(ok[..., None], p, -1).astype("f4")),
        "source": "detour",
        "target_volume": source,
        **frame(source, scale),
        "scale": [1 / (SPACING * scale)] * 2,
        "seed": [float(v) * scale for v in sheet.seed],
        "bbox": [(p[ok].min(0)).tolist(), (p[ok].max(0)).tolist()],
        "area_vx2": area,
        "self_check_support": sheet.support,
        "self_check_passed": not sheet.refused,
        "windows": sheet.windows,
        "bridged_share": float(sheet.bridged.sum() / max(np.isfinite(sheet.radius).sum(), 1)),
    }
    if voxel_um:
        meta["area_cm2"] = area * (voxel_um * 1e-4) ** 2
    with open(os.path.join(folder, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    return meta
