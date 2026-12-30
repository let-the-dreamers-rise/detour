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


def even_columns(layers: np.ndarray, spacing: float = SPACING, crop: bool = True) -> np.ndarray:
    """`layers` (rows x columns x values, x y z first) read anew where the columns lie `spacing` apart; NaN marks no surface.

    With `crop`, rows and columns outside the surface are left out.
    """
    valid = np.isfinite(layers[..., 0])
    step = np.linalg.norm(np.diff(layers[..., :3], axis=1), axis=-1)
    seen = np.isfinite(step).any(0)
    if not seen.any():
        raise ValueError("The trace is too small to write as a surface.")
    width = np.interp(np.arange(len(seen)), np.flatnonzero(seen), [np.nanmedian(step[:, j]) for j in np.flatnonzero(seen)])
    along = np.r_[0, np.cumsum(width)]
    cols = np.flatnonzero(valid.any(0)) if crop else np.arange(valid.shape[1])
    u = np.arange(along[cols[0]], along[cols[-1]] + 1e-6, spacing)
    f = np.interp(u, along, np.arange(len(along)))
    j = np.minimum(np.floor(f + 1e-9).astype(int), len(along) - 2)
    t = np.clip(f - j, 0, 1)[None, :, None]
    left, right = layers[:, j], layers[:, j + 1]
    between = (1 - t) * left + t * right
    out = np.where(np.isfinite(between), between, np.where(t < 0.5, left, right))  # at an edge the nearer ray is enough, so holes do not grow
    rows = np.flatnonzero(np.isfinite(out[..., 0]).any(1))  # of what is written: a point that stands alone in its row may be lost
    return out[rows[0] : rows[-1] + 1] if crop else out


def smoothed(points: np.ndarray, around: int, most: float) -> np.ndarray:
    """`points` (rows x columns x xyz, every row at one z) less their unevenness, with their bends kept; NaN marks no surface.

    The x and y of a point go to where a parabola through the `around` points on each side of it runs, first along its row,
    then across the rows, and never further than `most`. In a direction where one of those points is missing it stays.
    """
    steps = np.arange(-around, around + 1.0)
    weights = np.linalg.pinv(np.stack([steps**0, steps, steps**2], 1))[0]  # with these the points give the middle of their parabola
    even = points[..., :2].copy()
    for axis in (1, 0):
        if even.shape[axis] > 2 * around:
            middle = even[:, around:-around] if axis else even[around:-around]
            fitted = np.lib.stride_tricks.sliding_window_view(even, len(steps), axis) @ weights
            middle[:] = np.where(np.isfinite(fitted), fitted, middle)
    move = even - points[..., :2]
    move *= most / np.maximum(np.linalg.norm(move, axis=-1, keepdims=True), most)
    return np.dstack([points[..., :2] + move, points[..., 2]])


def even_grid(sheet):
    """Points, scores and ray directions on a grid with even column spacing, cropped to the traced part; NaN marks no surface."""
    out = even_columns(np.dstack([sheet.points, np.where(sheet.bridged, 0.0, sheet.score), sheet.directions]))
    return out[..., :3], out[..., 3], out[..., 4:]


def write_flat(sheet, folder: str, scan, level: int):
    """Write flat.tif, the scan's own voxels along the sheet, so that its fibres can be checked by eye."""
    points, _, directions = even_grid(sheet)
    zoom = int(SPACING)
    image = np.pad(flat_image(scan, level, points, directions, zoom), (0, zoom))  # VC3D wants whole multiples of the grid
    tifffile.imwrite(os.path.join(folder, "flat.tif"), image, compression="zlib")


def surface_name(folder: str) -> str:
    """The name of a surface: that of its folder, less a .tifxyz at its end."""
    return os.path.basename(os.path.normpath(folder)).removesuffix(".tifxyz")


def identity(folder: str, points: np.ndarray) -> dict:
    """Name and id of a sheet. VC3D's importer refuses an id that is not a real UUID; this one follows the points."""
    digest = hashlib.sha256(np.ascontiguousarray(points).tobytes()).hexdigest()
    return {"uuid": str(uuid.uuid5(uuid.NAMESPACE_OID, digest)), "name": surface_name(folder)}


def frame(prediction: str, coords: float) -> dict:
    """The scan that the coordinates belong to and their scale in it. VC3D opens no sheet without them.

    Both are read from the published name of a prediction, <scan id>-...-L<level>-..., and left out under any other name.
    """
    name = re.match(r"(\d{14})-.*-L(\d)\b", os.path.basename(prediction.rstrip("/")))
    return {"coordinates": {"volume_uuid": name[1], "scale_factor": coords / 2 ** int(name[2])}} if name else {}


def surface_area(p, every: int = 1) -> float:
    """Area of the quads whose four corners are present, in square voxels.

    With `every`, only every so many-th row and column counts: between close points their unevenness would be taken for area.
    """
    p = p[::every, ::every]
    a = np.linalg.norm(np.cross(p[1:, :-1] - p[:-1, :-1], p[:-1, 1:] - p[:-1, :-1]), axis=-1)
    b = np.linalg.norm(np.cross(p[1:, :-1] - p[1:, 1:], p[:-1, 1:] - p[1:, 1:]), axis=-1)
    return float(np.nansum(a + b) / 2)


def write_surface(
    points, folder: str, spacing: float, made_by: str, prediction: str, coords: float, voxel_um=None, area=None, packed=None, filled=None, **more
) -> dict:
    """Write x.tif, y.tif, z.tif and meta.json for points (rows x columns x xyz) that lie `spacing` apart; NaN marks no surface.

    `coords` is how many times finer the points are than the prediction, `packed` the compression of the images, and `more`
    goes into meta.json as it is. Where `filled` is given, filled.tif is white at the points that it marks and black elsewhere:
    those that were put in where nothing was seen. Returns what meta.json holds.
    """
    ok = np.isfinite(points).all(-1)
    stored = np.where(ok[..., None], points, -1).astype("f4")
    os.makedirs(folder, exist_ok=True)
    for k, name in enumerate("xyz"):
        tifffile.imwrite(os.path.join(folder, f"{name}.tif"), stored[..., k], compression=packed)
    if filled is not None:
        tifffile.imwrite(os.path.join(folder, "filled.tif"), (255 * (filled & ok)).astype("u1"), compression=packed)
    meta = {
        "format": "tifxyz",
        "type": "seg",
        **identity(folder, stored),
        "source": made_by,
        "target_volume": prediction,
        **frame(prediction, coords),
        "scale": [1 / spacing] * 2,
        "bbox": [points[ok].min(0).tolist(), points[ok].max(0).tolist()],
        "area_vx2": surface_area(points) if area is None else area,
        **more,
    }
    if voxel_um:
        meta["area_cm2"] = meta["area_vx2"] * (voxel_um * 1e-4) ** 2
    with open(os.path.join(folder, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    return meta


def write_tifxyz(sheet, folder: str, scale: float = 1.0, voxel_um: float | None = None, source: str = "") -> dict:
    """Write a traced sheet, and its score as score.tif. `scale` multiplies coordinates, e.g. 4 for the full scan."""
    p, s, _ = even_grid(sheet)
    more = {
        "seed": [float(v) * scale for v in sheet.seed],
        "self_check_support": sheet.support,
        "self_check_passed": not sheet.refused,
        "windows": sheet.windows,
        "bridged_share": float(sheet.bridged.sum() / max(np.isfinite(sheet.radius).sum(), 1)),
    }
    meta = write_surface(p * scale, folder, SPACING * scale, "detour", source, scale, voxel_um, sheet.area * scale**2, **more)
    tifffile.imwrite(os.path.join(folder, "score.tif"), np.where(np.isfinite(p[..., 0]) & np.isfinite(s), s, 0).astype("f4"))
    return meta
