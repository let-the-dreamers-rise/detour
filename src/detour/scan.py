"""Looks at a traced sheet in the scan itself: is it papyrus, and what does it look like laid flat?"""

import numpy as np
from scipy.ndimage import map_coordinates

EDGE_REACH = 6  # voxels to either side in which the blank outside of the scan mask must not appear
EDGE_SHARE = 0.5  # share of blank neighbours above which a surface is the mask's edge
DEPTH = 3  # the flat image shows the brightest voxel this far to either side


def matching_level(scan, prediction_shape) -> int:
    """The level of `scan` that has the prediction's own voxels."""
    seen = []
    for level in range(8):
        try:
            shape = tuple(scan.meta(level)["shape"])
        except FileNotFoundError:
            break
        seen.append(shape)
        if all(abs(a - b) <= 2 for a, b in zip(shape, prediction_shape)):
            return level
    raise ValueError(f"No level of the scan has the prediction's shape {tuple(prediction_shape)}; found {seen}. Use the scan the prediction was made from.")


def chunks_near(chunks, points, directions, offsets) -> set:
    """Indices (z, y, x) of the chunks that linear interpolation reads at `points` moved by each offset along `directions`."""
    size = np.array(chunks)[::-1]
    reach = np.abs(offsets).max() + 1
    first = np.floor((points.min(0) - reach) / size).astype(int)
    seen = np.zeros(np.floor((points.max(0) + reach) / size).astype(int) - first + 1, bool)
    for o in offsets:
        voxel = np.floor(points + o * directions).astype(int)
        low, high = voxel // size - first, (voxel + 1) // size - first
        for corner in np.ndindex(2, 2, 2):
            seen[tuple(np.where(corner, high, low).T)] = True
    return {tuple(int(v) for v in (i + first)[::-1]) for i in np.argwhere(seen)}


def sample(scan, level: int, points, directions, offsets, rows_at_once: int = 256):
    """Scan values at `points` (rows x columns x xyz) moved by each offset along `directions`; NaN where there is no point."""
    out = np.full((len(offsets),) + points.shape[:2], np.nan, "f4")
    pad = int(np.abs(offsets).max()) + 2
    for a in range(0, len(points), rows_at_once):
        p, d = points[a : a + rows_at_once], directions[a : a + rows_at_once]
        ok = np.isfinite(p).all(-1) & np.isfinite(d).all(-1)
        if not ok.any():
            continue
        p, d = p[ok], d[ok]
        low, high = np.floor(p.min(0)).astype(int) - pad, np.ceil(p.max(0)).astype(int) + pad
        block = scan.read(level, tuple((int(low[k]), int(high[k])) for k in (2, 1, 0)), chunks_near(scan.meta(level)["chunks"], p, d, offsets))
        for n, o in enumerate(offsets):
            q = p + o * d - low
            out[n, a : a + rows_at_once][ok] = map_coordinates(block, [q[:, 2], q[:, 1], q[:, 0]], order=1, prefilter=False, output="f4")
    return out


def on_mask_edge(scan, level: int, sheet) -> bool:
    """True where the surface follows the blank border of a masked scan and not papyrus."""
    values = sample(scan, level, sheet.points[::4, ::4], sheet.directions[::4, ::4], [-EDGE_REACH, EDGE_REACH], 32)
    ok = np.isfinite(values[0])
    return bool(ok.any() and (values.min(0)[ok] <= 0).mean() > EDGE_SHARE)


def flat_image(scan, level: int, points, directions, zoom: int):
    """The sheet laid flat at one voxel per pixel, 8-bit, 0 where nothing was traced."""

    def fine(a):
        rows, cols = (np.arange((n - 1) * zoom) / zoom for n in a.shape[:2])
        i, j = rows.astype(int), cols.astype(int)
        s, t = (rows - i)[:, None, None], (cols - j)[None, :, None]
        top = (1 - t) * a[i][:, j] + t * a[i][:, j + 1]
        return (1 - s) * top + s * ((1 - t) * a[i + 1][:, j] + t * a[i + 1][:, j + 1])

    image = sample(scan, level, fine(points), fine(directions), range(-DEPTH, DEPTH + 1)).max(0)
    seen = np.isfinite(image)
    if not seen.any():
        return np.zeros(image.shape, "u1")
    low, high = np.percentile(image[seen], [1, 99.5])
    return np.where(seen, 1 + 254 * np.clip((image - low) / max(high - low, 1e-6), 0, 1), 0).astype("u1")
