"""Where the fan of rays starts: a scroll axis from a file, or one fitted to the sheets in the box."""

import json

import numpy as np
from scipy import ndimage as ndi

from .volume import download, web_address

FLAT_DISTANCE = 1500.0  # distance of the virtual centre where the sheets are close to flat
MAX_DISTANCE = 3000.0


class Axis:
    """A centre (x, y) for every z, interpolated between control points."""

    def __init__(self, z, x, y, source: str):
        order = np.argsort(z)
        self.z, self.x, self.y = (np.asarray(v, float)[order] for v in (z, x, y))
        self.source = source

    def at(self, z):
        return np.c_[np.interp(z, self.z, self.x), np.interp(z, self.z, self.y)]


def control_points(axis: Axis, times: float = 1.0) -> list[dict]:
    """The points of an axis as an umbilicus file holds them, with all lengths multiplied by `times`."""
    return [{"x": x * times, "y": y * times, "z": z * times} for x, y, z in zip(axis.x.tolist(), axis.y.tolist(), axis.z.tolist())]


def load_axis(path: str, divide: float = 1.0) -> Axis:
    """An umbilicus JSON file, here or on the web, with `control_points` of x, y, z; `divide` maps them into prediction voxels."""
    address = web_address(path)
    if address is None:
        with open(path) as f:
            points = json.load(f)["control_points"]
    else:
        raw = download(address)
        if raw is None:
            raise FileNotFoundError(f"There is no axis at {address}.")
        points = json.loads(raw)["control_points"]
    x, y, z = (np.array([p[k] for p in points], float) / divide for k in "xyz")
    return Axis(z, x, y, path)


def fit_axis(mask, box, tile: int = 32) -> tuple[Axis, float]:
    """Centre whose rays cross the sheets of `mask` (level 1, over `box`) most squarely, and the median angle error.

    Falls back to a distant centre along the mean sheet normal where the sheets are nearly flat.
    """
    points, normals, weights = [], [], []
    for k in np.linspace(0, len(mask) - 1, 7).astype(int)[1:-1]:
        s = ndi.gaussian_filter((mask[k] > 0).astype("f4"), 2)
        gy, gx = ndi.sobel(s, 0), ndi.sobel(s, 1)
        h, w = (n // tile * tile for n in s.shape)
        xx, yy, xy = (a[:h, :w].reshape(h // tile, tile, w // tile, tile).sum((1, 3)) for a in (gx * gx, gy * gy, gx * gy))
        size = np.hypot(xx - yy, 2 * xy)
        keep = (xx + yy) > 1e-3
        angle = 0.5 * np.arctan2(2 * xy, xx - yy)
        i, j = np.nonzero(keep)
        points.append(np.c_[(j + 0.5) * tile * 2 + box[2][0], (i + 0.5) * tile * 2 + box[1][0]])
        normals.append(np.c_[np.cos(angle[keep]), np.sin(angle[keep])])
        weights.append(size[keep])
    p, n, w = (np.concatenate(v) for v in (points, normals, weights))
    if len(p) < 4:
        raise ValueError("The box holds almost no predicted sheet, so no axis can be fitted. Move the box or the seed.")
    t = np.c_[-n[:, 1], n[:, 0]]
    mid = np.average(p, axis=0, weights=w)

    def error(c):
        ray = p - c
        cos = np.abs((ray * n).sum(1)) / np.maximum(np.hypot(*ray.T), 1e-9)
        a = np.degrees(np.arccos(np.clip(cos, 0, 1)))
        o = np.argsort(a)
        return float(a[o][np.searchsorted(np.cumsum(w[o]), w.sum() / 2)])

    main = np.linalg.eigh((n * w[:, None]).T @ n)[1][:, 1]
    options = [mid - FLAT_DISTANCE * main, mid + FLAT_DISTANCE * main]
    a = (t * w[:, None]).T @ t
    c = np.linalg.lstsq(a, (t * w[:, None]).T @ (t * p).sum(1), rcond=None)[0]
    far = np.hypot(*(c - mid))
    inside = box[2][0] - 100 < c[0] < box[2][1] + 100 and box[1][0] - 100 < c[1] < box[1][1] + 100
    if far < MAX_DISTANCE and not inside:
        options.append(c)
    errors = [error(o) for o in options]
    best = int(np.argmin(errors))
    c = options[best]
    source = "fitted centre" if best == 2 else "distant centre along the sheet normal"
    return Axis([0.0], [c[0]], [c[1]], source), errors[best]
