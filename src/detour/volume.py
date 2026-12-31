"""Reads a box out of an OME-Zarr v2 surface prediction, from a folder or over HTTP(S)."""

import collections
import concurrent.futures as cf
import http.client
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass

import numcodecs
import numpy as np

KEEP_BYTES = 512 * 2**20  # downloaded chunks kept in memory, since neighbouring sheets need the same ones
REPORT_SECONDS = 15  # how often a long download says how far it is


def web_address(path: str) -> str | None:
    """The https:// address of a path on the web or of the form s3://bucket/key; None for a path on this computer."""
    if path.startswith("s3://"):
        bucket, _, key = path[5:].partition("/")
        return f"https://{bucket}.s3.amazonaws.com/{key}"
    return path if path.startswith(("http://", "https://")) else None


def download(address: str) -> bytes | None:
    """What lies at an address, or None where there is nothing. Tries five times before it gives up."""
    for attempt in range(5):
        try:
            with urllib.request.urlopen(address, timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code in (403, 404):
                return None
            if attempt == 4:
                raise
        except (OSError, http.client.HTTPException) as e:
            if attempt == 4:
                raise ConnectionError(f"Could not download {address} after 5 tries: {e}") from e
        time.sleep(2**attempt)
    return None


class Prediction:
    """A volume at several sizes of voxels, such as a surface prediction. Boxes are given and returned in voxels of the level that is read, z y x."""

    def __init__(self, path: str, threads: int = 16, keep: int = KEEP_BYTES, finest: int = 0):
        self.remote = web_address(path) is not None
        self.path = (web_address(path) or path).rstrip("/")
        self.threads, self.keep = threads, keep
        self._meta = {}
        self._kept, self._coming = collections.OrderedDict(), {}
        self._kept_bytes = self.received = 0
        self._lock = threading.Lock()
        self._reported = time.monotonic()
        self.shape = tuple(self.meta(finest)["shape"])

    def _get(self, key: str) -> bytes | None:
        """The bytes of one object, or None where the store does not hold it (an empty chunk)."""
        if not self.remote:
            file = os.path.join(self.path, key)
            if not os.path.exists(file):
                return None
            with open(file, "rb") as f:
                return f.read()
        return download(f"{self.path}/{key}")

    def _chunk(self, key: str) -> bytes | None:
        """Like `_get`, but downloads a chunk only once while it is among the last `keep` bytes used, however many threads ask for it."""
        if not self.remote:
            return self._get(key)
        with self._lock:
            if key in self._kept:
                self._kept.move_to_end(key)
                return self._kept[key]
            coming, first = self._coming.get(key), key not in self._coming
            if first:
                coming = self._coming[key] = cf.Future()
        if not first:
            return coming.result()
        try:
            raw = self._get(key)
        except BaseException as e:
            with self._lock:
                del self._coming[key]
            coming.set_exception(e)
            raise
        self._keep(key, raw)
        coming.set_result(raw)
        return raw

    def _keep(self, key: str, raw: bytes | None):
        size = len(raw or b"")
        with self._lock:
            del self._coming[key]
            self.received += size
            self._kept[key] = raw
            self._kept_bytes += size
            while self._kept_bytes > self.keep:
                self._kept_bytes -= len(self._kept.popitem(last=False)[1] or b"")
            if time.monotonic() - self._reported > REPORT_SECONDS:
                self._reported = time.monotonic()
                print(f"downloading {self.path.rsplit('/', 1)[-1]}: {self.received / 1e6:,.0f} MB so far", file=sys.stderr, flush=True)

    def meta(self, level: int) -> dict:
        if level not in self._meta:
            raw = self._get(f"{level}/.zarray")
            if raw is None:
                raise FileNotFoundError(f"{self.path} has no level {level} (.zarray not found). DETOUR reads OME-Zarr version 2.")
            self._meta[level] = json.loads(raw)
        return self._meta[level]

    def read(self, level: int, box, only=None, planes=None) -> np.ndarray:
        """Voxels of `box` ((z0, z1), (y0, y1), (x0, x1)) in that level's own voxels; outside the volume is 0.

        With `only`, a set of chunk indices (z, y, x), the other chunks are not read and stay 0. With `planes`, growing plane
        numbers, only those planes are kept, one behind the other, and the z of `box` is not used."""
        m = self.meta(level)
        if m.get("order", "C") != "C" or m.get("filters"):
            raise ValueError("Only C-ordered arrays without filters are supported.")
        chunks, sep = m["chunks"], m.get("dimension_separator", ".")
        codec = numcodecs.get_codec(m["compressor"]) if m["compressor"] else None
        dtype = np.dtype(m["dtype"])
        if planes is not None:
            planes = np.asarray(planes, int)
            box = ((int(planes[0]), int(planes[-1]) + 1), *box[1:])
        out = np.zeros([b - a if k or planes is None else len(planes) for k, (a, b) in enumerate(box)], dtype)

        def one(index):
            raw = self._chunk(f"{level}/" + sep.join(map(str, index)))
            if raw is None:
                return
            data = np.frombuffer(codec.decode(raw) if codec else raw, dtype).reshape(chunks)
            src, dst = [], []
            for i, c, (a, b), n in zip(index, chunks, box, m["shape"]):
                lo, hi = max(a, i * c), min(b, (i + 1) * c, n)
                src.append(slice(lo - i * c, hi - i * c))
                dst.append(slice(lo - a, hi - a))
            if planes is not None:
                a, b = np.searchsorted(planes, [index[0] * chunks[0], min((index[0] + 1) * chunks[0], m["shape"][0])])
                dst[0], data, src[0] = slice(a, b), data[planes[a:b] - index[0] * chunks[0]], slice(None)
            out[tuple(dst)] = data[tuple(src)]

        ranges = [range(max(a, 0) // c, -(-min(b, n) // c) if a < n else 0) for (a, b), c, n in zip(box, chunks, m["shape"])]
        if planes is not None:
            ranges[0] = [z for z in ranges[0] if z in set(planes // chunks[0])]
        jobs = [(z, y, x) for z in ranges[0] for y in ranges[1] for x in ranges[2]]
        if only is not None:
            jobs = [j for j in jobs if j in only]
        with cf.ThreadPoolExecutor(self.threads) as pool:
            list(pool.map(one, jobs))
        return out


@dataclass
class View:
    """One level of a volume as it lies in space, where lengths are not counted in its own voxels."""

    volume: Prediction
    level: int
    size: float = 1.0  # length of a voxel of this level
    half: float = 0.0  # how far the middle of its first voxel lies from the origin, in its voxels

    @classmethod
    def of(cls, volume: Prediction, level: int, depth: int, pace: float) -> "View":
        """A level whose voxels hold 2 ** `depth` voxels of the scan on each side, when the unit of length is `pace` voxels of the scan."""
        return cls(volume, level, 2**depth / pace, (2**depth - 1) / 2 ** (depth + 1))

    @property
    def shape(self):
        return self.volume.meta(self.level)["shape"]

    @property
    def chunks(self):
        return self.volume.meta(self.level)["chunks"]

    def coarser(self) -> "View | None":
        """The next level, whose voxels are twice as large, if there is one."""
        try:
            self.volume.meta(self.level + 1)
        except FileNotFoundError:
            return None
        return View(self.volume, self.level + 1, 2 * self.size, (1 + 2 * self.half) / 4)

    def read(self, box, only=None, planes=None) -> np.ndarray:
        return self.volume.read(self.level, box, only, planes)
