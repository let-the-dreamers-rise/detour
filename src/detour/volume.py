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

import numcodecs
import numpy as np

KEEP_BYTES = 512 * 2**20  # downloaded chunks kept in memory, since neighbouring sheets need the same ones
REPORT_SECONDS = 15  # how often a long download says how far it is


class Prediction:
    """A surface prediction pyramid. Boxes are given and returned in level-0 voxels, z y x."""

    def __init__(self, path: str, threads: int = 16):
        if path.startswith("s3://"):
            bucket, _, key = path[5:].partition("/")
            path = f"https://{bucket}.s3.amazonaws.com/{key}"
        self.path = path.rstrip("/")
        self.remote = self.path.startswith(("http://", "https://"))
        self.threads = threads
        self._meta = {}
        self._kept = collections.OrderedDict()
        self._kept_bytes = self.received = 0
        self._lock = threading.Lock()
        self._reported = time.monotonic()
        self.shape = tuple(self.meta(0)["shape"])

    def _get(self, key: str) -> bytes | None:
        """The bytes of one object, or None where the store does not hold it (an empty chunk)."""
        if not self.remote:
            file = os.path.join(self.path, key)
            if not os.path.exists(file):
                return None
            with open(file, "rb") as f:
                return f.read()
        for attempt in range(5):
            try:
                with urllib.request.urlopen(f"{self.path}/{key}", timeout=60) as r:
                    return r.read()
            except urllib.error.HTTPError as e:
                if e.code in (403, 404):
                    return None
                if attempt == 4:
                    raise
            except (OSError, http.client.HTTPException) as e:
                if attempt == 4:
                    raise ConnectionError(f"Could not download {self.path}/{key} after 5 tries: {e}") from e
            time.sleep(2**attempt)
        return None

    def _chunk(self, key: str) -> bytes | None:
        """Like `_get`, but downloads a chunk only once while it is among the last `KEEP_BYTES` used."""
        if not self.remote:
            return self._get(key)
        with self._lock:
            if key in self._kept:
                self._kept.move_to_end(key)
                return self._kept[key]
        raw = self._get(key)
        size = len(raw or b"")
        with self._lock:
            self.received += size
            if key not in self._kept:
                self._kept[key] = raw
                self._kept_bytes += size
            while self._kept_bytes > KEEP_BYTES:
                self._kept_bytes -= len(self._kept.popitem(last=False)[1] or b"")
            if time.monotonic() - self._reported > REPORT_SECONDS:
                self._reported = time.monotonic()
                print(f"downloading {self.path.rsplit('/', 1)[-1]}: {self.received / 1e6:,.0f} MB so far", file=sys.stderr, flush=True)
        return raw

    def meta(self, level: int) -> dict:
        if level not in self._meta:
            raw = self._get(f"{level}/.zarray")
            if raw is None:
                raise FileNotFoundError(
                    f"{self.path} has no level {level} (.zarray not found). "
                    "DETOUR reads OME-Zarr version 2 surface predictions with levels 0 and 1."
                )
            self._meta[level] = json.loads(raw)
        return self._meta[level]

    def read(self, level: int, box, only=None) -> np.ndarray:
        """Voxels of `box` ((z0, z1), (y0, y1), (x0, x1)) in that level's own voxels; outside the volume is 0.

        With `only`, a set of chunk indices (z, y, x), the other chunks are not read and stay 0."""
        m = self.meta(level)
        if m.get("order", "C") != "C" or m.get("filters"):
            raise ValueError("Only C-ordered arrays without filters are supported.")
        chunks, sep = m["chunks"], m.get("dimension_separator", ".")
        codec = numcodecs.get_codec(m["compressor"]) if m["compressor"] else None
        dtype = np.dtype(m["dtype"])
        out = np.zeros([b - a for a, b in box], dtype)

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
            out[tuple(dst)] = data[tuple(src)]

        ranges = [range(max(a, 0) // c, -(-min(b, n) // c)) for (a, b), c, n in zip(box, chunks, m["shape"])]
        jobs = [(z, y, x) for z in ranges[0] for y in ranges[1] for x in ranges[2]]
        if only is not None:
            jobs = [j for j in jobs if j in only]
        with cf.ThreadPoolExecutor(self.threads) as pool:
            list(pool.map(one, jobs))
        return out
