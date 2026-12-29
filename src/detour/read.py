"""The `detour-read` command: finds the ink on surfaces straight from the scan, with open models, and draws the writing.

Every surface is laid flat row by row, as `detour-layers` does it, and read in windows that overlap. Only the rows that are being read
are held in memory, so even a whole scroll is read without its flat layers being written first. A run that was stopped goes on where
it was.
"""

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from collections import deque
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor

import imagecodecs
import numpy as np
import tifffile
from numba import get_num_threads, set_num_threads
from scipy.ndimage import uniform_filter

from .catalog import scroll_name
from .ink import LAYERS, MODELS, SIDE, Model, weights_file
from .layers import Flat, between, prepared, read_surface, rows_between, scan_options
from .lettering import with_foot
from .tifxyz import surface_area, surface_name
from .volume import Prediction

MODEL = "argus-v3"
STEP = 256  # pixels from window to window
SOME = 0.1  # share of a window that has to hold papyrus for it to be read
TOGETHER = 4  # surfaces that are read side by side, since neighbours pass through the same parts of the scan
AHEAD = 2  # rows of windows that are under way, one laid flat while another is read
PART = 512  # columns that are laid flat at once
BATCH = 4  # windows that a graphics card reads at once
SMALLER = 2  # times on each side, for the picture to look at
EVEN = 2500.0  # micrometres over which the brightness of the papyrus is evened out in it
REPORT_SECONDS = 15
OFFSETS = np.arange(LAYERS) - (LAYERS - 1) / 2
WEIGHT = np.outer(np.hanning(SIDE), np.hanning(SIDE)).astype(np.float32)  # of the pixels of a window, which reads best in its middle
WEIGHT = np.maximum(WEIGHT / WEIGHT.max(), 1e-3)
DARK, LIGHT, INK = (np.array(colour, np.float32) for colour in ((112, 78, 44), (240, 217, 175), (20, 13, 10)))
BLANK = 12  # brightness up to which the scan holds nothing, since what lies outside the scroll is masked


def places(length: int, step: int) -> list[int]:
    """First pixels of the windows along a side, the last one flush with its end."""
    return [*range(0, max(length - SIDE, 0), step), max(length - SIDE, 0)]


def nearby(values: np.ndarray, known: np.ndarray, wide: int) -> np.ndarray:
    """For every pixel the mean of the values within `wide` pixels of it, those next to it counting most, where they are `known` (1, else 0)."""
    total, count = (uniform_filter(uniform_filter(a, wide), wide) for a in (values * known, known))
    return total / np.maximum(count, 1e-3)


def drawn(ink: np.ndarray, papyrus: np.ndarray, there: np.ndarray, wide: int) -> np.ndarray:
    """The writing as a picture for people: ink in black on the papyrus as the scan shows it, white where there is no surface.

    The papyrus is as bright on average within every `wide` pixels, and plain where the scan holds nothing.
    """
    known, sheet = (there & (papyrus > BLANK)).astype(np.float32), papyrus.astype(np.float32)
    away = (sheet - nearby(sheet, known, wide)) * known
    tone = np.clip(0.62 + 0.17 * away / max(np.sqrt((away**2).sum() / max(known.sum(), 1)), 1), 0, 1)[..., None]
    black = np.clip((ink / 255.0 - 0.15) / 0.65, 0, 1)[..., None]
    black = 0.95 * black**2 * (3 - 2 * black)
    page = (DARK + (LIGHT - DARK) * tone) * (1 - black) + INK * black
    return np.where(there[..., None], page, 255).astype(np.uint8)


class Page:
    """The writing on one surface: a picture that grows from top to bottom while windows of its layers are read.

    What lies between two heights is read as it would be in the whole. The picture always has the shape of the whole surface.
    """

    def __init__(self, surface: str, out: str, level: int, heights: tuple[float, float] | None, settings: dict):
        points, spacing = read_surface(surface)
        rows = rows_between(points, heights, surface)
        self.name, self.flat, self.reverse = surface_name(surface), Flat(points, spacing, level), settings["reverse"]
        self.path, self.work, self.wanted = os.path.join(out, self.name), os.path.join(out, "work", self.name), self.flat.points[rows]
        self.begin, self.end = int(rows.start / self.flat.step + 1e-6), int((rows.stop - 1) / self.flat.step) + 1  # rows of the picture
        self.size = tuple(max(n, SIDE) for n in self.flat.shape)
        tops, lefts = (places(n, settings["step"]) for n in self.size)
        self.tops = [top for top in tops if self.begin < top + SIDE and top < self.end]
        self.windows = [[left for left in lefts if self._nodes(top, left).mean() >= SOME] for top in self.tops]
        about = settings | {"surface": hashlib.sha256(self.wanted.tobytes()).hexdigest(), "shape": list(self.flat.shape)}
        self.state = self._begun(about) or about | {"rows": self.begin}
        self.layers, self.top = None, 0
        self.sums = np.zeros((2, SIDE, self.size[1]), np.float32)  # of ink times weight, and of weights

    def _nodes(self, top: int, left: int) -> np.ndarray:
        """Which nodes of a window hold papyrus."""
        side = round(SIDE * self.flat.step)
        row, col = round(top * self.flat.step), round(left * self.flat.step)
        out, there = np.zeros((side, side), bool), np.isfinite(self.flat.points[row : row + side, col : col + side, 0])
        out[: there.shape[0], : there.shape[1]] = there
        return out

    def _begun(self, about: dict) -> dict | None:
        """What an earlier run has left, if it read the same surface in the same way."""
        if not os.path.exists(f"{self.work}.json"):
            return None
        with open(f"{self.work}.json") as f:
            state = json.load(f)
        if any(state.get(key) != value for key, value in about.items()):
            raise ValueError(f"{self.path} was read from another surface or with other settings. Choose another output folder, or delete it.")
        return state if os.path.exists(f"{self.path}.tif" if "found" in state else f"{self.work}.npy") else None

    def first(self) -> int:
        """The first row of windows that still has something to add to the picture."""
        return next((k for k, top in enumerate(self.tops) if top + SIDE > self.state["rows"]), len(self.tops))

    def along(self, row: int) -> float:
        """How far on in the scan a row of windows lies, in the direction in which the rows run; -infinity where there is nothing to read."""
        z = self.flat.points[round(self.tops[row] * self.flat.step) :, :, 2][: round(SIDE * self.flat.step)]
        return float(np.nanmean(z) * (-1 if np.nanmedian(np.diff(z, axis=0)) < 0 else 1)) if self.windows[row] else -np.inf

    def turn_to(self, row: int):
        """Makes room for the layers of a row of windows, and keeps those that the row before it has in common with it."""
        top, before = self.tops[row], self.layers
        kept = 0 if before is None else max(self.top + SIDE - top, 0)
        self.layers, self.top = np.zeros((LAYERS, SIDE, self.size[1]), np.uint8), top
        if kept:
            self.layers[:, :kept] = before[:, SIDE - kept :]
        self.fresh = np.arange(top + kept, min(top + SIDE, self.flat.shape[0]))

    def lay(self, scan: Prediction, left: int):
        """Lays one part of the row flat."""
        cols = np.arange(left, min(left + PART, self.flat.shape[1]))
        layers = self.flat.layers(scan, self.fresh, cols, OFFSETS)
        self.layers[:, self.fresh - self.top, left : left + len(cols)] = layers[::-1] if self.reverse else layers

    def read(self, models: list[Model], row: int, layers: np.ndarray | None, many: int):
        """Reads a row of windows, `many` at once, and writes the rows of the picture that no later window reaches."""
        for some in (self.windows[row][k : k + many] for k in range(0, len(self.windows[row]), many)):
            windows = np.stack([layers[..., left : left + SIDE] for left in some])
            for left, ink in zip(some, np.mean([model.read(windows) for model in models], axis=0)):
                self.sums[:, :, left : left + SIDE] += np.stack([ink * WEIGHT, WEIGHT])
        top, end = self.tops[row], self.tops[row + 1] if row + 1 < len(self.tops) else self.tops[row] + SIDE
        rows, cols = np.arange(max(top, self.state["rows"]), min(end, self.end)), np.arange(self.flat.shape[1])
        new = not os.path.exists(f"{self.work}.npy")
        picture = np.lib.format.open_memmap(f"{self.work}.npy", "w+" if new else "r+", np.uint8, (2, *self.flat.shape))
        if len(rows) and layers is not None:
            ink, weight = self.sums[:, rows - top, : len(cols)]
            picture[0, rows] = np.where(self._there(rows, cols), np.rint(255 * ink / np.maximum(weight, WEIGHT.min())), 0)
            picture[1, rows] = layers[LAYERS // 2, rows - top, : len(cols)]
        picture.flush()
        self.sums = np.concatenate([self.sums[:, end - top :], np.zeros((2, end - top, self.size[1]), np.float32)], 1)
        self._keep(rows=max(end, self.state["rows"]))

    def _there(self, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
        """Which pixels hold papyrus."""
        return np.isfinite(between(self.flat.points[..., :1], rows * self.flat.step, cols * self.flat.step)[..., 0])

    def finish(self, um: float, scroll: str | None):
        """Writes the picture as numbers and what was to be read of it for people, and what it holds."""
        picture = np.load(f"{self.work}.npy", mmap_mode="r")
        ink = np.array(picture[0])
        resolution = {"resolution": (1e4 / um, 1e4 / um), "resolutionunit": "CENTIMETER"}
        tifffile.imwrite(f"{self.path}.tif.part", ink, compression="zlib", predictor=True, metadata=None, **resolution)
        high, wide = self.end - self.begin, ink.shape[1]
        rows, cols = (np.arange(max(n // SMALLER, 1)) * SMALLER for n in (high, wide))
        rows += self.begin
        few = [np.mean([p[rows[:, None] + i, cols + j] for i, j in np.ndindex(SMALLER, SMALLER)], 0) for p in picture]
        look = drawn(*few, self._there(rows, cols), round(EVEN / um / SMALLER))
        with open(f"{self.path}.jpg", "wb") as f:
            f.write(imagecodecs.jpeg_encode(with_foot(look, ", ".join(filter(None, (scroll, self.name))), um * SMALLER), 90))
        os.replace(f"{self.path}.tif.part", f"{self.path}.tif")
        found = {"width_mm": wide * um / 1000, "height_mm": high * um / 1000}
        found |= {"area_cm2": surface_area(self.wanted) * (um * 1e-4) ** 2, "ink_cm2": int((ink > 127).sum()) * (um * 1e-4) ** 2}
        self._keep(found=found)
        del picture
        os.remove(f"{self.work}.npy")

    def _keep(self, **more):
        self.state |= more
        with open(f"{self.work}.json.part", "w") as f:
            json.dump(self.state, f, indent=2)
        os.replace(f"{self.work}.json.part", f"{self.work}.json")


def bands(pages: list[Page]) -> Iterator[list[tuple[Page, int]]]:
    """Rows of windows to lay flat together: the next one of every page, where those lie at about the same height."""
    rows = [page.first() for page in pages]
    while left := {k: page.along(rows[k]) for k, page in enumerate(pages) if rows[k] < len(page.tops)}:
        band = [k for k, at in left.items() if at <= min(left.values()) + SIDE / 2]
        yield [(pages[k], rows[k]) for k in band]
        for k in band:
            rows[k] += 1


def lay(scan: Prediction, band: list[tuple[Page, int]]) -> list[np.ndarray | None]:
    """Lays rows of windows of several pages flat, part by part side by side, so that they share what is read of the scan."""
    band = [(page, row) if page.windows[row] else None for page, row in band]
    for page, row in filter(None, band):
        page.turn_to(row)
    parts = [(left / job[0].size[1], k, left) for k, job in enumerate(band) if job for left in range(0, job[0].flat.shape[1], PART)]
    for _, k, left in sorted(parts):
        band[k][0].lay(scan, left)
    return [job and job[0].layers for job in band]


def read_band(models: list[Model], band: list[tuple[Page, int]], layers: list[np.ndarray | None]) -> int:
    """Reads rows of windows that lie flat, and says how many windows that were."""
    many = BATCH if models and models[0].device != "cpu" else 1
    for (page, row), its in zip(band, layers):
        page.read(models, row, its, many)
    return sum(len(page.windows[row]) for page, row in band)


class Progress:
    """Says how many windows are read and how long the rest will take."""

    def __init__(self, begin: float, windows: int):
        self.begin, self.windows, self.done, self.started, self.said = begin, windows, 0, time.monotonic(), time.monotonic()

    def add(self, windows: int):
        self.done, now = self.done + windows, time.monotonic()
        if windows and (now - self.said >= REPORT_SECONDS or self.done == self.windows):
            self.said, left = now, (now - self.started) / self.done * (self.windows - self.done) / 60
            rest = "" if self.done == self.windows else f", about {left / 60:.1f} hours left" if left > 90 else f", about {np.ceil(left):.0f} min left"
            print(f"{now - self.begin:6.0f} s  {self.done:,} of {self.windows:,} windows read{rest}", file=sys.stderr, flush=True)


def fingerprint(path: str) -> str:
    """What tells a file from every other one."""
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def run(args) -> dict[str, dict]:
    begin = time.monotonic()
    if not 1 <= args.step <= SIDE:
        raise ValueError(f"--step must be from 1 to {SIDE}, the side of a window.")
    named, scan, level, um, heights = prepared(args)
    weights = [weights_file(name.strip()) for name in args.model.split(",")]
    settings = {"model": "+".join(map(fingerprint, weights)), "um": um, "step": args.step, "reverse": args.reverse}
    os.makedirs(os.path.join(args.out, "work"), exist_ok=True)

    def page(name: str) -> Page:
        return Page(named[name], args.out, level, heights, settings)

    names, left, found, models = list(named), {}, {}, []
    for name in names:
        one = page(name)
        left[name] = sum(map(len, one.windows[one.first() :]))
    if sum(left.values()):
        models = [Model(path, args.device, args.workers) for path in weights]
        print(f"{time.monotonic() - begin:6.0f} s  {len(names)} surfaces at {um:.1f} µm a pixel", file=sys.stderr, flush=True)
    progress = Progress(begin, sum(left.values()))
    helper = ThreadPoolExecutor(1, initializer=set_num_threads, initargs=(get_num_threads(),))  # numba keeps that number for every thread
    try:
        for some in (names[k : k + TOGETHER] for k in range(0, len(names), TOGETHER)):
            pages, flat = [page(name) for name in some], deque()
            for band in bands(pages):
                flat.append((band, helper.submit(lay, scan, band)))
                if len(flat) == AHEAD:
                    band, layers = flat.popleft()
                    progress.add(read_band(models, band, layers.result()))
            for band, layers in flat:
                progress.add(read_band(models, band, layers.result()))
            for one in pages:
                if "found" not in one.state:
                    one.finish(um, scroll_name(scan.path))
                found[one.name] = one.state["found"]
    finally:
        helper.shutdown(cancel_futures=True)
    with open(os.path.join(args.out, "read.csv"), "w", newline="") as f:
        table = csv.DictWriter(f, ["name", *next(iter(found.values()))])
        table.writeheader()
        table.writerows({"name": name} | {k: round(v, 2) for k, v in row.items()} for name, row in found.items())
    return found


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="detour-read", description="Find the ink on surfaces straight from the scan, with open models, and draw the writing.")
    scan_options(p, "folder for the pictures: <name>.tif with how likely every pixel is ink, <name>.jpg to look at, and the table read.csv")
    models = ", ".join(f"{name} by {model.author}" for name, model in MODELS.items())
    several = "several with commas between them take longer and give the mean of what they see"
    p.add_argument("--model", default=MODEL, help=f"{models}, or the path of a weights file of the same kind; {several} (default: {MODEL})")
    p.add_argument("--step", type=int, default=STEP, help=f"pixels from window to window of {SIDE}; fewer are slower and a little better (default: {STEP})")
    p.add_argument("--reverse", action="store_true", help="read the sheet from its other side")
    p.add_argument("--device", help="where PyTorch works, such as cuda or cpu (default: a graphics card if there is one)")
    args = p.parse_args(argv)
    try:
        found = run(args)
    except (ValueError, OSError, KeyError, TypeError) as e:
        print(f"detour-read: {e}", file=sys.stderr)
        return 1
    for name, row in found.items():
        print("{}: {width_mm:.1f} x {height_mm:.1f} mm, {area_cm2:.1f} cm2 of papyrus, {ink_cm2:.2f} cm2 of it ink".format(name, **row))
    return 0


if __name__ == "__main__":
    sys.exit(main())
