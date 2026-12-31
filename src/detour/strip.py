"""The strip of papyrus that a numbered scroll unrolls to, with everything that was read of it in its place.

What was read lies on many surfaces, which overlap, leave gaps and slide from sheet to sheet. On the numbered turns every pixel of them has its one place.
"""

import functools
import glob
import io
import json
import os
from collections.abc import Iterator
from dataclasses import dataclass

import imagecodecs
import numpy as np
import tifffile
from numba import njit, prange
from scipy import ndimage as ndi

from .layers import read_surface
from .numbered import Surfaces, Turns, read, surface, surfaces
from .tifxyz import surface_name
from .where import APART, about_piece

EVERY = 2  # rows and columns of the turns of which one is used to see where on them a surface lies
FINE = 4  # pixels from one point of a turn to the next, about 19 µm each
LEAP = 3.0  # times the distance between two points of a turn: where their places on a surface are further apart, it has gone to another sheet between them,
# and where they are nearer together by this factor, it ends there
CLEAN = 2  # pixels round a brighter one in which 0 is no ink. Elsewhere it marks what the model was not shown
MANY = 10  # pixels of the strip, on each side, in one of the small picture of it
SMALL = 0.1  # square centimetres that a surface has on a turn at least, for it to count as lying there
NOBODY, FIRST = 1, 2  # what `whose` holds: 0 where there is no papyrus, 1 where no reading covers it, and the number of the reading from 2 on
BLACK = np.clip((np.arange(256) / 255 - 0.15) / 0.65, 0, 1).astype(np.float32)
BLACK = BLACK**2 * (3 - 2 * BLACK)  # how black a pixel is drawn, by how sure the model is that it is ink


@dataclass
class Reading:
    """A surface with a picture of the ink on it."""

    surface: str
    picture: str
    published: bool
    name: str = ""
    turns: tuple = ()  # the numbers of those on which it lies
    area_cm2: float = 0.0  # of what is taken from it


@dataclass
class Turn:
    """A numbered turn, as large as it is on the strip. Its last column of points is the first one of the turn that follows on its right."""

    number: int
    path: str
    top: float  # voxels from the height at which the highest turn begins to the first row of this one
    step: float  # voxels from one point to the next
    shape: tuple[int, int]  # pixels


def own_readings(folder: str, pictures: str) -> list[Reading]:
    """The surfaces in a folder of which `detour-read` has written a picture."""
    found = []
    for path in surfaces(folder):
        picture = os.path.join(pictures, f"{surface_name(path)}.tif")
        if os.path.exists(picture):
            found.append(Reading(path, picture, False))
    if not found:
        raise ValueError(f"{pictures} holds no picture that is named like a surface in {folder}.")
    return found


def ink_picture(path: str) -> np.ndarray:
    """A picture of ink, here or on the web: how sure the model is of every pixel, 0 to 255."""
    raw = read(*os.path.split(path))
    found = imagecodecs.jpeg_decode(raw) if raw[:2] == b"\xff\xd8" else tifffile.imread(io.BytesIO(raw))
    if found.ndim != 2 or found.dtype != np.uint8:
        raise ValueError(f"{path} is no picture in shades of grey with 8 bits a pixel.")
    return found


def numbered_turns(roll: str) -> list[Turn]:
    """The turns in reading order, the outermost first."""
    found = []
    for path in glob.glob(os.path.join(glob.escape(roll), "turns", "t[0-9]*")):
        with open(os.path.join(path, "meta.json")) as f:
            meta = json.load(f)
        z, step = tifffile.imread(os.path.join(path, "z.tif")), 1 / meta["scale"][0]
        rows = np.flatnonzero((z > 0).any(1))[[0, -1]]
        first, last = (np.median(z[row][z[row] > 0]) for row in rows)
        found.append((meta["turn"], path, first - rows[0] * np.sign(last - first) * step, np.sign(last - first), step, tuple((n - 1) * FINE for n in z.shape)))
    if not found:
        raise ValueError(f"{roll} holds no turns.")
    down = np.sign(sum(way for _, _, _, way, _, _ in found))  # where the rows run up in the scan, the scroll lay upside down in it
    highest = min(down * top for _, _, top, *_ in found)
    return [Turn(number, path, down * top - highest, step, shape) for number, path, top, _, step, shape in sorted(found, reverse=True)]


def lies_on(turn: Turn, mesh: Surfaces, step: float, near: float) -> tuple[list, np.ndarray, np.ndarray]:
    """Where a turn lies on a surface whose points are `step` apart, asked for some of its rows and columns of points: which these are, the row and
    column of each on the surface, NaN where it is not near, and whether the surface runs on along the turn between a point and its next ones."""
    points = surface(turn.path)
    nodes = [np.unique(np.r_[0:n:EVERY, n - 1]) for n in points.shape[:2]]
    points = points[np.ix_(*nodes)]
    seen = np.isfinite(points[..., 0])
    place = np.full((*seen.shape, 2), np.nan, np.float32)
    place[seen] = mesh.look_up(points[seen], near)[:2].T
    across, down = (np.linalg.norm(np.diff(place, axis=k), axis=-1) for k in (1, 0))
    sides, right = np.stack([across[:-1], across[1:], down[:, :-1], down[:, 1:]]), EVERY * turn.step / step
    return nodes, place, (sides.max(0) <= LEAP * right) & (sides.min(0) >= right / LEAP)  # false where a corner has no place


@njit(parallel=True, cache=True)
def draw(picture, shown, place, whole, down, across, out):
    """Draws a picture on a turn. The corners of its pieces are its points `down` and `across`, `place` says where in the picture each lies, and only
    the pieces that are `whole` are drawn, where the picture has something to show."""
    for i in prange(len(down) - 1):
        for j in np.flatnonzero(whole[i]):
            a, b, c, d = place[i, j], place[i, j + 1], place[i + 1, j], place[i + 1, j + 1]
            for y in range(down[i] * FINE, down[i + 1] * FINE):
                s = (y / FINE - down[i]) / (down[i + 1] - down[i])
                for x in range(across[j] * FINE, across[j + 1] * FINE):
                    t = (x / FINE - across[j]) / (across[j + 1] - across[j])
                    row = min(max((1 - s) * ((1 - t) * a[0] + t * b[0]) + s * ((1 - t) * c[0] + t * d[0]), 0.0), picture.shape[0] - 1.0)
                    column = min(max((1 - s) * ((1 - t) * a[1] + t * b[1]) + s * ((1 - t) * c[1] + t * d[1]), 0.0), picture.shape[1] - 1.0)
                    if shown[int(row + 0.5), int(column + 0.5)]:
                        m, n = min(int(row), picture.shape[0] - 2), min(int(column), picture.shape[1] - 2)
                        u, v = row - m, column - n
                        value = (1 - u) * ((1 - v) * picture[m, n] + v * picture[m, n + 1]) + u * ((1 - v) * picture[m + 1, n] + v * picture[m + 1, n + 1])
                        out[y, x] = max(int(value + 0.5), 1)


def lay(reading: Reading, turns: list[Turn], rough: Turns, near: float, volume: str, um: float, folder: str) -> Iterator[tuple[int, int, tuple]]:
    """Lays the picture of a reading on every turn that its surface lies on; yields the turn's number, how many pixels were laid there, and the file
    that holds them with the row and column at which it begins.

    A pixel holds how sure the model is that it is ink, at least 1, and 0 where this reading says nothing.
    """
    reading.name, _ = about_piece(reading.surface, volume)
    points, spacing = read_surface(reading.surface)
    picture = ink_picture(reading.picture)
    end = 0 if reading.published else 1  # the scroll team's pictures run on to where the next point would be, those of `detour-read` end at the last point
    finer = [(pixels - end) / (nodes - end) for pixels, nodes in zip(picture.shape, points.shape)]
    if abs(finer[0] / finer[1] - 1) > 0.02:
        raise ValueError(f"{reading.picture} does not have the shape of {reading.surface}.")
    seen, every = np.isfinite(points[..., 0]), max(int(APART / um / spacing), 1)
    on = rough.look_up(points[::every, ::every][seen[::every, ::every]].astype(float), near)[-1]
    numbers, many = np.unique(on[np.isfinite(on)], return_counts=True)
    met = set(numbers[many * (every * spacing * um * 1e-4) ** 2 >= SMALL].astype(int).tolist())
    mesh = Surfaces([(np.dstack([points, *np.indices(seen.shape, np.float32)]), np.zeros(seen.shape))])
    shown = ndi.maximum_filter(picture, 2 * CLEAN + 1) > 0
    for turn in turns:
        if turn.number not in met:
            continue
        nodes, place, whole = lies_on(turn, mesh, spacing, near)
        page = np.zeros(turn.shape, np.uint8)
        draw(picture, shown, place * np.array(finer, np.float32), whole, *nodes, page)
        if page.any():
            rows, columns = (np.flatnonzero(page.any(k))[[0, -1]] for k in (1, 0))
            page = page[rows[0] : rows[1] + 1, columns[0] : columns[1] + 1]
            file = os.path.join(folder, f"{turn.number}-{len(os.listdir(folder))}.tif")
            tifffile.imwrite(file, page, compression="zlib")
            yield turn.number, int((page > 0).sum()), (file, rows[0], columns[0])


def put_together(turn: Turn, readings: list[Reading], laid: list[tuple[int, int, tuple]], folder: str) -> np.ndarray:
    """Writes the ink on a turn and whose reading it is, each as a picture, and returns how many pixels come from every reading.

    `laid` holds the number of a reading, how many pixels of the turn it has read, and where they are. Where several have read the
    same place, published ones go before others, and those that have read more of the turn before those that have read less.
    """
    thin = np.isfinite(surface(turn.path)[..., 0])
    whole = thin[:-1, :-1] & thin[:-1, 1:] & thin[1:, :-1] & thin[1:, 1:]
    whose = np.repeat(np.repeat(whole, FINE, 0), FINE, 1).astype(np.uint16) * NOBODY
    ink = np.zeros(turn.shape, np.uint8)
    for number, _, (file, row, column) in sorted(laid, key=lambda one: (not readings[one[0]].published, -one[1])):
        page = tifffile.imread(file)
        part = np.s_[row : row + page.shape[0], column : column + page.shape[1]]
        new = (whose[part] == NOBODY) & (page > 0)
        ink[part][new], whose[part][new] = page[new], number + FIRST
    name = os.path.join(folder, os.path.basename(turn.path))
    tifffile.imwrite(f"{name}.tif", ink, compression="zlib", predictor=True)
    tifffile.imwrite(f"{name}-reading.tif", whose, compression="zlib", predictor=True)
    return np.bincount(whose.ravel(), minlength=len(readings) + FIRST)[FIRST:]


@njit(cache=True)
def tally(ink, kind, black, first, out):
    """Adds the pixels of a part of the strip that begins with column `first` to `out`, which has one pixel for `MANY` x `MANY` of them: how black
    they are, and how many are of the kinds 1, 2 and 3."""
    for y in range(out.shape[1] * MANY):
        for x in range(ink.shape[1]):
            if kind[y, x]:
                out[kind[y, x], y // MANY, (first + x) // MANY] += 1
                out[0, y // MANY, (first + x) // MANY] += black[ink[y, x]]


class Strip:
    """All turns that hold something to read and those between them, side by side in reading order. A place along it is given in pixels."""

    def __init__(self, turns: list[Turn], folder: str, readings: list[Reading], pixel: float):
        """`pixel` is the size of a pixel in millimetres."""
        self.turns, self._folder, self.pixel = turns, folder, pixel
        # by what `whose` holds: 0 no papyrus, 1 papyrus that no reading covers, 2 read on a published surface, 3 on another only
        self.kind = np.array([0, 1, *(2 if one.published else 3 for one in readings)], np.uint8)
        self.starts = np.cumsum([0, *(turn.shape[1] for turn in turns)])
        self.tops = [round(turn.top / turn.step * FINE) for turn in turns]
        self.high = max(top + turn.shape[0] for top, turn in zip(self.tops, turns))
        self._read = functools.lru_cache(4)(self._read)  # a page seldom lies on more turns
        sums = np.zeros((4, self.high // MANY, -(-self.starts[-1] // MANY)), np.float32)
        for k, begin in enumerate(self.starts[:-1]):
            ink, whose = self._read(k)
            tally(ink, self.kind[whose], BLACK, begin, sums)
        black, *self.shares = sums / MANY**2  # of papyrus that no reading covers, read on a published surface, on another
        known = self.shares[1] + self.shares[2]
        self.ink = np.where(known >= 0.5, black / np.maximum(known, 0.5), np.nan)  # small

    def _read(self, k: int) -> tuple[np.ndarray, np.ndarray]:
        """The ink on a turn and whose reading it is, as high as the strip."""
        turn, name = self.turns[k], os.path.join(self._folder, os.path.basename(self.turns[k].path))
        out = np.zeros((self.high, turn.shape[1]), np.uint8), np.zeros((self.high, turn.shape[1]), np.uint16)
        for page, file in zip(out, (f"{name}.tif", f"{name}-reading.tif")):
            page[self.tops[k] : self.tops[k] + turn.shape[0]] = tifffile.imread(file)
        return out

    def cut(self, left: int, right: int) -> tuple[np.ndarray, np.ndarray]:
        """The ink between two places and whose reading it is."""
        parts = []
        for k, (begin, end) in enumerate(zip(self.starts[:-1], self.starts[1:])):
            if begin < right and end > left:
                parts.append([page[:, max(left - begin, 0) : right - begin] for page in self._read(k)])
        return tuple(np.concatenate(part, 1) for part in zip(*parts))

    def points(self, left: int, right: int) -> tuple[np.ndarray, np.ndarray]:
        """The papyrus between two places that lie on columns of points: the points themselves, rows x columns x xyz and as high as the strip,
        and which of them were filled in where the map shows nothing."""
        parts = []
        for turn, top, begin, end in zip(self.turns, self.tops, self.starts[:-1], self.starts[1:]):
            if begin < right and end > left:
                points, marks = surface(turn.path), os.path.join(turn.path, "filled.tif")
                filled = tifffile.imread(marks) > 0 if os.path.exists(marks) else np.zeros(points.shape[:2])
                part = np.full((self.high // FINE + 1, points.shape[1], 4), np.nan)
                part[round(top / FINE) :][: len(points)] = np.dstack([points, filled])
                first = max(left - begin, 0) // FINE + (len(parts) > 0)  # a turn begins with the last points of the one before
                parts.append(part[:, first : (right - begin) // FINE + 1])
        found = np.concatenate(parts, 1)
        return found[..., :3], found[..., 3] == 1

    def turn_at(self, place: float) -> float:
        """The turn on which a place along the strip lies, and how far out on it: 7 to 8 on turn 7."""
        k = min(max(int(np.searchsorted(self.starts, place, side="right")) - 1, 0), len(self.turns) - 1)
        return float(self.turns[k].number + 1 - (place - self.starts[k]) / (self.starts[k + 1] - self.starts[k]))
