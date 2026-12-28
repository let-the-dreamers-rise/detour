"""The `detour-book` command: puts everything that was read of a numbered scroll in its place, and writes the scroll as a book.

A scroll was written in columns side by side along one sheet, so its columns are the pages of a book. What was read of them lies on
many surfaces, which overlap, leave gaps and slide from sheet to sheet. On the numbered turns every pixel of them has its one place,
the columns follow each other as they were written, and the papyrus that nobody has read yet shows.
"""

import argparse
import csv
import functools
import glob
import io
import json
import os
import re
import sys
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass

import imagecodecs
import numpy as np
import tifffile
from numba import njit, prange
from scipy import ndimage as ndi

from .catalog import published_ink
from .columns import find_columns
from .layers import read_surface
from .numbered import Surfaces, Turns, read, surface
from .pdf import Box, Pdf, Picture, Words
from .where import APART, about_piece, finished, surfaces

COARSE, EVERY = 4, 2  # rows and columns of the turns of which one is used to see which turns a surface lies on, and then to see where on them
FINE = 4  # pixels from one point of a turn to the next, about 19 µm each
WIDE = 20.0  # micrometres that a pixel of a published picture may be wide: a stroke of the pen is some 300
LEAP = 3.0  # times the distance between two points of a turn: where their places on a surface are further apart, it has gone to another sheet between them,
# and where they are nearer together by this factor, it ends there
CLEAN = 2  # pixels round a brighter one in which 0 is no ink. Elsewhere it marks what the model was not shown
MANY = 10  # pixels of the pages, on each side, in one of the strip
PRINTED = 3  # pixels of a page, on each side, in one of the PDF, which so stays under 10 MB for 40 columns
LEAD = 4.0  # millimetres before a column begins at which its page does
SMALL = 0.1  # square centimetres that a surface has on a turn at least, for it to count as lying there
REST = 0.25  # share of a column's width
LEAST = 0.02  # share of a column's papyrus that has to be read for it to get a page
ROW = 300.0  # millimetres of the strip in one row of the contents
PAPER = 595.0, 842.0  # points of a page of A4, and what is left free round it
EDGE = 40.0
NOBODY, FIRST = 1, 2  # what `whose` holds: 0 where there is no papyrus, 1 where nobody has read it, and the number of the reading from 2 on
WHITE, UNREAD, KNOWN, NEW, INK = (255, 255, 255), (206, 204, 200), (236, 220, 188), (190, 220, 242), (24, 16, 10)
SAYS = ("read on a published surface", "read on another surface only", "papyrus that nobody has read")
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
    area_cm2: float = 0.0  # of what the book takes from it


@dataclass
class Turn:
    """A numbered turn, as large as it is in the book. Its last column of points is the first one of the turn that follows on its right."""

    number: int
    path: str
    top: float  # voxels from the height at which the highest turn begins to the first row of this one
    step: float  # voxels from one point to the next
    shape: tuple[int, int]  # pixels


def own_readings(folder: str, pictures: str) -> list[Reading]:
    """The surfaces in a folder of which `detour-read` has written a picture."""
    found = []
    for path in surfaces(folder):
        picture = os.path.join(pictures, f"{os.path.basename(os.path.normpath(path))}.tif")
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
        self.kind = np.array([0, 1, *(2 if one.published else 3 for one in readings)], np.uint8)  # by what `whose` holds
        self.starts = np.cumsum([0, *(turn.shape[1] for turn in turns)])
        self._tops = [round(turn.top / turn.step * FINE) for turn in turns]
        self.high = max(top + turn.shape[0] for top, turn in zip(self._tops, turns))
        self._read = functools.lru_cache(4)(self._read)  # a page seldom lies on more turns
        sums = np.zeros((4, self.high // MANY, -(-self.starts[-1] // MANY)), np.float32)
        for k, begin in enumerate(self.starts[:-1]):
            ink, whose = self._read(k)
            tally(ink, self.kind[whose], BLACK, begin, sums)
        black, *self.shares = sums / MANY**2  # of papyrus that nobody has read, read on a published surface, on another
        known = self.shares[1] + self.shares[2]
        self.ink = np.where(known >= 0.5, black / np.maximum(known, 0.5), np.nan)  # small

    def _read(self, k: int) -> tuple[np.ndarray, np.ndarray]:
        """The ink on a turn and whose reading it is, as high as the strip."""
        turn, name = self.turns[k], os.path.join(self._folder, os.path.basename(self.turns[k].path))
        out = np.zeros((self.high, turn.shape[1]), np.uint8), np.zeros((self.high, turn.shape[1]), np.uint16)
        for page, file in zip(out, (f"{name}.tif", f"{name}-reading.tif")):
            page[self._tops[k] : self._tops[k] + turn.shape[0]] = tifffile.imread(file)
        return out

    def cut(self, left: int, right: int) -> tuple[np.ndarray, np.ndarray]:
        """The ink between two places and whose reading it is."""
        parts = []
        for k, (begin, end) in enumerate(zip(self.starts[:-1], self.starts[1:])):
            if begin < right and end > left:
                parts.append([page[:, max(left - begin, 0) : right - begin] for page in self._read(k)])
        return tuple(np.concatenate(part, 1) for part in zip(*parts))

    def turn_at(self, place: float) -> float:
        """The turn on which a place along the strip lies, and how far out on it: 7 to 8 on turn 7."""
        k = min(max(int(np.searchsorted(self.starts, place, side="right")) - 1, 0), len(self.turns) - 1)
        return float(self.turns[k].number + 1 - (place - self.starts[k]) / (self.starts[k + 1] - self.starts[k]))


def drawn(ink: np.ndarray, kind: np.ndarray) -> np.ndarray:
    """A picture for people: ink in black, on a ground that says by its colour who has read it, if anybody."""
    ground = np.array([WHITE, UNREAD, KNOWN, NEW], np.float32)[:, None]
    black = BLACK[None, :, None] * np.array([0, 0, 1, 1])[:, None, None]
    return np.rint(ground * (1 - black) + np.array(INK) * black).astype(np.uint8)[kind, ink]


def jpeg(picture: np.ndarray, level: int) -> bytes:
    return imagecodecs.jpeg_encode(picture, level)


def smaller(picture: np.ndarray, by: int) -> np.ndarray:
    rows, columns = (n // by for n in picture.shape[:2])
    return np.rint(picture[: by * rows, : by * columns].reshape(rows, by, columns, by, 3).mean((1, 3))).astype(np.uint8)


def legend(y: float) -> list:
    """What the colours mean, in one line."""
    out = []
    for k, (colour, says) in enumerate(zip((KNOWN, NEW, UNREAD), SAYS)):
        x = EDGE + 172 * k
        out += [Box(x, y, 9, 9, colour), Words(says, x + 13, y + 1.5, 8.5)]
    return out


def write_contents(pdf: Pdf, strip: Strip, pages: list[dict], title: str, says: list[str]):
    """The first pages of the book: what it holds, and the whole strip in rows with the numbers of the columns above it."""
    overview = np.rint(sum(share[..., None] * np.array(colour) for share, colour in zip((*strip.shares, 1 - sum(strip.shares)), (UNREAD, KNOWN, NEW, WHITE))))
    black = (np.nan_to_num(strip.ink) * (strip.shares[1] + strip.shares[2]))[..., None]
    overview = np.rint(overview * (1 - black) + np.array(INK) * black).astype(np.uint8)
    long = round(ROW / strip.pixel / MANY)
    points = (PAPER[0] - 2 * EDGE) / long
    high, y, items = overview.shape[0] * points, PAPER[1] - EDGE - 14, [Words(title, EDGE, PAPER[1] - EDGE - 14, 18, True)]
    for line in says:
        y -= 15
        items.append(Words(line, EDGE, y, 10))
    for begin in range(0, overview.shape[1], long):
        if y - high - 20 < EDGE + 14:
            pdf.page(*PAPER, *items, *legend(EDGE - 12))
            items, y = [], PAPER[1] - EDGE + 6
        row = overview[:, begin : begin + long]
        y -= high + 20
        items.append(Picture(jpeg(row, 85), row.shape[:2], EDGE, y, row.shape[1] * points, high))
        items += [Words(str(page["column"]), EDGE + (page["left"] / MANY - begin) * points, y + high + 3, 8, page["file"] != "") for page in pages if begin <= page["left"] / MANY < begin + long]
    pdf.page(*PAPER, *items, *legend(EDGE - 12))


def write_page(pdf: Pdf, strip: Strip, page: dict, picture: np.ndarray, name: str, column: bool):
    """A page of the book: one column, or one turn if no columns were found."""
    small = smaller(picture, PRINTED)
    points = min((PAPER[0] - 2 * EDGE) / small.shape[1], (PAPER[1] - 2 * EDGE - 170) / small.shape[0])
    wide, high = small.shape[1] * points, small.shape[0] * points
    y, centimetre = PAPER[1] - EDGE - 48 - high, 5 / strip.pixel * points
    items = [
        Words(f"Column {page['column']}" if column else f"Turn {page['column']}", EDGE, PAPER[1] - EDGE - 14, 18, True),
        Words(f"Turn {page['from_turn']:.2f} to {page['to_turn']:.2f} of {name}, counted from the inside", EDGE, PAPER[1] - EDGE - 32, 10),
        Picture(jpeg(small, 75), small.shape[:2], EDGE, y, wide, high),
        Box(EDGE, y - 14, centimetre, 2, INK),
        Words("1 cm", EDGE + centimetre + 5, y - 16, 8.5),
    ]
    y -= 40
    room, rest = int((y - 2 * EDGE) // 13), page["readings"]
    if len(rest) > room:
        rest, more = rest[: room - 1], f"and {len(rest) - room + 1} more, which columns.csv names"
        items.append(Words(more, EDGE + 50, y - 13 * (room - 1), 9))
    for k, (reading, area, published) in enumerate(rest):
        colour, line = KNOWN if published else NEW, y - 13 * k
        items += [Box(EDGE, line - 1.5, 9, 9, colour), Words(f"{area:.1f} cm²", EDGE + 13, line, 9), Words(reading, EDGE + 50, line, 9)]
    pdf.page(*PAPER, *items, *legend(EDGE - 12))


def bound(strip: Strip, readings: list[Reading], out: str, name: str) -> tuple[list[dict], np.ndarray]:
    """Writes the pages one by one, and returns what each holds and how far apart the columns are, in millimetres."""
    begins, end = find_columns(strip.ink, strip.pixel * MANY) * MANY, int(strip.starts[-1])
    column = len(begins) > 1
    if column:
        apart = np.diff(begins)
        left = np.maximum(begins - round(LEAD / strip.pixel), 0)
        left = np.append(0, left[left > REST * np.median(apart)])  # what is left of the column before the first margin is a page of its own, if it is wide enough
        right, numbers = np.append(left[1:], end), range(1, len(left) + 1)
    else:
        apart, left, right, numbers = np.zeros(0), strip.starts[:-1], strip.starts[1:], [turn.number for turn in strip.turns]
    square, pages, files = (strip.pixel / 10) ** 2, [], os.path.join(out, "pages")
    os.makedirs(files, exist_ok=True)
    for number, a, b in zip(numbers, left.tolist(), right.tolist()):
        ink, whose = strip.cut(a, b)
        many = np.bincount(whose.ravel(), minlength=len(readings) + FIRST)
        _, nobody, known, new = np.bincount(strip.kind, many, minlength=4)
        page = {"column": number, "from_turn": strip.turn_at(a), "to_turn": strip.turn_at(b - 1e-6), "left": a, "right": b}
        page |= {"width_mm": (b - a) * strip.pixel, "papyrus_cm2": (nobody + known + new) * square, "published_cm2": known * square}
        page |= {"elsewhere_cm2": new * square, "unread_cm2": nobody * square}
        order = np.argsort(-many[FIRST:], kind="stable")
        page["readings"] = [(readings[k].name, many[k + FIRST] * square, readings[k].published) for k in order if many[k + FIRST] * square >= SMALL]
        page["file"] = ""
        if known + new >= LEAST * max(nobody + known + new, 1):
            page["file"] = f"pages/{'c' if column else 't'}{number:03d}.jpg"
            with open(os.path.join(out, page["file"]), "wb") as f:
                f.write(jpeg(drawn(ink, strip.kind[whose]), 90))
        pages.append(page)
    return pages, apart * strip.pixel


def run(args) -> dict:
    axis, roll, scan = finished(args.roll, "roll.json", "spiral-inputs.json")
    um, volume = scan["scroll"]["voxel_size_um"], scan["volume_uuid"]
    readings = [Reading(at, picture, True) for at, picture in published_ink(roll["scan"], WIDE).items()] if args.published else []
    if args.published and not readings:
        raise ValueError(f"The scroll team's catalog holds no picture of ink for {roll['scan']}.")
    for folder, pictures in args.read or []:
        readings += own_readings(folder, pictures)
    turns, near = numbered_turns(args.roll), args.near / um
    rough = Turns(os.path.join(args.roll, "turns"), axis, 1.0, (0, np.inf), COARSE)
    folder, laid = os.path.join(args.out, "turns"), {turn.number: [] for turn in turns}
    os.makedirs(folder, exist_ok=True)
    pixel = turns[0].step / FINE * um / 1000
    with tempfile.TemporaryDirectory(dir=args.out) as work:
        for number, reading in enumerate(readings):
            for turn, pixels, at in lay(reading, turns, rough, near, volume, um, work):
                laid[turn].append((number, pixels, at))
                reading.turns += (turn,)
            on = f"on turns {', '.join(map(str, sorted(reading.turns)))}" if reading.turns else "on no turn"
            print(f"{number + 1} of {len(readings)}: {reading.name}, {on}", file=sys.stderr, flush=True)
        del rough
        some = [k for k, turn in enumerate(turns) if laid[turn.number]]
        if not some:
            raise ValueError(f"Nothing that was read lies on the turns of {args.roll}.")
        turns = turns[some[0] : some[-1] + 1]
        for turn in turns:
            for reading, pixels in zip(readings, put_together(turn, readings, laid[turn.number], folder)):
                reading.area_cm2 += int(pixels) * (pixel / 10) ** 2
    strip = Strip(turns, folder, readings, pixel)
    found = re.search(r"([^/]+)/volumes/", roll["scan"])
    name = found[1] if found else f"scan {volume}"
    pages, apart = bound(strip, readings, args.out, name)
    total = {key: sum(page[key] for page in pages) for key in ("papyrus_cm2", "published_cm2", "elsewhere_cm2", "unread_cm2")}
    long = strip.starts[-1] * pixel / 10
    says = [f"{long:.0f} cm of papyrus, turn {turns[0].number} to {turns[-1].number} from the outside to the inside"]
    if len(apart):
        says[0] = f"{len(pages)} columns of writing, one every {np.median(apart) / 10:.1f} cm, on " + says[0]
    says.append("{published_cm2:.0f} cm² read on published surfaces, {elsewhere_cm2:.0f} cm² on others only, {unread_cm2:.0f} cm² that nobody has read".format(**total))
    with open(os.path.join(args.out, "book.pdf"), "wb") as f:
        pdf = Pdf(f, name)
        write_contents(pdf, strip, pages, name, says)
        for page in pages:
            if page["file"]:
                with open(os.path.join(args.out, page["file"]), "rb") as picture:
                    write_page(pdf, strip, page, imagecodecs.jpeg_decode(picture.read()), name, bool(len(apart)))
        pdf.end()
    tables = {"columns.csv": [{k: v for k, v in page.items() if k not in ("left", "right")} | {"readings": ";".join(reading for reading, *_ in page["readings"])} for page in pages]}
    tables["readings.csv"] = [
        {"number": k + FIRST, "name": one.name, "published": one.published, "area_cm2": one.area_cm2, "turns": ";".join(map(str, sorted(one.turns)))}
        | {"surface": one.surface, "picture": one.picture}
        for k, one in enumerate(readings)
    ]
    for file, rows in tables.items():
        with open(os.path.join(args.out, file), "w", newline="") as f:
            table = csv.DictWriter(f, list(rows[0]))
            table.writeheader()
            table.writerows({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()} for row in rows)
    return {"name": name, "says": says, "columns": len(apart) > 0}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="detour-book", description="Put everything that was read of a numbered scroll in its place, and write the scroll as a book.")
    p.add_argument("roll", help="folder that detour-roll wrote")
    p.add_argument("--published", action="store_true", help="take the pictures of ink that the scroll team has published of this scroll")
    p.add_argument("--read", nargs=2, action="append", metavar=("SURFACES", "PICTURES"), help="take what detour-read has read: the surfaces and the folder with their pictures")
    p.add_argument("-o", "--out", required=True, help="folder for book.pdf, its pages as pictures, the ink on every turn, columns.csv and readings.csv")
    p.add_argument("--near", type=float, default=56.0, help="a surface lies on a turn that is at most so many micrometres away (default: %(default)s)")
    args = p.parse_args(argv)
    if not (args.published or args.read):
        p.error("take the published pictures with --published, or others with --read")
    try:
        found = run(args)
    except (ValueError, OSError, KeyError) as e:
        print(f"detour-book: {e}", file=sys.stderr)
        return 1
    print("\n".join([f"{found['name']}: {found['says'][0]}", found["says"][1]]))
    if not found["columns"]:
        print("No even row of columns stands out, so every turn has a page of its own.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
