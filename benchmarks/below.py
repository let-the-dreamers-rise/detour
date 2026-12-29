"""Does the writing go on where the published layers of a scroll end? Asks turns that were read on both sides of the layers' lower edge.

    python benchmarks/below.py strip book --turns 23 69
    python benchmarks/below.py benchmarks/pherc0139_below.npz

`strip` is what `detour-roll` wrote, and `book` what `detour-book` made of it, from the published layers and from pictures of your own.
The file holds what this script measured on PHerc. 0139, so the second line repeats the published numbers in a minute and without a
download. Above the edge only published ink counts, and below it only your own.

Margins: columns of writing stand side by side, with a margin between them from top to bottom. So the ink along the strip rises and
falls below the edge at the same places as above it. The script says how well the two agree as they lie, and how well when one is
moved along the strip by every other distance.

Lines: the lines of a column stand at an even distance. So the lines above the edge say where the next ones have to be. The script
says how far the ink below the edge is from there, column by column, and then puts the lower part of another column under every one.

Both tests were fixed on published ink alone, before any ink below the layers of PHerc. 0139 went into them.
"""

import argparse
import csv
import math
import os
import sys
import warnings
from dataclasses import dataclass, fields
from itertools import pairwise

import numpy as np
import tifffile

UM = 2.399  # micrometres of a voxel of the scan of PHerc. 0139 in which its surfaces are written
ABOVE = 23.0  # millimetres of published ink above the edge: five lines
BELOW = ((0.0, 12.0), (12.0, 24.0))  # millimetres below the edge that are asked, one after the other
ENOUGH = 0.6  # share of such a piece that has to be read

GRID = 0.05  # millimetres down the sheet between two values of a strip that is asked for lines
WIDE = 133  # points of a surface across such a strip, about a centimetre
LINE = 4.6  # millimetres from line to line in the published layers of PHerc. 0139
PERIODS = np.arange(4.2, 5.601, 0.02)  # distances of the lines that are tried
ORDERS = 5000  # how often every column gets the lower part of another one

NARROW = 33  # points of a surface across a strip that is asked for margins, about 2.5 mm
STEP = 2.5  # millimetres along the scroll between two values
SMOOTH, COLUMN = 5.0, 75.0  # millimetres: what joins the letters of a line, and about the width of a column with its margin
APART = 20.0  # millimetres by which the ink below is moved at least
NEAR = 5.0  # millimetres by which a margin may be off its place

NOBODY, PUBLISHED, OWN, OFF = range(4)  # who read a place; OFF says that the surface has ended


@dataclass
class Measured:
    """What was measured at the lower edge of the published layers, strip by strip.

    A wide strip: its place in turns, the length down the sheet at which the edge lies and at which its values begin (mm), and at every
    step of the grid the ink and who read it. A narrow one: its place along the scroll (mm), and its ink above the edge and in every part
    below it, NaN where too little was read. `columns` holds the number of every column of writing and the turns between which it lies.
    """

    place: np.ndarray
    edge: np.ndarray
    first: np.ndarray
    ink: np.ndarray
    reader: np.ndarray
    along: np.ndarray
    above: np.ndarray
    below: np.ndarray
    length: np.ndarray
    columns: np.ndarray


def points_of(folder: str) -> np.ndarray:
    """The points of a surface in voxels of the scan: rows x columns x 3, NaN where there are none."""
    points = np.stack([tifffile.imread(os.path.join(folder, f"{axis}.tif")) for axis in "xyz"], -1).astype(np.float32)
    points[points[..., 2] <= 0] = np.nan
    return points


def middle_steps(points: np.ndarray, axis: int) -> np.ndarray:
    """The lengths of the steps along an axis in voxels, every one as the median across the surface."""
    steps = np.linalg.norm(np.diff(points, axis=axis), axis=-1)
    steps = np.nanmedian(steps, axis=1 - axis) if np.isfinite(steps).any() else np.full(steps.shape[axis], np.nan)
    return np.where(np.isfinite(steps), steps, np.nanmedian(steps))


def strips(points: np.ndarray, ink: np.ndarray, reading: np.ndarray, own: np.ndarray, wide: int, um: float):
    """Every strip of a turn: the share of the turn on its left, the length down the sheet (mm), the ink and the reader at every pixel."""
    rows, columns = points.shape[:2]
    borders = np.linspace(0, columns, max(round(columns / wide), 1) + 1).astype(int)
    for left, right in pairwise(borders):
        down = np.r_[0, np.cumsum(middle_steps(points[:, left:right], 0) * um / 1000)]
        some, who = ink[:, 4 * left : 4 * right].astype(np.float32) / 255, reading[:, 4 * left : 4 * right]
        known = who >= 2
        many = np.maximum(known.sum(1), 1)
        mine = (own[np.minimum(who, len(own) - 1)] & known).sum(1) / many >= 0.5
        reader = np.where(known.mean(1) > 0.5, np.where(mine, OWN, PUBLISHED), NOBODY)
        yield (left + right) / 2 / columns, np.interp(np.arange(len(ink)) / 4, np.arange(rows), down), (some * known).sum(1) / many, reader


def measure(roll: str, book: str, turns: list[int], um: float) -> Measured:
    """What the pictures of some turns in a book say at the lower edge of the published layers."""
    own = np.zeros(4096, bool)
    with open(os.path.join(book, "readings.csv"), newline="") as f:
        own[[int(row["number"]) for row in csv.DictReader(f) if row["published"] != "True"]] = True
    with open(os.path.join(book, "columns.csv"), newline="") as f:
        columns = [(float(row["column"]), float(row["from_turn"]), float(row["to_turn"])) for row in csv.DictReader(f)]
    reach = np.arange(round((ABOVE + LINE + BELOW[-1][1] + LINE) / GRID))
    wide, narrow, begin = [], [], 0.0
    for turn in sorted(turns, reverse=True):
        points = points_of(os.path.join(roll, "turns", f"t{turn:03d}"))
        ink, reading = (tifffile.imread(os.path.join(book, "turns", f"t{turn:03d}{end}.tif")) for end in ("", "-reading"))
        for share, down, some, reader in strips(points, ink, reading, own, WIDE, um):
            if (reader == PUBLISHED).any():
                edge = down[np.flatnonzero(reader == PUBLISHED)[-1]]
                first = max(math.floor((edge - ABOVE - LINE) / GRID), 0)
                at = (first + reach) * GRID
                k, held = np.minimum(np.searchsorted(down, at), len(down) - 1), at < down[-1]
                wide.append((turn + 1 - share, edge, first * GRID, np.round(some[k] * held, 3), np.where(held, reader[k], OFF)))
        run = np.r_[0, np.cumsum(middle_steps(points, 1) * um / 1000)]
        for share, down, some, reader in strips(points, ink, reading, own, NARROW, um):
            if (reader == PUBLISHED).any():
                edge = down[np.flatnonzero(reader == PUBLISHED)[-1]]
                parts = [(PUBLISHED, edge - ABOVE, edge)] + [(OWN, edge + low, edge + high) for low, high in BELOW]
                means = []
                for who, low, high in parts:
                    here = (down >= low) & (down < high)
                    means.append(some[here & (reader == who)].mean() if here.any() and (reader[here] == who).mean() >= ENOUGH else np.nan)
                narrow.append((begin + np.interp(share * (len(run) - 1), np.arange(len(run)), run), *means))
        begin += run[-1]
    place, edge, first, ink, reader = (np.array(values) for values in zip(*wide))
    narrow = np.array(narrow)
    return Measured(place, edge, first, ink, reader, narrow[:, 0], narrow[:, 1], narrow[:, 2:], np.array(begin), np.array(columns))


def box_mean(values: np.ndarray, known: np.ndarray, many: int) -> np.ndarray:
    """The mean of the known values within a box of `many` steps around every place."""
    total, count = (np.convolve(v, np.ones(many))[(many - 1) // 2 :][: len(v)] for v in (np.where(known, values, 0), known.astype(float)))
    return total / np.maximum(count, 1e-9)


def wave(ink: np.ndarray, reader: np.ndarray, who: int, from_edge: np.ndarray, low: float, high: float) -> np.ndarray | None:
    """How much of an even row of lines somebody's ink between two distances from the edge holds, for every period, and where the row stands.

    The numbers are complex: 1 at the most, and their angle is the place of the lines from the edge. None where too little was read.
    """
    here, known = (from_edge >= low) & (from_edge < high) & (reader != OFF), reader == who
    if not here.any() or known[here].mean() < ENOUGH:
        return None
    more = ((ink - box_mean(ink, known, round(LINE / GRID))) * known)[here]
    turns = np.exp(-2j * np.pi * from_edge[here] / PERIODS[:, None])
    return (more * turns).sum(1) / max(np.sqrt((more**2).sum() * known[here].sum() / 2), 1e-9)


def lines(m: Measured, low: float, high: float) -> dict:
    """How far the ink between two distances below the edge is from where the lines above it say that lines have to be."""
    held = {}
    for k in np.argsort(np.floor(m.place), kind="stable"):
        column = next((int(number) for number, left, right in m.columns if right <= m.place[k] < left), None)
        from_edge = m.first[k] + np.arange(m.ink.shape[1]) * GRID - m.edge[k]
        upper = wave(m.ink[k], m.reader[k], PUBLISHED, from_edge, -ABOVE, 0)
        lower = wave(m.ink[k], m.reader[k], OWN, from_edge, low, high)
        if column is not None and upper is not None and lower is not None:
            held.setdefault(column, []).append((upper, lower))
    names = sorted(held)
    period = {name: int((np.abs([upper for upper, _ in held[name]]) ** 2).sum(0).argmax()) for name in names}

    def off(above, under):
        """By which angle the lower part of one column is off the lines of another, strip by strip from the left."""
        k = period[above]
        return np.angle(sum(lower[k] * np.conj(upper[k]) for (upper, _), (_, lower) in zip(held[above], held[under])))

    angles = np.array([[off(above, under) for under in names] for above in names])
    order, chance, random = np.arange(len(names)), [], np.random.default_rng(0)
    for _ in range(ORDERS if len(names) > 1 else 0):
        mixed = random.permutation(len(names))
        while (mixed == order).any():
            mixed = random.permutation(len(names))
        chance.append(np.cos(angles[order, mixed]).mean())
    own = angles[order, order]
    return {"columns": names, "strips": sum(map(len, held.values())), "off": own / (2 * np.pi), "fit": float(np.cos(own).mean()), "chance": np.array(chance)}


def along_strip(m: Measured, values: np.ndarray) -> np.ndarray:
    """The ink of the narrow strips on an even grid along the scroll: what is more or less than usual for the column's width around it."""
    size = int(m.length / STEP) + 1
    at, held = (m.along / STEP).astype(int), np.isfinite(values)
    many = np.bincount(at[held], minlength=size)
    known = many > 0
    ink = np.where(known, np.bincount(at[held], values[held], size) / np.maximum(many, 1), 0)
    slow = box_mean(ink, known, round(COLUMN / STEP) | 1)
    return np.where(known, (box_mean(ink, known, round(SMOOTH / STEP) | 1) - slow) / np.maximum(slow, 1e-6), np.nan)


def agreement(a: np.ndarray, b: np.ndarray) -> float:
    """The correlation of two rows of values where both are known, NaN where that is hardly anywhere."""
    both = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[both], b[both])[0, 1]) if both.sum() >= 12 else float("nan")


def margins(m: Measured, part: int) -> dict:
    """How well the ink along the strip above the edge agrees with that of a part below it, as they lie and moved along the strip."""
    above, below = along_strip(m, m.above), along_strip(m, m.below[:, part])
    size, least, half = len(above), int(APART / STEP), int(COLUMN / 2 / STEP)
    moved = np.array([agreement(above, np.roll(below, k)) for k in range(least, size - least)])
    both, best = np.isfinite(above) & np.isfinite(below), []
    for middle in range(half, size - half, 2 * half):
        here, tries = np.arange(middle - half, middle + half), np.arange(-half, half + 1)
        if both[here].mean() >= ENOUGH:
            fits = np.array([agreement(above[here], below[np.clip(here + k, 0, size - 1)]) for k in tries])
            if np.isfinite(fits).sum() > half:
                best.append(tries[np.nanargmax(fits)] * STEP)
    return {"length": both.sum() * STEP, "fit": agreement(above, below), "moved": moved[np.isfinite(moved)], "best": np.array(best)}


def as_good(chance: np.ndarray, fit: float) -> str:
    """How often chance does as well, in words, and what that makes for a probability."""
    many = int((chance >= fit).sum())
    return f"{many or 'none'} of {len(chance):,} as good, p {(1 + many) / (1 + len(chance)):.4f}"


def told(m: Measured) -> str:
    """What both tests say, in lines of text."""
    out = []
    for part, (low, high) in enumerate(BELOW):
        out.append(f"{low:.0f} to {high:.0f} mm below the layers:")
        r = margins(m, part)
        if np.isfinite(r["fit"]) and len(r["moved"]):
            text = f"  margins: over {r['length'] / 10:.0f} cm of the strip the ink agrees with that above by {r['fit']:.2f}. "
            text += f"Moved along the strip: {abs(r['moved'].mean()):.2f} +- {r['moved'].std():.2f}, at most {r['moved'].max():.2f} ({as_good(r['moved'], r['fit'])})"
            if len(r["best"]):
                text += f". Column by column it fits best within {NEAR:.0f} mm of its place in {(np.abs(r['best']) <= NEAR).sum()} of {len(r['best'])}"
            out.append(text)
        else:
            out.append("  margins: too little was read")
        r = lines(m, low, high)
        if len(r["columns"]) > 1:
            close = int((np.abs(r["off"]) < 0.25).sum())
            out.append(
                f"  lines: {len(r['columns'])} columns, {r['strips']} strips. In {close} the ink is less than a quarter of a line from its place, "
                f"by chance in {len(r['columns']) / 2:.0f}. Fit {r['fit']:.2f}, with the lower parts of other columns {r['chance'].mean():.2f} +- {r['chance'].std():.2f} "
                f"({as_good(r['chance'], r['fit'])})"
            )
        else:
            out.append("  lines: too little was read")
    return "\n".join(out)


def held_in(path: str) -> Measured:
    """What was measured before, from a file."""
    with np.load(path) as f:
        stored = {field.name: f[field.name] for field in fields(Measured)}
    return Measured(**{name: values / 1000 if name == "ink" else values for name, values in stored.items()})


def write(path: str, m: Measured) -> None:
    """Keeps what was measured in a small file, the ink of the wide strips in thousandths."""
    values = {field.name: getattr(m, field.name) for field in fields(Measured)}
    values["ink"], values["reader"] = np.round(m.ink * 1000).astype(np.uint16), m.reader.astype(np.uint8)
    np.savez_compressed(path, **values)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("source", nargs="+", help="what detour-roll wrote and what detour-book made of it, or a file of measured strips")
    p.add_argument("--turns", type=int, nargs=2, metavar=("FIRST", "LAST"), help="ask only the turns from one to the other")
    p.add_argument("--um", type=float, default=UM, help=f"micrometres of a voxel of the scan of the surfaces (default: {UM}, as for PHerc. 0139)")
    p.add_argument("--save", metavar="FILE.npz", help="write what was measured to this file")
    args = p.parse_args(argv)
    if len(args.source) == 1:
        measured = held_in(args.source[0])
    elif len(args.source) == 2:
        roll, book = args.source
        turns = [int(name[1:4]) for name in sorted(os.listdir(os.path.join(book, "turns"))) if name.endswith("-reading.tif")]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # rows and columns of a surface without a point
            measured = measure(roll, book, [turn for turn in turns if not args.turns or args.turns[0] <= turn <= args.turns[1]], args.um)
    else:
        p.error("give a strip and a book, or one file")
    if args.save:
        write(args.save, measured)
    print(told(measured))
    return 0


if __name__ == "__main__":
    sys.exit(main())
