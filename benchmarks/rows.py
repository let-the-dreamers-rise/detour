"""Do the strokes on a surface stand in rows, and is there a margin below them? Asks the pictures that `detour-read` made, and nothing else.

    python benchmarks/rows.py ink/t046.tif ink/t047.tif
    python benchmarks/rows.py benchmarks/pherc0139_rows.npz

The file holds what this script measured on PHerc. 0139: on 29 turns at the bottom, on 18 turns of the crushed middle and on turns to
compare them with. So the second line repeats the published numbers in three minutes and without a download.

Writing stands in rows. Two pieces of one surface, one to three centimetres apart, then have their ink at the same heights, and again one
line further up or down. The script cuts every picture into pieces of one centimetre, and says how much better such pieces agree at the
same height than half a line away, and at which distance they agree again. Then it moves every piece up or down at random and asks again.
Blotches run across the pieces too, so it is the distance that tells rows of writing from them, not the first number alone.

After that it says how much of the papyrus is dark 1 to 2 cm above its lower edge and how much further up, away from every broken edge.
"""

import argparse
import os
import sys
from dataclasses import dataclass

import numpy as np
import tifffile
from scipy import ndimage

PIXEL = 9.596  # micrometres of a picture of the 2.4 µm scan of PHerc. 0139
LINE = 4.6  # millimetres from line to line in the published layers of that scroll
STEP = 10  # pixels of a step down the sheet
WIDE = 10.0  # millimetres of a piece
APART = (1, 3)  # pieces from one to the other, at least and at most
FAR = 8.0  # millimetres by which one piece is moved against the other
SAME, HALF, NEXT = 0.5, (1.8, 2.8), (3.4, 6.2)  # millimetres: the same height, half a line away, and where the next line is looked for
DRAWS = 100_000  # how often every piece is moved at random
STRONG = 0.6  # how sure the ink model has to be of a dark pixel
INSIDE = 2.5  # millimetres that a place has to lie away from every broken edge
BLOCK = 8  # pixels of a block, of which the share of dark ones is taken
BAND, TOP = 2.5, 70.0  # millimetres of a band above the lower edge, and of all of them
LOW, ABOVE = (10, 20), (25, 65)  # millimetres above the lower edge that are compared
ENOUGH = 0.5  # cm² of papyrus that have to be read there


@dataclass
class Picture:
    """What was measured on a picture: the ink of every piece by height, and the dark and the read papyrus of every band above its edge in cm²."""

    ink: np.ndarray
    step: float
    dark: np.ndarray
    read: np.ndarray


def known_pixels(picture: np.ndarray) -> np.ndarray:
    """Which pixels were read. Beside ink a 0 says that there is none, elsewhere that nothing was read."""
    return ndimage.maximum_filter(picture, 5) > 0


def ink_by_height(picture: np.ndarray, known: np.ndarray, pixel: float) -> np.ndarray:
    """The ink of every piece at every height, and NaN where less than half of it was read: pieces x heights."""
    wide = int(WIDE / pixel)
    rows, pieces = picture.shape[0] // STEP, picture.shape[1] // wide

    def total(values):
        return values[: rows * STEP, : pieces * wide].reshape(rows, STEP, pieces, wide).sum((1, 3), dtype=np.float64)

    ink, many = total(picture.astype(np.float32) / 255 * known), total(known)
    return np.where(many > STEP * wide / 2, ink / np.maximum(many, 1), np.nan).T


def by_edge(picture: np.ndarray, known: np.ndarray, pixel: float) -> tuple[np.ndarray, np.ndarray]:
    """The dark and the read papyrus in every band above the lower edge, in cm²."""
    rows, columns = (side // BLOCK for side in picture.shape)
    side = pixel * BLOCK

    def share(values):
        return values[: rows * BLOCK, : columns * BLOCK].astype(np.float32).reshape(rows, BLOCK, columns, BLOCK).mean((1, 3))

    read, dark = share(known), share((picture >= STRONG * 255) & known)
    sheet = ndimage.binary_closing(np.pad(read > 0.5, 40), iterations=int(0.6 / side))[40:-40, 40:-40]  # small holes are no broken edges
    inside = ndimage.distance_transform_edt(np.pad(sheet, 1))[1:-1, 1:-1] * side > INSIDE
    lowest = np.flatnonzero(sheet.mean(1) > 0.02)[-1]
    band = ((lowest - np.arange(rows)) * side / BAND).astype(int)
    counts = (lowest >= np.arange(rows)) & (band < TOP / BAND)
    return tuple(np.bincount(band[counts], (part * inside).sum(1)[counts], int(TOP / BAND)) * side**2 / 100 for part in (dark, read))


def measured(path: str, um: float) -> Picture:
    """What a picture of `detour-read` says, whose pixels are `um` micrometres wide."""
    picture, pixel = tifffile.imread(path), um / 1000
    known = known_pixels(picture)
    return Picture(ink_by_height(picture, known, pixel), STEP * pixel, *by_edge(picture, known, pixel))


def evened(ink: np.ndarray, step: float) -> np.ndarray:
    """What a piece has more or less at a height than within half a line of it, over its spread."""
    reach = round(LINE / step) | 1
    known, box = np.isfinite(ink), np.ones(reach)
    many = np.convolve(known, box, "same")
    more = np.where(known & (many > 0.6 * reach), ink - np.convolve(np.where(known, ink, 0), box, "same") / np.maximum(many, 1), np.nan)
    known = np.isfinite(more)
    if known.sum() <= reach:
        return np.full(len(ink), np.nan)
    more = np.where(known, ndimage.gaussian_filter1d(np.where(known, more, 0), 0.3 / step), np.nan)
    spread = np.nanstd(more)
    return more / spread if spread > 0 else np.full(len(ink), np.nan)


class Rows:
    """The pieces of one or more pictures, and how well those near each other agree when one is moved up or down."""

    def __init__(self, pictures: list[Picture]):
        self.step, self.pieces, self.near = pictures[0].step, [], []
        for picture in pictures:
            first = len(self.pieces)
            self.pieces += [evened(piece, self.step) for piece in picture.ink]
            for apart in range(APART[0], APART[1] + 1):
                self.near += [(k, k + apart) for k in range(first, len(self.pieces) - apart)]
        self.reach = int(FAR / self.step)
        self.far = np.abs(np.arange(-self.reach, self.reach + 1) * self.step)
        self.many = np.maximum(self._total([np.isfinite(piece).astype(float) for piece in self.pieces]), 1)
        self.agreement = self._total([np.nan_to_num(piece) for piece in self.pieces]) / self.many
        same, half = self.far <= SAME, (self.far >= HALF[0]) & (self.far <= HALF[1])
        self.weight = same / same.sum() - half / half.sum()

    def _total(self, pieces: list[np.ndarray]) -> np.ndarray:
        """The products of all near pieces, summed over the heights, for every step by which the second is moved against the first."""
        return sum((np.correlate(np.pad(pieces[b], self.reach), pieces[a], "valid") for a, b in self.near), np.zeros(len(self.far)))

    def score(self) -> float:
        """How much better the pieces agree at the same height than half a line away."""
        return float(self.weight @ self.agreement)

    def next_line(self) -> float:
        """The distance in millimetres at which the pieces agree again."""
        both = np.where((self.far > NEXT[0]) & (self.far < NEXT[1]), self.agreement + self.agreement[::-1], -np.inf)
        return float(self.far[np.argmax(both)])

    def moved(self, piece: int) -> np.ndarray:
        """A piece moved down by every number of steps, what leaves it below coming in again above: moves x heights."""
        at = np.flatnonzero(np.isfinite(self.pieces[piece]))
        out = np.zeros((max(len(at), 1), len(self.pieces[piece])))
        out[:, at] = self.pieces[piece][at][(np.arange(len(at)) - np.arange(len(at))[:, None]) % max(len(at), 1)]
        return out

    def by_chance(self, seed: int = 1) -> np.ndarray:
        """The scores when every piece is moved by its own random amount.

        Two near pieces add to the score what depends on their own two moves only, so that is worked out once for all moves.
        """
        random, ways, out = np.random.default_rng(seed), {}, np.zeros(DRAWS)
        moves = [random.integers(max(int(np.isfinite(piece).sum()), 1), size=DRAWS) for piece in self.pieces]
        for a, b in self.near:
            for piece in (a, b):
                ways.setdefault(piece, self.moved(piece))
            high = np.arange(len(self.pieces[a]))
            gap = high[:, None] - high + self.reach
            weight = np.where((gap >= 0) & (gap <= 2 * self.reach), (self.weight / self.many)[np.clip(gap, 0, 2 * self.reach)], 0)
            out += (ways[a] @ weight.T @ ways[b].T)[moves[a], moves[b]]
        return out


def told(name: str, rows: Rows) -> str:
    """A line about the rows of one or more pictures."""
    score, chance = rows.score(), rows.by_chance()
    as_good = int((chance >= score).sum())
    often = f"as high once in {len(chance) / as_good:,.0f} tries" if as_good else f"never as high in {len(chance):,} tries"
    return (
        f"{name:<5} {score:.2f}, moved at random {abs(chance.mean()):.2f} +- {chance.std():.2f}, at most {chance.max():.2f} ({often}). "
        f"The pieces agree again {rows.next_line():.1f} mm further"
    )


def margin(pictures: list[Picture]) -> tuple[float, float]:
    """The share of the papyrus that is dark near its lower edge, and further up. NaN where hardly anything was read."""
    dark, read = (sum(getattr(picture, part) for picture in pictures) for part in ("dark", "read"))
    bands = [slice(*(int(mm / BAND) for mm in part)) for part in (LOW, ABOVE)]
    return tuple(float(dark[band].sum() / read[band].sum()) if read[band].sum() > ENOUGH else float("nan") for band in bands)


def groups_of(paths: list[str], um: float) -> dict[str, dict[str, Picture]]:
    """The pictures by group and name, measured now or read from a file."""
    if not paths[0].endswith(".npz"):
        return {"these pictures": {os.path.splitext(os.path.basename(path))[0]: measured(path, um) for path in paths}}
    groups = {}
    with np.load(paths[0]) as held:
        for name in held.files:
            group, picture, part = name.split("|")
            groups.setdefault(group, {}).setdefault(picture, {})[part] = held[name].astype(float)
    return {
        group: {name: Picture(parts["ink"], float(parts["step"]), parts["dark"], parts["read"]) for name, parts in some.items()}
        for group, some in groups.items()
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("pictures", nargs="+", help="pictures <name>.tif that detour-read wrote, or a file of measured pictures")
    p.add_argument("--um", type=float, default=PIXEL, help=f"micrometres of a pixel (default: {PIXEL}, those of the 2.4 µm scan of PHerc. 0139)")
    p.add_argument("--save", metavar="GROUP=FILE.npz", help="add what was measured to this file, under this group's name")
    args = p.parse_args(argv)
    groups = groups_of(args.pictures, args.um)
    if args.save:
        group, path = args.save.split("=", 1)
        held = {}
        if os.path.exists(path):
            with np.load(path) as old:
                held = {name: old[name] for name in old.files}
        for name, picture in next(iter(groups.values())).items():
            for part, kind in (("ink", np.float16), ("step", np.float64), ("dark", np.float32), ("read", np.float32)):
                held[f"{group}|{name}|{part}"] = np.asarray(getattr(picture, part), kind)
        np.savez_compressed(path, **held)
    for group, pictures in groups.items():
        print(f"{group}:")
        for name, picture in pictures.items():
            print("  " + told(name, Rows([picture])))
        if len(pictures) > 1:
            print("  " + told("all", Rows(list(pictures.values()))))
        shares = {name: margin([picture]) for name, picture in pictures.items()} | {"all": margin(list(pictures.values()))}
        shares = {name: share for name, share in shares.items() if np.isfinite(share).all()}
        if shares:
            print(f"  dark papyrus {LOW[0]} to {LOW[1]} mm above the lower edge, and {ABOVE[0]} to {ABOVE[1]} mm above it:")
            print("  " + ", ".join(f"{name} {low:.1%} and {above:.1%}" for name, (low, above) in shares.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
