"""Where was a roll glued together? Finds the joins of its sheets by the amount of papyrus alone, and compares two parts of one scroll by them.

    python benchmarks/joins.py top
    python benchmarks/joins.py top lowest
    python benchmarks/joins.py benchmarks/pherc0139_papyrus.npz

`top` and `lowest` are folders that `detour-roll` wrote. The file holds what it measured on PHerc. 0139: on the top part, on everything
below it, and on the lowest part as it was counted before the repair. So the last line repeats the published numbers in a few seconds and
without a download.

A roll was made of sheets that were glued side by side. Where two of them overlap there is more papyrus, from the top of the roll to its
bottom. `detour-roll` measures the amount of papyrus at every place of the strip, 72 to a turn, once for every 4.8 mm of height. Joins are
the places where it stands out at nearly every height, and that have a neighbour at the distance which is commonest among such places.
Then the script looks for the same joins in the other parts of the scroll: first at the same places of the strip, as if all parts had the
same turn numbers, and then at the same angles only, because a part that was counted by itself may be some whole turns off.
"""

import argparse
import glob
import os
import sys
import warnings
from dataclasses import dataclass

import numpy as np

from detour.barcode import PLACES, Likeness
from detour.layers import read_surface
from detour.slabs import Slab
from detour.strip import numbered_turns
from detour.where import finished

WIDE = 12.0  # millimetres of the strip over which the amount is averaged, about as wide as two sheets overlap
APART = 45.0  # millimetres between two strong places at least
STRONG = 0.5  # spreads by which the mean of all heights has to stand out
STANDS = 0.3  # spreads by which one height has to stand out
HEIGHTS = 0.75  # share of the heights at which a join stands out
NEAR = 7.0  # millimetres round a place that are its own
LENGTHS = np.arange(100, 250.5, 0.5)  # millimetres from one join to the next that are tried
CLOSE = 8.0  # millimetres by which a distance may differ from the commonest one
SHIFTS = np.arange(-6, 7)  # turns by which the numbers of a part that was counted by itself may be off
CHANGE = 1.0  # what it costs when they are off by one turn more or less at the next join: as much as a join that stands out by one spread gives
TRIES, DRAWS, ANGLES = 4000, 200_000, 20_000  # how often chance is asked


@dataclass
class Papyrus:
    """The amount of papyrus along the strip of one part of a scroll: heights x places, evened, and where the places begin in millimetres."""

    amount: np.ndarray
    edges: np.ndarray

    def __post_init__(self):
        self.at = (self.edges[1:] + self.edges[:-1]) / 2
        known = np.isfinite(self.amount)
        self.known = known.sum(0)
        mean = np.where(self.known > 0, np.where(known, self.amount, 0).sum(0) / np.maximum(self.known, 1), np.nan)
        self.level = averaged(mean, self.at)  # the mean of all heights


def averaged(values: np.ndarray, at: np.ndarray) -> np.ndarray:
    """The mean over `WIDE` millimetres, and 0 where nothing is known."""
    known = np.isfinite(values)
    total, many = np.r_[0, np.cumsum(np.where(known, values, 0))], np.r_[0, np.cumsum(known)]
    a, b = np.searchsorted(at, at - WIDE / 2), np.searchsorted(at, at + WIDE / 2, "right")
    return (total[b] - total[a]) / np.maximum(many[b] - many[a], 1)


def evened(amount: np.ndarray) -> np.ndarray:
    """What a place has more or less than the strip within a turn on either side, over the spread within three turns."""

    def mean(values, reach):
        ones = np.ones(2 * reach + 1)
        return np.convolve(np.where(known, values, 0), ones, "same") / np.maximum(np.convolve(known, ones, "same"), 1)

    known = np.isfinite(amount)
    more = np.where(known, amount - mean(amount, PLACES), np.nan)
    return more / np.sqrt(np.maximum(mean(np.square(more), 3 * PLACES), 1e-12))


def places_of(turn) -> np.ndarray:
    """The length of every place of a turn in voxels, from the inside of the roll outwards."""
    points, _ = read_surface(turn.path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        steps = np.nanmedian(np.linalg.norm(np.diff(points, axis=1), axis=-1), 0)
    steps = np.where(np.isfinite(steps), steps, np.nanmedian(steps))
    return np.diff(np.interp(np.linspace(0, len(steps), PLACES + 1), np.arange(len(steps) + 1), np.r_[0, np.cumsum(steps)]))[::-1]


def measured(roll: str) -> Papyrus:
    """The amount of papyrus on the turns of a finished count, by its final numbers."""
    _, scan, about = finished(roll, "spiral-inputs.json", "roll.json")
    work, which, bands = os.path.join(roll, "work"), Likeness.load().names.index("weight"), []
    for path in sorted(glob.glob(os.path.join(glob.escape(work), "slab_*.npz"))):
        k = int(os.path.basename(path)[5:-4])
        with np.load(path) as held:
            slab = Slab.of({name: held[name] for name in held.files})
        together = os.path.join(work, "turns.npz")
        with np.load(together if os.path.exists(together) else os.path.join(work, f"alone_{k:02d}.npz")) as held:
            turn = held[f"turn_{k}" if os.path.exists(together) else "turn"].astype(int)
        bands += list(slab.codes(turn, -1 if about["winds"] == "in" else 1)[..., which].astype(float))
    if not bands:
        raise ValueError(f"{work} holds no slab files. detour-roll writes them, and what it has measured stands in them.")
    found = {turn.number: places_of(turn) for turn in numbered_turns(roll)}
    whole = np.array([found[n].sum() if n in found else np.nan for n in range(max(found) + 1)])
    some = np.flatnonzero(np.isfinite(whole))
    steps = np.array([found[n] if n in found else np.full(PLACES, np.interp(n, some, whole[some], left=0) / PLACES) for n in range(len(whole))])
    edges = np.r_[0, np.cumsum(steps)] * scan["scroll"]["voxel_size_um"] / 1000
    level = np.full((len(bands), min(len(edges) - 1, max(map(len, bands)))), np.nan)
    for row, band in zip(level, bands):
        row[: len(band)] = band[: len(row)]
    return Papyrus(np.stack([evened(row) for row in level]), edges[: level.shape[1] + 1])


def strong_places(part: Papyrus) -> np.ndarray:
    """The places where the papyrus stands out most in their neighbourhood, in the order of the strip."""
    found, level = [], np.where(part.known >= HEIGHTS * len(part.amount), part.level, -np.inf)
    for place in np.argsort(level)[::-1]:
        if level[place] < STRONG:
            break
        if all(abs(part.at[place] - part.at[other]) > APART for other in found):
            found.append(place)
    return np.array(sorted(found), int)


def pairs(at: np.ndarray) -> np.ndarray:
    """How many pairs of places lie at each of the distances that are tried."""
    far = np.abs(at[:, None] - at)[np.triu_indices(len(at), 1)]
    return (np.abs(far[:, None] - LENGTHS) <= CLOSE).sum(0)


def scattered(random, many: int, first: float, last: float) -> np.ndarray:
    """As many places at random between two others, none nearer to the next than `APART`."""
    gaps = random.dirichlet(np.ones(many - 1)) * (last - first - APART * (many - 1))
    return first + np.r_[0, np.cumsum(gaps + APART)]


def find_joins(part: Papyrus) -> dict:
    """The joins of a part, and how often as many places at random have as many pairs at one distance."""
    places = strong_places(part)
    if len(places) < 3:
        raise ValueError("Too few places stand out to look for joins.")
    at, random = part.at[places], np.random.default_rng(0)
    count = pairs(at)
    common = float(LENGTHS[count == count.max()].mean())
    chance = np.array([pairs(scattered(random, len(at), at[0], at[-1])).max() for _ in range(TRIES)])
    out = []
    for place in places:
        own = part.amount[:, np.abs(part.at - part.at[place]) <= NEAR]
        own = own[np.isfinite(own).any(1)]
        out.append(np.mean(np.nanmean(own, 1) > STANDS))
    partner = (np.abs(np.abs(at[:, None] - at) - common) <= CLOSE).any(1)
    return {"strong": places, "common": common, "pairs": int(count.max()), "chance": chance, "joins": places[partner & (np.array(out) >= HEIGHTS)]}


def at_the_same_places(part: Papyrus, joins: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """How much more papyrus another part has at the joins, and in the mean of as many places at random between the first and the last."""
    random = np.random.default_rng(0)
    draws = [part.level[random.integers(joins[0], joins[-1] + 1, (1000, len(joins)))].mean(1) for _ in range(DRAWS // 1000)]
    return part.level[joins], np.concatenate(draws)


def shifted(part: Papyrus, places: np.ndarray) -> np.ndarray:
    """How much more papyrus a part has at some places, and whole turns away from them: ... x `SHIFTS`."""
    at = places[..., None] + SHIFTS * PLACES
    return np.where((at >= 0) & (at < len(part.level)), part.level[np.clip(at, 0, len(part.level) - 1)], 0.0)


def followed(more: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The best way through the shifts from join to join: draws x joins x shifts in, its worth and the shifts out."""
    price, best, back = CHANGE * np.abs(SHIFTS[:, None] - SHIFTS), more[:, 0], []
    for k in range(1, more.shape[1]):
        ways = best[:, None] - price
        back.append(ways.argmax(-1))
        best = ways.max(-1) + more[:, k]
    way = [best.argmax(-1)]
    for came in back[::-1]:
        way.append(np.take_along_axis(came, way[-1][:, None], 1)[:, 0])
    return best.max(-1), SHIFTS[np.stack(way[::-1], 1)]


def at_the_same_angles(part: Papyrus, joins: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """How well a part fits the joins if its numbers may be off by whole turns, by how many, and how well it fits at random angles."""
    random = np.random.default_rng(0)
    worth, way = followed(shifted(part, joins)[None])
    draws = joins // PLACES * PLACES + random.integers(0, PLACES, (ANGLES, len(joins)))
    return float(worth[0]), way[0], followed(shifted(part, draws))[0]


def once_in(real: float, draws: np.ndarray) -> str:
    """How often chance does as well."""
    as_good = int((draws >= real).sum())
    return f"never in {len(draws):,} tries" if not as_good else f"once in {len(draws) / as_good:,.0f} tries"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("parts", nargs="+", help="folders that detour-roll wrote, the first with the joins to look for in the others, or a file of measured parts")
    p.add_argument("--save", help="write what was measured to this file")
    args = p.parse_args(argv)
    if args.parts[0].endswith(".npz"):
        with np.load(args.parts[0]) as held:
            names = [name.removeprefix("amount of ") for name in held.files if name.startswith("amount of ")]
            parts = {name: Papyrus(held[f"amount of {name}"].astype(float), held[f"edges of {name}"].astype(float)) for name in names}
    else:
        parts = {os.path.basename(os.path.normpath(roll)): measured(roll) for roll in args.parts}
    if args.save:
        amounts = {f"amount of {name}": part.amount.astype(np.float16) for name, part in parts.items()}
        np.savez_compressed(args.save, **amounts, **{f"edges of {name}": part.edges.astype(np.float32) for name, part in parts.items()})
    (name, first), *others = parts.items()
    found = find_joins(first)
    joins, at = found["joins"], first.at[found["joins"]]
    print(f"{name}: {len(found['strong'])} places stand out along {first.at[found['strong'][-1]] / 1000:.1f} m of the strip")
    print(f"{found['pairs']} pairs of them lie {found['common']:.0f} mm apart, give or take {CLOSE:.0f}. With as many places at random "
          f"the commonest distance has {np.median(found['chance']):.0f} pairs, and as many as here {once_in(found['pairs'], found['chance'])}")
    if not len(joins):
        return 0
    gaps = np.diff(at)
    row = gaps[np.abs(gaps - found["common"]) <= CLOSE]
    print(f"{len(joins)} joins, places that have a neighbour at that distance and stand out at {HEIGHTS:.0%} of the heights at least, on the turns")
    print("  " + " ".join(f"{place / PLACES:.1f}" for place in joins))
    print(f"{len(row)} of the {len(gaps)} gaps between them are {row.mean():.1f} mm long, with a spread of {row.std(ddof=1):.1f} mm. All, in mm:")
    print("  " + " ".join(f"{gap:.0f}" for gap in gaps))
    for name, part in others:
        inside = joins[joins < len(part.level)]
        real, draws = at_the_same_places(part, inside)
        print(f"{name}: at the same {len(inside)} places the papyrus stands out by {real.mean():.2f} spreads, "
              f"at random places by {draws.mean():.2f} +- {draws.std():.2f}, as much {once_in(real.mean(), draws)}. One by one:")
        print("  " + " ".join(f"{value:.1f}" for value in real))
        worth, way, draws = at_the_same_angles(part, inside)
        print(f"  if its numbers may be off by whole turns, it fits by {worth:.1f}, at random angles by {draws.mean():.1f} +- {draws.std():.1f}, "
              f"as well {once_in(worth, draws)}. Then they are off by")
        print("  " + " ".join(f"{by:+d}" if by else "0" for by in way))
    return 0


if __name__ == "__main__":
    sys.exit(main())
