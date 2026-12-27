"""The `detour-roll` command: gives every piece of papyrus in a scroll its turn of the roll, and writes the roll as one strip.

A scroll is one sheet, wound up, so a piece has its place once its turn is known. The roll is counted slab by slab
(`slabs.py`). The strip looks the same at every height, which shows where a slab lost a turn (`barcode.py`). With that as a weak
hint and with links from slab to slab, all slabs are then counted together. Finished steps stay in the folder `work`, so a run
that was stopped goes on from there.
"""

import argparse
import csv
import json
import os
import sys
import time

import numpy as np

from .barcode import (
    PLACES,
    Likeness,
    changes,
    common_strip,
    confirmed,
    evened,
    renumbered,
)
from .between import BEYOND, Judge, brightness
from .lines import UNIT, across_border, expected
from .rays import KNOT, RAYS, Rays, draw_rays, straight_rays
from .sheets import Course, clean_sheets, cut_jumps, piece_shares, sheet_lines
from .slabs import (
    FINE,
    LINK,
    SCALE,
    SPACE,
    Scroll,
    Slab,
    open_scroll,
    reach,
    slab_heights,
)
from .spiral import fit_level, numbered_points, write_fit_inputs, write_numbers
from .tifxyz import even_columns, surface_area, write_surface
from .turns import cost, number
from .umbilicus import find_axis
from .volume import web_address
from .windings import write_windings

CLEAR = 0.05  # how much more it must cost to count the papyrus wound the wrong way, as a share of what all links over the end of a turn weigh
CONFIRMED = 0.5  # share of a turn's places in one slab that the other slabs must confirm before it counts as confirmed there
OVERVIEW = 8  # every so many rows, the whole strip is written; its columns lie as far apart as these rows
EVERY = 4  # rows and rays of which one is written as turn numbers for the spiral fitter
SMALL = 0.1  # square centimetres; a turn of which less was found is not written
FILLED = 2**15  # what a radius on disk is raised by where the map shows nothing and the sheet was filled in


class Work:
    """The folder of finished steps. It belongs to one set of inputs and refuses another."""

    def __init__(self, folder: str, inputs: dict):
        self.folder = folder
        os.makedirs(folder, exist_ok=True)
        path = self.path("inputs.json")
        if os.path.exists(path):
            with open(path) as f:
                before = json.load(f)
            other = sorted(k for k in before.keys() | inputs.keys() if before.get(k) != inputs.get(k))
            if other:
                raise ValueError(f"{folder} holds a run with another {' and '.join(other)}. Choose another output folder, or delete it.")
        with open(path, "w") as f:
            json.dump(inputs, f, indent=2)

    def path(self, name: str) -> str:
        return os.path.join(self.folder, name)

    def keep(self, name: str, make) -> str:
        """The file that holds the arrays of this name. Where there is none yet, `make` returns them; it appears once it is complete."""
        path = self.path(f"{name}.npz")
        if not os.path.exists(path):
            with open(path + ".part", "wb") as f:
                np.savez(f, **make())
            os.replace(path + ".part", path)
        return path

    def get(self, name: str, make=None) -> dict:
        """The arrays of this name, made if there are none yet."""
        with np.load(self.keep(name, make)) as f:
            return {k: f[k] for k in f.files}


class Count:
    """The count of a scroll's turns, step by step."""

    def __init__(self, scroll: Scroll, heights: list, work: Work, judge: Judge, straight: bool, workers: int, say):
        self.scroll, self.heights, self.work, self.judge, self.workers, self.say = scroll, heights, work, judge, workers, say
        self.rays = self._drawn(straight)
        self.likeness = Likeness.load()
        self.full = self._read()
        self.middle_first = sorted(self.full, key=lambda k: abs(k - self.full[len(self.full) // 2]))
        self.seam = 0

    def _drawn(self, straight: bool) -> Rays:
        """The rays of the whole scroll: bent, so that they meet the sheets squarely, or straight ones from the axis."""

        def draw():
            low, high = self.heights[0][0], self.heights[-1][-1]
            far = reach(self.scroll, np.concatenate(self.heights))
            if straight:
                rays = straight_rays(self.scroll.axis, low, high, far + BEYOND + KNOT)
            else:
                rays = draw_rays(self.scroll.map, self.scroll.axis, low, high, far, self.workers)
                self.say(f"rays drawn in {len(rays.heights)} cross-sections")
            if rays.length * FINE >= FILLED:
                raise ValueError(f"The map reaches {far * UNIT / 1000:.0f} mm from the axis. Check the axis and the size of the voxels.")
            return {"heights": rays.heights, "way": rays.way}

        return Rays(**self.work.get("rays", draw))

    def _read(self) -> list[int]:
        """Reads every slab, the middle one first, and returns the numbers of those that hold sheets."""
        scroll, work, n = self.scroll, self.work, len(self.heights)

        def light(lines):
            return work.get("brightness", lambda: {"light": brightness(scroll.scan, self.rays, lines)})["light"]

        def read(k):
            slab = Slab.read(scroll, self.rays, self.heights[k], self.judge, self.likeness.names, light, self.workers)
            self.say(
                f"slab {k + 1} of {n}: "
                + (f"{len(slab.ring.lines.radius):,} lines in {np.count_nonzero(slab.sizes()):,} patches" if slab else "nothing there")
            )
            return slab.arrays() if slab else {"empty": True}

        full = []
        for k in sorted(range(n), key=lambda k: abs(k - n // 2)):
            with np.load(work.keep(f"slab_{k:02d}", lambda k=k: read(k))) as f:
                if "empty" not in f.files:
                    full.append(k)
        if not full:
            raise ValueError("The map shows no two sheets behind each other at these heights.")
        return sorted(full)

    def slab(self, k: int) -> Slab:
        return Slab.of(self.work.get(f"slab_{k:02d}"))

    def find_winding(self):
        """Sets `seam`: the turn that follows on turn t over the end of the last ray is t + `seam`.

        A few rows after the other are counted both ways, those in the middle of the scroll first, until one way is clearly the cheaper one.
        """

        def ask():
            costs = np.zeros(3)
            for height, k in ((h, k) for h in (0.5, 0.2, 0.8) for k in self.middle_first):
                costs += self.slab(k).winding(height)
                if abs(costs[1] - costs[0]) >= CLEAR * costs[2] > 0:
                    break
            return {"costs": costs}

        inwards, outwards, links = self.work.get("winding_costs", ask)["costs"]
        if not abs(outwards - inwards) >= CLEAR * links > 0:
            raise ValueError("The map does not show clearly which way the papyrus winds. Look at a cross-section and give --winds in or --winds out.")
        self.seam = -1 if inwards < outwards else 1
        more = max(inwards, outwards) / max(min(inwards, outwards), 1)
        self.say(f"the papyrus winds {'inwards' if self.seam < 0 else 'outwards'} as the angle grows (the other way costs {more:.1f} times as much)")

    def alone(self, k: int) -> dict:
        """The turns of one slab by its own evidence, and what the strip looks like then."""

        def make():
            slab = self.slab(k)
            turn, flow = slab.count(self.seam, self.workers)
            self.say(f"slab {k + 1}: {turn.max() + 1} turns by its own evidence")
            return {"turn": turn.astype(np.int16), "flow": flow, "codes": slab.codes(turn, self.seam)}

        return self.work.get(f"alone_{k:02d}", make)

    def compare(self) -> dict:
        """How many turns every slab is short of at each place of the strip, and how sure that is."""

        def make():
            short, sure = common_strip([self.alone(k)["codes"] for k in self.full], self.likeness)
            return {f"short_{k}": v for k, v in zip(self.full, short)} | {f"sure_{k}": v for k, v in zip(self.full, sure)}

        found = self.work.get("strip", make)
        for k in self.full:
            lost = [f"{s} from turn {at:.0f} on" for at, s in changes(found[f"short_{k}"]) if s]
            self.say(f"slab {k + 1}: turns that the other heights show and it does not: {', '.join(lost) or 'none'}")
        return found

    def _border(self, k: int):
        """Links between slab k and the one on top of it."""
        return self.work.get(f"border_{k:02d}", lambda: dict(zip("abw", across_border(self.slab(k).ring, self.slab(k + 1).ring, self.rays))))

    def together(self) -> dict:
        """The turns of all slabs in one count: by the evidence of each, the links over their borders and what the others say.

        The innermost turn of all is 0. Counted one after the other instead, a crushed slab would drag its neighbours along.
        """

        def make():
            strip, borders = self.compare(), {k: self._border(k) for k in self.full if k + 1 in self.full}
            first, wishes, inner, start = {}, [], [], [np.zeros(1, int)]
            many, held = 1, 0  # piece 0 stands for turn 0 of the strip; some patches hold no line

            def wish(a, b, d, up, down, flow=0):
                kinds = ("i4", "i4", "i4", "f4", "f4", "i4")
                wishes.append([np.broadcast_to(v, len(b)).astype(kind) for v, kind in zip((a, b, d, up, down, flow), kinds)])

            for k in self.full:
                slab = self.slab(k)
                own = self.alone(k)
                turn, (patch, hint, weight) = slab.corrected(own["turn"].astype(int), strip[f"short_{k}"], strip[f"sure_{k}"], self.seam)
                a, b, d, up, down, _ = slab.wishes(self.seam)
                wish(a + many, b + many, d, up, down, own["flow"])
                wish(0, patch + many, hint, weight, weight)
                if k - 1 in first:
                    v = borders[k - 1]
                    wish(v["a"] + first[k - 1], v["b"] + many, 0, LINK * v["w"], LINK * v["w"])
                inner.append(np.unique(slab.pairs.inner) + many)
                start.append(turn)
                first[k] = many
                many += slab.ring.patches
                held += np.count_nonzero(slab.sizes())
            self.say(f"counting all slabs together: {held:,} patches")
            *wishes, flow = (np.concatenate(v) for v in zip(*wishes))
            turn = number(many, *wishes, np.concatenate(start), flow, SCALE)
            turn -= turn[np.concatenate(inner)].min()
            return {f"turn_{k}": v.astype(np.int16) for k, v in zip(self.full, np.split(turn, [first[k] for k in self.full])[1:])}

        if len(self.full) == 1:
            return {f"turn_{self.full[0]}": self.alone(self.full[0])["turn"]}
        return self.work.get("turns", make)

    def report(self, turns: dict) -> tuple[list[dict], np.ndarray]:
        """What each slab's count costs and how much of it is confirmed, and the confirmed share of every turn's places in each slab: slabs x turns.

        The other slabs are asked twice, by the turns they have now and by what each shows on its own evidence alone, see
        `barcode.confirmed`. The share is NaN where nothing is seen or there is no other slab to ask.
        """
        slabs, codes, alone, number = [], [], [], 1 + max(int(v.max()) for v in turns.values())
        for k in self.full:
            slab, turn, own = self.slab(k), turns[f"turn_{k}"].astype(int), self.alone(k)
            a, b, d, up, down, link = slab.wishes(self.seam)
            parted = float(up[link][(turn[b] - turn[a] != d)[link]].sum() / max(up[link].sum(), 1e-9))
            z = self.heights[k][[0, -1]] * self.scroll.pace
            about = {"z": z.tolist(), "lines": len(slab.ring.lines.radius), "cost": cost(turn, a, b, d, up, down)}
            slabs.append(about | {"links_parted": parted, "confirmed": None})
            codes.append([evened(v) for v in slab.codes(turn, self.seam)])
            by, which = np.unique(turn - own["turn"], return_inverse=True)
            alone.append([evened(v) for v in renumbered(own["codes"], int(by[np.bincount(which, slab.sizes()).argmax()]))])
        shares = np.full((len(self.heights), number), np.nan)
        for k, about, code, known in zip(self.full, slabs, codes, confirmed(codes, alone, self.likeness)) if len(self.full) > 1 else ():
            met = np.any([np.isfinite(c[:, 0]) for c in code], 0)
            about["confirmed"] = float((met & known).sum() / max(met.sum(), 1))
            t = np.arange(len(met)) // PLACES
            seen, agree = (np.bincount(t, v, number)[:number] for v in (met, met & known))
            shares[k] = np.where(seen > 0, agree / np.maximum(seen, 1), np.nan)
        return slabs, shares

    def sheets(self, turns: dict) -> np.ndarray:
        """Radius of every turn at every row and ray in steps of 1 / `FINE` of a unit, 0 where nothing is kept; stays on disk.

        A point that was filled in rather than seen has `FILLED` added to it.
        """
        first = np.r_[0, np.cumsum([len(z) for z in self.heights])]
        shape = (1 + max(int(v.max()) for v in turns.values()), int(first[-1]), RAYS)
        out = np.lib.format.open_memmap(self.work.path("sheets.npy"), "w+", np.uint16, shape)
        for k in self.full:
            ring, turn = self.slab(k).ring, turns[f"turn_{k}"].astype(np.int32)
            turn = np.where(ring.patch >= 0, turn[ring.patch], -1)
            sheet, seen = clean_sheets(ring.lines, turn, expected(ring.lines, self.rays), shape[0], self.seam)
            kept, part = np.isfinite(sheet), out[:, first[k] : first[k + 1]]
            part[:] = np.where(kept, np.round(sheet * FINE), 0)
            part[kept & ~seen] += FILLED
            self.say(f"slab {k + 1}: sheets laid out")
        for row in first[1:-1]:
            near = slice(max(row - 8, 0), row + 8)
            part = as_radius(out[:, near])
            lines, turn = sheet_lines(part, np.concatenate(self.heights)[near])
            cut_jumps(part, Course.of(lines, turn, expected(lines, self.rays), shape[0], self.seam), self.seam)
            out[:, near] = np.where(np.isfinite(part), out[:, near], 0)
        return out


def as_radius(stored, only_seen: bool = False) -> np.ndarray:
    """Radii in units, NaN where nothing is kept, or `only_seen` where nothing was seen."""
    kept = (0 < stored) & (stored < FILLED) if only_seen else stored > 0
    return np.where(kept, (stored % FILLED) / np.float32(FINE), np.float32(np.nan))


def turn_points(radius, heights, rays: Rays) -> np.ndarray:
    """Points of a turn, rows x rays x xyz. The last column of `radius` is the first ray once more, for the turn that it goes on as."""
    z = np.asarray(heights, float)[:, None]
    points = rays.place(z, np.arange(RAYS + 1) % RAYS, radius)
    return np.dstack([points[..., ::-1], np.where(np.isfinite(radius), z, np.nan)])


def wide_enough(points) -> bool:
    """Whether any two points are neighbours in a row, without which there is no surface to write."""
    return bool(np.isfinite(np.diff(points[..., 0], axis=1)).any())


def write_roll(args, scroll: Scroll, rays: Rays, slabs: list, stored, seam: int, shares) -> list[dict]:
    """Writes every turn and the whole strip as surfaces and the turn numbers for the spiral fitter; returns a row for every turn.

    `slabs` holds the heights of each slab, and `shares` how much of each turn is confirmed there. A turn's confirmed area is
    the part of it in slabs where at least `CONFIRMED` of its places are, and None where there was no other slab to ask.
    The surfaces hold points that were filled in and mark them; the turn numbers are only those of points that were seen.
    The strip runs from the outside of the roll on the left to its core on the right. Where the papyrus winds outwards, the
    scroll lay upside down in the scanner, and both sides are turned round.
    """
    turns, pace, um, heights = len(stored), scroll.pace, UNIT / scroll.pace, np.concatenate(slabs)
    slab, asked = np.repeat(np.arange(len(slabs)), [len(z) for z in slabs]), bool(np.isfinite(shares).any())
    none, rows, strip, numbered = np.zeros(len(heights), stored.dtype), [], [], {}

    def surface(layers, name, step, **more):
        folder, points, filled = os.path.join(args.out, name), layers[..., :3] * pace, layers[..., 3] > 0
        write_surface(points, folder, step * pace, "detour-roll", args.map, scroll.finer, um, packed="zlib", filled=filled, **more)

    for t in reversed(range(turns)):
        turn = np.c_[stored[t], stored[t + seam, :, 0] if 0 <= t + seam < turns else none]
        points = turn_points(as_radius(turn), heights, rays)
        if not wide_enough(points):
            continue
        layers = np.dstack([points, turn >= FILLED, np.broadcast_to(np.arange(RAYS + 1), turn.shape)])[::-seam, ::-seam]
        even = even_columns(layers, SPACE)
        area = surface_area(even[::2, ::2, :3]) * (UNIT * 1e-4) ** 2  # between closer points, their unevenness would count as area
        if area < SMALL:
            continue
        surface(even, f"turns/t{t:03d}", SPACE, turn=t)
        seen = np.where(even[..., 3:4] > 0, np.nan, even[..., :3])
        numbered[f"t{t:03d}"] = numbered_points(seen, even[..., 4], t, seam, scroll.axis) * [pace, pace, pace, 1]
        if wide_enough(layers[::OVERVIEW]):
            strip.append(even_columns(layers[::OVERVIEW, :, :4], OVERVIEW * SPACE, crop=False).astype(np.float32))
        radius = as_radius(stored[t])
        kept = np.isfinite(radius)
        sure = np.average(shares[slab, t] >= CONFIRMED, weights=kept.sum(1))
        row = {"turn": t, "area_cm2": area, "filled_cm2": float((stored[t] >= FILLED).sum() / kept.sum() * area)}
        row |= {"covered": float(kept.mean()), "radius_mm": float(np.nanmedian(radius)) * UNIT / 1000}
        rows.append(row | {"confirmed_cm2": float(sure * area) if asked else None})
    if not rows:
        raise ValueError(f"No turn holds {SMALL} square centimetres of sheet.")
    surface(np.concatenate(strip, 1), "strip", OVERVIEW * SPACE)
    write_numbers(os.path.join(args.out, "abs_winding.json"), numbered, args.map, scroll.finer)
    seen, rows_kept = as_radius(stored[:, ::EVERY], only_seen=True), heights[::EVERY]
    write_windings(os.path.join(args.out, "windings"), seen, rows_kept, rays, scale=pace / 2 ** fit_level(pace), every=(1, EVERY))
    write_fit_inputs(args.out, scroll, args.map, seam, as_radius(stored[:, ::EVERY, ::EVERY]), rows_kept, rays, np.arange(0, RAYS, EVERY))
    with open(os.path.join(args.out, "turns.csv"), "w", newline="") as f:
        table = csv.DictWriter(f, list(rows[0]))
        table.writeheader()
        table.writerows({k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()} for r in reversed(rows))
    return rows


def run(args) -> dict:
    begin = time.monotonic()

    def say(text):
        print(f"{time.monotonic() - begin:6.0f} s  {text}", file=sys.stderr, flush=True)

    if args.workers < 1:
        raise ValueError("--workers must be at least 1.")
    scroll = open_scroll(args.map, args.scan, args.axis, args.voxel_um)
    pace = scroll.pace
    low, high = (None if z is None else z / pace for z in (args.z0, args.z1))
    if scroll.axis is None:
        scroll.axis = find_axis(scroll.map, low or 0.0, np.inf if high is None else high, args.workers)
        say(f"axis found from z {scroll.axis.z[0] * pace:.0f} to {scroll.axis.z[-1] * pace:.0f}")
    slabs = slab_heights(scroll, low, high)
    heights = np.concatenate(slabs)
    ends = [float(heights[0] * pace), float(heights[-1] * pace)]
    say(f"z {ends[0]:.0f} to {ends[1]:.0f}: {len(slabs)} slab{'s' * (len(slabs) > 1)} of up to 19 mm")
    say(f"the map is read at {scroll.map.size * UNIT:.1f} µm, the scan at {scroll.scan.size * UNIT:.1f} µm")
    inputs = {"map": args.map, "scan": args.scan, "axis": (web_address(args.axis) or os.path.abspath(args.axis)) if args.axis else "found"}
    inputs |= {"heights": ends, "voxel size": UNIT / pace, "judge": args.judge, "straight rays": args.straight}
    work = Work(os.path.join(args.out, "work"), inputs)
    count = Count(scroll, slabs, work, Judge(args.judge), args.straight, args.workers, say)
    if args.winds:
        count.seam = -1 if args.winds == "in" else 1
    else:
        count.find_winding()
    turns = count.together()
    report, shares = count.report(turns)
    stored = count.sheets(turns)
    rows = write_roll(args, scroll, count.rays, slabs, stored, count.seam, shares)
    say(f"{len(rows)} turns written")
    area, filled = (sum(r[k] for r in rows) for k in ("area_cm2", "filled_cm2"))
    pieces = piece_shares((as_radius(stored[:, i]) for i in range(len(heights))), count.seam)
    out = inputs | {"winds": "in" if count.seam < 0 else "out", "turns": len(rows), "area_cm2": area}
    sure = None if rows[0]["confirmed_cm2"] is None else sum(r["confirmed_cm2"] for r in rows)
    out |= {"area_cm2_filled": filled, "area_cm2_confirmed": sure, "area_cm2_of_largest_piece": float(pieces[0] * area)}
    out |= {"slabs": report}
    with open(os.path.join(args.out, "roll.json"), "w") as f:
        json.dump(out, f, indent=2)
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="detour-roll", description="Count the turns of a scroll and write it as one numbered strip of papyrus.")
    p.add_argument("map", help="OME-Zarr surface prediction of the whole scroll: a folder, an https:// address or s3://bucket/key")
    p.add_argument("--scan", required=True, help="the CT scan that the prediction was made from")
    p.add_argument("--axis", help="umbilicus JSON with control_points, in voxels of the scan: a file or an address (default: found)")
    p.add_argument("-o", "--out", required=True, help="folder for the strip; a run that was stopped goes on where it was")
    p.add_argument("--z0", type=float, help="lowest height, in voxels of the scan (default: where the axis begins)")
    p.add_argument("--z1", type=float, help="greatest height (default: where the axis ends)")
    p.add_argument("--voxel-um", type=float, help="voxel size of the scan in micrometres, if its name does not say it")
    p.add_argument("--winds", choices=("in", "out"), help="which way the papyrus winds from the x axis to the y axis (default: found)")
    p.add_argument("--straight", action="store_true", help="send straight rays out from the axis, as for a roll that was never crushed")
    p.add_argument("--judge", help="other weights for the judge than the ones that come with the package")
    p.add_argument("--workers", type=int, default=os.cpu_count() or 1, help="threads (default: one for every processor)")
    args = p.parse_args(argv)
    try:
        out = run(args)
    except (ValueError, OSError, KeyError, TypeError) as e:
        print(f"detour-roll: {e}", file=sys.stderr)
        return 1
    sure = out["area_cm2_confirmed"]
    print(f"{args.out}: {out['turns']} turns, {out['area_cm2']:.0f} cm2 of papyrus in one numbered strip", end="")
    print(f", {out['area_cm2_filled']:.0f} cm2 of it filled in where the map shows none", end="")
    print("" if sure is None else f", {sure:.0f} cm2 of it with a turn that other heights confirm", end="")
    print(f". Largest piece without a gap: {out['area_cm2_of_largest_piece']:.0f} cm2")
    return 0


if __name__ == "__main__":
    sys.exit(main())
