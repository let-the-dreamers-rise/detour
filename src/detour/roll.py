"""The `detour-roll` command: gives every piece of papyrus in a scroll its turn of the roll, and writes the roll as one strip.

A scroll is one sheet, wound up, so a piece has its place once its turn is known. The roll is counted slab by slab
(`slabs.py`). The strip looks the same at every height, which shows where a slab lost a turn (`barcode.py`). All slabs are then
counted again, with that as a weak hint and with links to the slabs below and above. Finished steps stay in the folder `work`,
so a run that was stopped goes on from there.
"""

import argparse
import csv
import json
import os
import sys
import time

import numpy as np

from .barcode import PLACES, SURE, Likeness, changes, common_strip, compare, evened
from .between import Judge, brightness
from .lines import RAYS, UNIT, across_border
from .sheets import clean_sheets, cut_jumps, piece_shares
from .slabs import FINE, LINK, SPACE, Scroll, Slab, open_scroll, reach, slab_heights
from .tifxyz import even_columns, surface_area, write_surface
from .turns import cost
from .volume import web_address
from .windings import write_windings

CLEAR = 0.05  # how much more it must cost to count the papyrus wound the wrong way, as a share of what all links over the end of a turn weigh
CONFIRMED = 0.5  # share of a turn's places that the other slabs must confirm before the turn counts as confirmed
COARSE = 2  # every so many rows, a turn is written; its columns lie as far apart as these rows
OVERVIEW = 8  # the same for the whole strip
EVERY = 4  # rows and rays of which one is written as turn numbers for the spiral fitter
SMALL = 0.1  # square centimetres; a turn of which less was found is not written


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

    def __init__(self, scroll: Scroll, heights: list, work: Work, judge: Judge, workers: int, say):
        self.scroll, self.heights, self.work, self.judge, self.workers, self.say = scroll, heights, work, judge, workers, say
        self.likeness = Likeness.load()
        self.full = self._read()
        self.middle_first = sorted(self.full, key=lambda k: abs(k - self.full[len(self.full) // 2]))
        self.seam = 0

    def _read(self) -> list[int]:
        """Reads every slab, the middle one first, and returns the numbers of those that hold sheets."""
        scroll, work, n = self.scroll, self.work, len(self.heights)
        far = float(work.get("reach", lambda: {"far": reach(scroll, np.concatenate(self.heights))})["far"])

        def light(lines):
            return work.get("brightness", lambda: {"light": brightness(scroll.scan, scroll.axis, lines)})["light"]

        def read(k):
            slab = Slab.read(scroll, self.heights[k], far, self.judge, self.likeness.names, light, self.workers)
            self.say(
                f"slab {k + 1} of {n}: " + (f"{len(slab.ring.lines.radius):,} lines in {slab.ring.patches:,} patches" if slab else "nothing there")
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
            turn = slab.count(self.seam, self.workers)
            self.say(f"slab {k + 1}: {turn.max() + 1} turns by its own evidence")
            return {"turn": turn.astype(np.int16), "codes": slab.codes(turn, self.seam)}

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
        return self.work.get(f"border_{k:02d}", lambda: dict(zip("abw", across_border(self.slab(k).ring, self.slab(k + 1).ring))))

    def together(self) -> dict:
        """The turns of every slab, counted again with what the others say; the innermost turn of all is 0."""

        def make():
            strip, turns, hints, low = self.compare(), {}, {}, 0
            for again in (False, True):
                for k in self.middle_first:
                    slab = self.slab(k)
                    if not again:
                        turn = self.alone(k)["turn"].astype(int)
                        start, hints[k] = slab.corrected(turn, strip[f"short_{k}"], strip[f"sure_{k}"], self.seam)
                    else:
                        start = turns[k]
                    outside = [hints[k]]
                    if k - 1 in turns:
                        v = self._border(k - 1)
                        outside.append((v["b"], turns[k - 1][v["a"]], LINK * v["w"]))
                    if k + 1 in turns:
                        v = self._border(k)
                        outside.append((v["a"], turns[k + 1][v["b"]], LINK * v["w"]))
                    turns[k] = slab.count_again(self.seam, start, outside)
                    low = min(low, int(turns[k][slab.pairs.inner].min()))
                self.say("all slabs counted " + ("a second time with the others" if again else "with the slabs next to them"))
            return {f"turn_{k}": (v - low).astype(np.int16) for k, v in turns.items()}

        if len(self.full) == 1:
            return {f"turn_{self.full[0]}": self.alone(self.full[0])["turn"]}
        return self.work.get("turns", make)

    def report(self, turns: dict) -> tuple[list[dict], np.ndarray]:
        """What each slab's count costs, and for every turn the share of its places where the other slabs confirm it (NaN: none to ask)."""
        slabs, codes, number = [], {}, 1 + max(int(v.max()) for v in turns.values())
        for k in self.full:
            slab, turn = self.slab(k), turns[f"turn_{k}"].astype(int)
            a, b, d, up, down, link = slab.wishes(self.seam)
            parted = float(up[link][(turn[b] - turn[a] != d)[link]].sum() / max(up[link].sum(), 1e-9))
            z = self.heights[k][[0, -1]] * self.scroll.pace
            slabs.append({"z": z.tolist(), "lines": len(slab.ring.lines.radius), "cost": cost(turn, a, b, d, up, down), "links_parted": parted})
            codes[k] = [evened(v) for v in slab.codes(turn, self.seam)]
        agree, seen = np.zeros(number), np.zeros(number)
        for k in self.full:
            others = [c for q in self.full if q != k for c in codes[q]]
            if others:
                shift, sure = compare(codes[k], others, self.likeness)
                met = np.any([np.isfinite(c[:, 0]) for c in codes[k]], 0)
                t = np.arange(len(met)) // PLACES
                agree += np.bincount(t, met & (shift == 0) & (sure >= SURE), number)[:number]
                seen += np.bincount(t, met, number)[:number]
        return slabs, np.where(seen > 0, agree / np.maximum(seen, 1), np.nan)

    def sheets(self, turns: dict) -> np.ndarray:
        """Radius of every turn at every row and ray in steps of 1 / `FINE` of a unit, 0 where nothing is kept; stays on disk."""
        first = np.r_[0, np.cumsum([len(z) for z in self.heights])]
        shape = (1 + max(int(v.max()) for v in turns.values()), int(first[-1]), RAYS)
        out = np.lib.format.open_memmap(self.work.path("sheets.npy"), "w+", np.uint16, shape)
        for k in self.full:
            ring, turn = self.slab(k).ring, turns[f"turn_{k}"].astype(np.int32)
            sheet, _ = clean_sheets(ring.lines, np.where(ring.patch >= 0, turn[ring.patch], -1), shape[0], self.seam)
            out[:, first[k] : first[k + 1]] = np.where(np.isfinite(sheet), np.round(sheet * FINE), 0)
            self.say(f"slab {k + 1}: sheets laid out")
        for row in first[1:-1]:
            near = slice(max(row - 8, 0), row + 8)
            part = as_radius(out[:, near])
            cut_jumps(part, self.seam)
            out[:, near] = np.where(np.isfinite(part), out[:, near], 0)
        return out


def as_radius(stored) -> np.ndarray:
    """Radii in units, NaN where nothing is kept."""
    return np.where(stored > 0, stored / np.float32(FINE), np.float32(np.nan))


def turn_points(radius, beside, heights, axis) -> np.ndarray:
    """Points of a turn, rows x rays x xyz. `beside`, the first ray of the turn that it goes on as, is one more column."""
    r = np.c_[radius, beside]
    angle, centre = np.arange(RAYS + 1) / RAYS * 2 * np.pi, axis.at(heights)
    x, y = centre[:, :1] + r * np.cos(angle), centre[:, 1:] + r * np.sin(angle)
    return np.dstack([x, y, np.where(np.isfinite(r), np.asarray(heights)[:, None], np.nan)])


def wide_enough(points) -> bool:
    """Whether any two points are neighbours in a row, without which there is no surface to write."""
    return bool(np.isfinite(np.diff(points[..., 0], axis=1)).any())


def write_roll(args, scroll: Scroll, heights, stored, seam: int, confirmed) -> list[dict]:
    """Writes every turn and the whole strip as surfaces and the turn numbers for the spiral fitter; returns a row for every turn.

    The strip runs from the outside of the roll on the left to its core on the right. Where the papyrus winds outwards, the
    scroll lay upside down in the scanner, and both sides are turned round.
    """
    turns, pace, um = len(stored), scroll.pace, UNIT / scroll.pace
    none, rows, strip = np.full((1, *stored.shape[1:]), np.nan, np.float32), [], []

    def surface(points, name, step, **more):
        write_surface(points * pace, os.path.join(args.out, name), step * pace, "detour-roll", args.map, scroll.finer, um, packed="zlib", **more)

    for t in reversed(range(turns)):
        near = np.concatenate([as_radius(stored[q : q + 1]) if 0 <= q < turns else none for q in (t - 1, t, t + 1)])
        points = turn_points(near[1], near[1 + seam][:, 0], heights, scroll.axis)[::-seam, ::-seam]
        if not wide_enough(points[::COARSE]):
            continue
        even = even_columns(points[::COARSE], COARSE * SPACE)
        area = surface_area(even) * (UNIT * 1e-4) ** 2
        if area < SMALL:
            continue
        surface(even, f"turns/t{t:03d}", COARSE * SPACE, turn=t)
        if wide_enough(points[::OVERVIEW]):
            strip.append(even_columns(points[::OVERVIEW], OVERVIEW * SPACE, crop=False).astype(np.float32))
        row = {"turn": t, "area_cm2": area, "covered": float(np.isfinite(near[1]).mean()), "radius_mm": float(np.nanmedian(near[1])) * UNIT / 1000}
        rows.append(row | {"confirmed": None if np.isnan(confirmed[t]) else float(confirmed[t])})
    if not rows:
        raise ValueError(f"No turn holds {SMALL} square centimetres of sheet.")
    surface(np.concatenate(strip, 1), "strip", OVERVIEW * SPACE)
    angle, few = np.arange(0, RAYS, EVERY) / RAYS * 2 * np.pi, as_radius(stored[:, ::EVERY, ::EVERY])
    write_windings(os.path.join(args.out, "windings"), few, heights[::EVERY], scroll.axis.at(heights[::EVERY]), angle, scale=pace, every=(1, 1))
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
    slabs = slab_heights(scroll, *(None if z is None else z / pace for z in (args.z0, args.z1)))
    heights = np.concatenate(slabs)
    ends = [float(heights[0] * pace), float(heights[-1] * pace)]
    say(f"z {ends[0]:.0f} to {ends[1]:.0f}: {len(slabs)} slab{'s' * (len(slabs) > 1)} of up to 19 mm")
    say(f"the map is read at {scroll.map.size * UNIT:.1f} µm, the scan at {scroll.scan.size * UNIT:.1f} µm")
    inputs = {"map": args.map, "scan": args.scan, "axis": web_address(args.axis) or os.path.abspath(args.axis)}
    inputs |= {"heights": ends, "voxel size": UNIT / pace, "judge": args.judge}
    work = Work(os.path.join(args.out, "work"), inputs)
    count = Count(scroll, slabs, work, Judge(args.judge), args.workers, say)
    if args.winds:
        count.seam = -1 if args.winds == "in" else 1
    else:
        count.find_winding()
    turns = count.together()
    report, confirmed = count.report(turns)
    stored = count.sheets(turns)
    rows = write_roll(args, scroll, heights, stored, count.seam, confirmed)
    say(f"{len(rows)} turns written")
    area = sum(r["area_cm2"] for r in rows)
    pieces = piece_shares((as_radius(stored[:, i]) for i in range(len(heights))), count.seam)
    sure = [r["area_cm2"] for r in rows if (r["confirmed"] or 0) >= CONFIRMED]
    out = inputs | {"winds": "in" if count.seam < 0 else "out", "turns": len(rows), "area_cm2": area}
    out |= {"area_cm2_on_confirmed_turns": sum(sure) if len(report) > 1 else None, "area_cm2_of_largest_piece": float(pieces[0] * area)}
    out |= {"slabs": report}
    with open(os.path.join(args.out, "roll.json"), "w") as f:
        json.dump(out, f, indent=2)
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="detour-roll", description="Count the turns of a scroll and write it as one numbered strip of papyrus.")
    p.add_argument("map", help="OME-Zarr surface prediction of the whole scroll: a folder, an https:// address or s3://bucket/key")
    p.add_argument("--scan", required=True, help="the CT scan that the prediction was made from")
    p.add_argument("--axis", required=True, help="umbilicus JSON with control_points, in voxels of the scan: a file or an address")
    p.add_argument("-o", "--out", required=True, help="folder for the strip; a run that was stopped goes on where it was")
    p.add_argument("--z0", type=float, help="lowest height, in voxels of the scan (default: where the axis begins)")
    p.add_argument("--z1", type=float, help="greatest height (default: where the axis ends)")
    p.add_argument("--voxel-um", type=float, help="voxel size of the scan in micrometres, if its name does not say it")
    p.add_argument("--winds", choices=("in", "out"), help="which way the papyrus winds from the x axis to the y axis (default: found)")
    p.add_argument("--judge", help="other weights for the judge than the ones that come with the package")
    p.add_argument("--workers", type=int, default=os.cpu_count() or 1, help="threads (default: one for every processor)")
    args = p.parse_args(argv)
    try:
        out = run(args)
    except (ValueError, OSError, KeyError, TypeError) as e:
        print(f"detour-roll: {e}", file=sys.stderr)
        return 1
    sure = out["area_cm2_on_confirmed_turns"]
    print(f"{args.out}: {out['turns']} turns, {out['area_cm2']:.0f} cm2 of papyrus in one numbered strip", end="")
    print("" if sure is None else f", {sure:.0f} cm2 of it on turns that the other heights confirm", end="")
    print(f". Largest piece without a gap: {out['area_cm2_of_largest_piece']:.0f} cm2")
    return 0


if __name__ == "__main__":
    sys.exit(main())
