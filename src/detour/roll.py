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
import zlib

import imagecodecs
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
from .catalog import FLAGS, fibre_map, map_and_scan, winding_flags
from .cut import draw_cut
from .doubts import (
    adrift,
    end_turns,
    kept_numbers,
    odds_in_words,
    torn_apart,
    torn_in_words,
)
from .fibres import Fibres, tied
from .heights import at_odds, in_heights
from .lines import UNIT, across_border, expected
from .mend import in_words, mended
from .rays import KNOT, RAYS, Rays, draw_rays, straight_rays
from .sense import catalog_sense, runs_down, sense
from .sheets import (
    FILLED,
    Course,
    as_radius,
    clean_sheets,
    cut_jumps,
    piece_shares,
    sheet_lines,
)
from .slabs import (
    FINE,
    LINK,
    SCALE,
    SPACE,
    Scroll,
    Slab,
    open_scroll,
    reach,
    scroll_options,
    slab_heights,
)
from .spiral import fit_level, numbered_points, write_fit_inputs, write_numbers
from .tifxyz import even_columns, frame, smoothed, surface_area, write_surface
from .turns import Wishes, cost
from .umbilicus import find_axis
from .volume import web_address
from .windings import write_windings

CONFIRMED = 0.5  # share of a turn's places in one slab that the other slabs must confirm before it counts as confirmed there
AROUND = 4  # points of a surface on each side of one, 0.3 mm, by which that one is smoothed; more would even out waves that the papyrus has
MOST = 2.0  # units, 19 µm, by which smoothing moves a point at most
OVERVIEW = 8  # every so many rows, the whole strip is written; its columns lie as far apart as these rows
EVERY = 4  # rows and rays of which one is written as turn numbers for the spiral fitter
SMALL = 0.1  # square centimetres; a turn of which less was found is not written
AGAIN = 300  # seconds after which a long count says again how far it is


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

    def put(self, name: str, **arrays):
        """Keeps arrays under this name. The file appears once it is complete."""
        path = self.path(f"{name}.npz")
        with open(path + ".part", "wb") as f:
            np.savez(f, **arrays)
        os.replace(path + ".part", path)

    def keep(self, name: str, make) -> str:
        """The file that holds the arrays of this name, which `make` returns where there is none yet."""
        path = self.path(f"{name}.npz")
        if not os.path.exists(path):
            self.put(name, **make())
        return path

    def get(self, name: str, make=None) -> dict:
        """The arrays of this name, made if there are none yet."""
        with np.load(self.keep(name, make)) as f:
            return {k: f[k] for k in f.files}

    def begun(self, name: str) -> tuple | None:
        """How far a long count was when it was stopped, if it has kept that under this name: its numbers and what its wishes carried."""
        if not os.path.exists(self.path(f"{name}.npz")):
            return None
        kept = self.get(name)
        return kept["turn"], kept["flow"]

    def drop(self, name: str):
        """Deletes what was kept under this name, if there is anything."""
        if os.path.exists(self.path(f"{name}.npz")):
            os.remove(self.path(f"{name}.npz"))


def _mark(turns: dict) -> int:
    """A number that changes with any of the turns of a count."""
    return zlib.crc32(np.concatenate([turns[name] for name in sorted(turns, key=lambda name: int(name[5:]))]))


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
        slab = Slab.of(self.work.get(f"slab_{k:02d}"))

        def follow():
            a, b, passed, weight = tied(self.scroll.fibres, self.rays, slab.ring, self.workers)
            self.say(f"slab {k + 1}: papyrus fibres tie {len(a):,} pairs of patches together")
            return {"a": a, "b": b, "passed": passed.astype(np.int8), "weight": weight.astype(np.float32)}

        if self.scroll.fibres:
            slab.fibres = tuple(self.work.get(f"fibres_{k:02d}", follow)[name] for name in ("a", "b", "passed", "weight"))
        return slab

    def find_winding(self, given: str | None = None) -> dict:
        """Sets `seam`: the turn that follows on turn t over the end of the last ray is t + `seam`. Returns how it is known.

        What the user says goes first and what the team's catalog says of the scan next, since the official fitter refuses any
        other direction. For a scan that the catalog does not know, the sheets that can be followed once round decide. The direction
        then tells which end of the scroll is up, where the catalog leaves that open.
        """

        def look():
            flags = winding_flags(self.scroll.scan.volume.path)
            said = np.array([flags.get(name, -1) for name in FLAGS], int)  # -1 is what it leaves open
            return {"flags": said, "seen": np.sum([self.slab(k).winding() for k in self.full], 0)}

        known = self.work.get("winding", look)
        flags = {name: bool(flag) for name, flag in zip(FLAGS, known["flags"].tolist()) if flag >= 0}
        back, on, every = known["seen"].tolist()
        (found, share), told = sense(back, on, every), catalog_sense(flags)
        self.seam = {"in": -1, "out": 1}.get(given) or told or found
        if not self.seam:
            raise ValueError(
                "Too few sheets can be followed once round to see which way the papyrus winds, and the team's catalog does not say. "
                "Look at a cross-section and give --winds in or --winds out, or take more of the height."
            )
        ways, source = {-1: "inwards", 1: "outwards"}, "user" if given else "catalog" if told else "sheets"
        followed = f"{share:.0%} of the sheets that can be followed once round"
        said = {"user": "you say so", "catalog": "the team's catalog says so", "sheets": f"seen on {followed}"}[source]
        self.say(f"the papyrus winds {ways[self.seam]} as the angle grows: {said}")
        if found == -self.seam:
            self.say(f"WARNING: {followed} wind {ways[found]}")
        elif source != "sheets":
            self.say(f"{followed} wind so" if found else "too few sheets can be followed once round here to check that")
        if told == -self.seam:
            self.say(f"WARNING: the team's catalog says that it winds {ways[told]}")
        before = int(self.work.get("seam", lambda: {"seam": np.array(self.seam)})["seam"])
        if before != self.seam:
            raise ValueError(
                f"{self.work.folder} holds a count of papyrus that winds {ways[before]}. Choose another output folder, "
                "or delete seam.npz, alone_*.npz, strip.npz, begun*.npz and turns.npz there; what was read can stay."
            )
        top, left_handed = FLAGS
        if not told and left_handed in flags:
            flags = {top: runs_down(self.seam, flags[left_handed]), left_handed: flags[left_handed]}
            ends = ("top", "bottom") if flags[top] else ("bottom", "top")
            self.say("so z runs from the {} of the scroll to its {}, which the team's catalog leaves open".format(*ends))
        elif told != self.seam:
            flags = {}
        out = {"winds": "in" if self.seam < 0 else "out", "winds_from": source, "followed_once_round": (back + on) / max(every, 1)}
        out |= {top: flags.get(top), "top_from": None if not flags else "catalog" if told else "winds"}
        return out | {"flags": flags}

    def _watch(self, what: str, name: str):
        """For a long count to call: every few minutes it says how far the count is, and keeps that under `name`."""
        last = time.monotonic()

        def watch(turn, flow, left):
            nonlocal last
            if time.monotonic() - last >= AGAIN:
                self.work.put(name, turn=turn, flow=flow)
                self.say(f"{what}: {left:.1%} of the disagreement left")
                last = time.monotonic()

        return watch

    def alone(self, k: int) -> dict:
        """The turns of one slab by its own evidence, and what the strip looks like then."""
        name = f"begun_{k:02d}"

        def make():
            slab, begun = self.slab(k), self.work.begun(name)
            if begun:
                self.say(f"slab {k + 1}: going on where its count was stopped")
            turn, flow = slab.count(self.seam, self.workers, self._watch(f"slab {k + 1}", name), begun)
            self.say(f"slab {k + 1}: {turn.max() + 1} turns by its own evidence")
            return {"turn": turn.astype(np.int16), "flow": flow, "codes": slab.codes(turn, self.seam)}

        found = self.work.get(f"alone_{k:02d}", make)
        self.work.drop(name)
        return found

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

    def _go_on(self, wishes: Wishes, start: np.ndarray) -> np.ndarray:
        """The cheapest turns for all patches, counted from a first guess or from where a run was stopped in the middle of this."""
        begun, flow = self.work.begun("begun"), None
        if begun and [len(v) for v in begun] == [len(start), len(wishes)]:
            start, flow = begun
            self.say("going on where this count was stopped")
        turn = wishes.number(len(start), start, flow, self._watch("all slabs", "begun"))
        self.work.drop("begun")
        return turn

    def together(self) -> dict:
        """The turns of all slabs in one count: by the evidence of each, the links over their borders and what the others say.

        The innermost turn of all is 0. Counted one after the other instead, a crushed slab would drag its neighbours along.
        """

        def make():
            strip, borders = self.compare(), {k: self._border(k) for k in self.full if k + 1 in self.full}
            wishes, start = Wishes(SCALE), [np.zeros(1, int)]  # piece 0 stands for turn 0 of the strip
            piece, inner = {}, []  # the piece that every patch of a slab is, -1 for those that hold no line

            def gather(k):
                """In a function, so that the slab is let go of before the next one is read."""
                slab, own = self.slab(k), self.alone(k)
                turn, (patch, hint, weight) = slab.corrected(own["turn"].astype(int), strip[f"short_{k}"], strip[f"sure_{k}"], self.seam)
                held = slab.sizes() > 0
                at = piece[k] = np.where(held, np.cumsum(held) - 1 + sum(map(len, start)), -1)
                a, b, d, up, down, _ = slab.wishes(self.seam)
                wishes.add(at[a], at[b], d, up, down, own["flow"])
                wishes.add(np.zeros(len(patch), int), at[patch], hint, weight, weight)
                if k - 1 in piece:
                    v = borders[k - 1]
                    wishes.add(piece[k - 1][v["a"]], at[v["b"]], np.zeros(len(v["w"]), int), LINK * v["w"], LINK * v["w"])
                inner.append(at[np.unique(slab.pairs.inner)])
                start.append(turn[held])

            for k in self.full:
                gather(k)
            start = np.concatenate(start)
            self.say(f"counting all slabs together: {len(start) - 1:,} patches")
            turn = self._go_on(wishes, start)
            turn -= turn[np.concatenate(inner)].min()
            return {f"turn_{k}": np.where(at < 0, 0, turn[at]).astype(np.int16) for k, at in piece.items()}

        if len(self.full) == 1:
            return {f"turn_{self.full[0]}": self.alone(self.full[0])["turn"]}
        return self.work.get("turns", make)

    def mended(self, turns: dict) -> tuple[dict, dict | None]:
        """The turns put right where all other heights show another one and the sheets agree, and what was changed, see `mend.py`.

        None for the latter where there is only one slab, which holds too few heights to compare.
        """
        if len(self.full) == 1:
            return turns, None
        of = _mark(turns)

        def make():
            borders = {k: tuple(self._border(k)[name] for name in "abw") for k in self.full if k + 1 in self.full}
            start, flows = {k: turns[f"turn_{k}"].astype(int) for k in self.full}, {k: self.alone(k)["flow"] for k in self.full}
            new, about = mended(self.slab, start, flows, borders, self.seam, threads=self.workers, say=self.say)
            for area in about["patches"]:
                area["z"] = [round(z * self.scroll.pace) for z in area["z"]]
            return {"of": of, "about": json.dumps(about)} | {f"turn_{k}": turn.astype(np.int16) for k, turn in new.items()}

        found = self.work.get("mended", make)
        if found["of"] != of:
            self.work.drop("mended")
            found = self.work.get("mended", make)
        return {name: found[name] for name in turns}, json.loads(str(found["about"]))

    def report(self, turns: dict) -> tuple[list[dict], np.ndarray, dict]:
        """What each slab's count costs and how much of it is confirmed, the confirmed share of every turn's places in each slab, slabs x turns,
        and where the heights are at odds over a turn's number.

        The other slabs are asked twice, by the turns they have now and by what each shows on its own evidence alone, see
        `barcode.confirmed`. The share is NaN where nothing is seen or there is no other slab to ask.
        """
        slabs, codes, alone, parts, number = [], [], [], [], 1 + max(int(v.max()) for v in turns.values())
        for k in self.full:
            slab, turn, own = self.slab(k), turns[f"turn_{k}"].astype(int), self.alone(k)
            a, b, d, up, down, link = slab.wishes(self.seam)
            parted = float(up[link][(turn[b] - turn[a] != d)[link]].sum() / max(up[link].sum(), 1e-9))
            z = self.heights[k][[0, -1]] * self.scroll.pace
            about = {"z": z.tolist(), "lines": len(slab.ring.lines.radius), "cost": cost(turn, a, b, d, up, down)}
            if slab.fibres:
                a, b, passed, weight = slab.fibres
                about["fibres_parted"] = float(weight[turn[b] - turn[a] != self.seam * passed].sum() / max(weight.sum(), 1e-9))
            slabs.append(about | {"links_parted": parted, "confirmed": None})
            codes.append([evened(v) for v in slab.codes(turn, self.seam)])
            parts += in_heights(np.stack(codes[-1]), self.heights[k] * self.scroll.pace)
            by, which = np.unique(turn - own["turn"], return_inverse=True)
            alone.append([evened(v) for v in renumbered(own["codes"], int(by[np.bincount(which, slab.sizes()).argmax()]))])
        shares = np.full((len(self.heights), number), np.nan)
        for k, about, code, known in zip(self.full, slabs, codes, confirmed(codes, alone, self.likeness)) if len(self.full) > 1 else ():
            met = np.any([np.isfinite(c[:, 0]) for c in code], 0)
            about["confirmed"] = float((met & known).sum() / max(met.sum(), 1))
            t = np.arange(len(met)) // PLACES
            seen, agree = (np.bincount(t, v, number)[:number] for v in (met, met & known))
            shares[k] = np.where(seen > 0, agree / np.maximum(seen, 1), np.nan)
        return slabs, shares, {"heights_compared": len(parts), "at_odds": at_odds(parts)}

    def sheets(self, turns: dict) -> np.ndarray:
        """Radius of every turn at every row and ray in steps of 1 / `FINE` of a unit, 0 where nothing is kept; stays on disk.

        A point that was filled in rather than seen has `FILLED` added to it. A run that was stopped goes on after the last slab that
        was laid out, as long as the turns are the same.
        """
        first = np.r_[0, np.cumsum([len(z) for z in self.heights])]
        shape = (1 + max(int(v.max()) for v in turns.values()), int(first[-1]), RAYS)
        path, of, done = self.work.path("sheets.npy"), _mark(turns), 0
        if os.path.exists(path):
            laid = self.work.get("laid", lambda: {"of": of, "steps": 0})
            done = int(laid["steps"]) if laid["of"] == of else 0
        self.work.put("laid", of=of, steps=done)
        out = np.lib.format.open_memmap(path, "r+" if done else "w+", np.uint16, shape)

        def lay_out(k):
            ring, turn = self.slab(k).ring, turns[f"turn_{k}"].astype(np.int32)
            turn = np.where(ring.patch >= 0, turn[ring.patch], -1)
            sheet, seen = clean_sheets(ring.lines, turn, expected(ring.lines, self.rays), shape[0], self.seam)
            kept, part = np.isfinite(sheet), out[:, first[k] : first[k + 1]]
            part[:] = np.where(kept, np.round(sheet * FINE), 0)
            part[kept & ~seen] += FILLED
            self.say(f"slab {k + 1}: sheets laid out")

        def cut_border(row):
            near = slice(max(row - 8, 0), row + 8)
            part = as_radius(out[:, near])
            lines, turn = sheet_lines(part, np.concatenate(self.heights)[near])
            cut_jumps(part, Course.of(lines, turn, expected(lines, self.rays), shape[0], self.seam), self.seam)
            out[:, near] = np.where(np.isfinite(part), out[:, near], 0)

        steps = [(lay_out, k) for k in self.full] + [(cut_border, row) for row in first[1:-1]]
        for n, (step, at) in enumerate(steps[done:], done + 1):
            step(at)
            out.flush()
            self.work.put("laid", of=of, steps=n)
        return out


def turn_points(radius, heights, rays: Rays) -> np.ndarray:
    """Points of a turn, rows x rays x xyz. The last column of `radius` is the first ray once more, for the turn that it goes on as."""
    z = np.asarray(heights, float)[:, None]
    points = rays.place(z, np.arange(RAYS + 1) % RAYS, radius)
    return np.dstack([points[..., ::-1], np.where(np.isfinite(radius), z, np.nan)])


def wide_enough(points) -> bool:
    """Whether any two points are neighbours in a row, without which there is no surface to write."""
    return bool(np.isfinite(np.diff(points[..., 0], axis=1)).any())


def write_roll(args, scroll: Scroll, rays: Rays, slabs: list, stored, seam: int, shares, flags: dict | None = None) -> list[dict]:
    """Writes every turn and the whole strip as surfaces and the turn numbers for the spiral fitter; returns a row for every turn.

    `slabs` holds the heights of each slab, and `shares` how much of each turn is confirmed there. A turn's confirmed area is
    the part of it in slabs where at least `CONFIRMED` of its places are, and None where there was no other slab to ask. `flags`
    are what the team's catalog says of the scan's direction, for the fitter.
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
        even[..., :3] = smoothed(even[..., :3], AROUND, MOST)
        size = surface_area(even[..., :3], 2)
        area = size * (UNIT * 1e-4) ** 2
        if area < SMALL:
            continue
        surface(even, f"turns/t{t:03d}", SPACE, turn=t, area=size * pace**2)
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
    write_numbers(os.path.join(args.out, "abs_winding.json"), numbered, frame(args.map, scroll.finer))
    seen, rows_kept = as_radius(stored[:, ::EVERY], only_seen=True), heights[::EVERY]
    write_windings(os.path.join(args.out, "windings"), seen, rows_kept, rays, scale=pace / 2 ** fit_level(pace), every=(1, EVERY))
    write_fit_inputs(args.out, scroll, args.map, seam, as_radius(stored[:, ::EVERY, ::EVERY]), rows_kept, rays, np.arange(0, RAYS, EVERY), flags)
    with open(os.path.join(args.out, "turns.csv"), "w", newline="") as f:
        table = csv.DictWriter(f, list(rows[0]))
        table.writeheader()
        table.writerows({k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()} for r in reversed(rows))
    return rows


def write_cuts(folder: str, scroll: Scroll, rays: Rays, slabs: list, stored, seam: int):
    """Draws the turns on the scan at the middle height of every slab, of the heights where there is any sheet."""
    os.makedirs(folder, exist_ok=True)
    begin = 0
    for heights in slabs:
        rows = np.flatnonzero(stored[:, begin : begin + len(heights)].any((0, 2)))
        if len(rows):
            row = rows[len(rows) // 2]
            turns = stored[:, begin + row]
            turns = np.c_[turns, np.pad(turns[:, 0], 1)[1 + seam :][: len(turns)]]  # past the last ray a turn goes on as the next one
            picture = draw_cut(scroll.scan, turn_points(as_radius(turns), np.full(len(turns), heights[row]), rays), turns >= FILLED)
            with open(os.path.join(folder, f"z{heights[row] * scroll.pace:05.0f}.jpg"), "wb") as f:
                f.write(imagecodecs.jpeg_encode(picture, 85, subsampling="444"))  # thin lines keep their colours
        begin += len(heights)


def run(args) -> dict:
    begin = time.monotonic()

    def say(text):
        print(f"{time.monotonic() - begin:6.0f} s  {text}", file=sys.stderr, flush=True)

    if args.workers < 1:
        raise ValueError("--workers must be at least 1.")
    if args.mm is not None and (args.z0, args.z1) != (None, None):
        raise ValueError("Give the heights either with --mm or with --z0 and --z1.")
    args.map, args.scan = map_and_scan(args.map, args.scan)
    say(f"the map is {args.map}")
    say(f"the scan is {args.scan}")
    scroll = open_scroll(args.map, args.scan, args.axis, args.voxel_um)
    pace = scroll.pace
    if args.fibres or args.fibre_map:
        args.fibre_map = args.fibre_map or fibre_map(args.scan)
        if not args.fibre_map:
            raise ValueError(
                "The scroll team's catalog has no map of papyrus fibres for this scan. Leave --fibres out, or give a map with --fibre-map."
            )
        scroll.fibres = Fibres.open(args.fibre_map, scroll.scan.volume, pace)
        say(f"the map of papyrus fibres is {args.fibre_map}")
    low, high = (None if z is None else z / pace for z in (args.z0, args.z1))
    if scroll.axis is None:
        scroll.axis = find_axis(scroll.map, low or 0.0, np.inf if high is None else high, args.workers)
        say(f"axis found from z {scroll.axis.z[0] * pace:.0f} to {scroll.axis.z[-1] * pace:.0f}")
    if args.mm is not None:
        ends = scroll.axis.z[[0, -1]]
        low, high = np.clip(ends.mean() + args.mm / UNIT * np.array([-500, 500]), *ends)
    slabs = slab_heights(scroll, low, high)
    heights = np.concatenate(slabs)
    ends = [float(heights[0] * pace), float(heights[-1] * pace)]
    say(f"z {ends[0]:.0f} to {ends[1]:.0f}: {len(slabs)} slab{'s' * (len(slabs) > 1)} of up to 19 mm")
    say(f"the map is read at {scroll.map.size * UNIT:.1f} µm, the scan at {scroll.scan.size * UNIT:.1f} µm")
    inputs = {"map": args.map, "scan": args.scan, "axis": (web_address(args.axis) or os.path.abspath(args.axis)) if args.axis else "found"}
    inputs |= {"heights": ends, "voxel size": UNIT / pace, "judge": args.judge, "straight rays": args.straight}
    if scroll.fibres:
        inputs["map of fibres"] = web_address(args.fibre_map) or os.path.abspath(args.fibre_map)
    work = Work(os.path.join(args.out, "work"), inputs)
    count = Count(scroll, slabs, work, Judge(args.judge), args.straight, args.workers, say)
    winding = count.find_winding(args.winds)
    turns, changed = count.together(), None
    if not args.no_mend:
        turns, changed = count.mended(turns)
    report, shares, odds = count.report(turns)
    stored = count.sheets(turns)
    kept, begins = kept_numbers(stored, heights, count.rays, args.workers), np.cumsum([0, *map(len, slabs)])
    for k, about in zip(count.full, report):
        rows = slice(begins[k], begins[k + 1])
        about["innermost_turn"], about["outermost_turn"] = end_turns(stored[:, rows])
        about["keep_their_number"] = float(np.nanmedian(kept[rows])) if np.isfinite(kept[rows]).any() else None
    rows = write_roll(args, scroll, count.rays, slabs, stored, count.seam, shares, winding.pop("flags"))
    write_cuts(os.path.join(args.out, "cuts"), scroll, count.rays, slabs, stored, count.seam)
    say(f"{len(rows)} turns written")
    area, filled = (sum(r[k] for r in rows) for k in ("area_cm2", "filled_cm2"))
    pieces = piece_shares((as_radius(stored[:, i]) for i in range(len(heights))), count.seam)
    out = inputs | winding | {"turns": len(rows), "area_cm2": area}
    sure = None if rows[0]["confirmed_cm2"] is None else sum(r["confirmed_cm2"] for r in rows)
    out |= {"area_cm2_filled": filled, "area_cm2_confirmed": sure, "area_cm2_of_largest_piece": float(pieces[0] * area)}
    out |= {"torn_apart": [[low * pace, high * pace] for low, high in torn_apart(kept, heights)]} | odds
    if changed:  # outside the outermost turn, which is written first, there are only scraps
        changed["patches"] = [area for area in changed["patches"] if area["turns"][0] <= rows[0]["turn"]]
    out |= {"mended": changed, "slabs": report}
    with open(os.path.join(args.out, "roll.json"), "w") as f:
        json.dump(out, f, indent=2)
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="detour-roll", description="Count the turns of a scroll and write it as one numbered strip of papyrus.")
    scroll_options(p)
    p.add_argument("--axis", help="umbilicus JSON with control_points, in voxels of the scan: a file or an address (default: found)")
    p.add_argument("-o", "--out", required=True, help="folder for the strip; a run that was stopped goes on where it was")
    p.add_argument("--z0", type=float, help="lowest height, in voxels of the scan (default: where the axis begins)")
    p.add_argument("--z1", type=float, help="greatest height (default: where the axis ends)")
    p.add_argument("--mm", type=float, help="count only so many millimetres of the height, in the middle of the roll")
    p.add_argument("--voxel-um", type=float, help="voxel size of the scan in micrometres, if its name does not say it")
    p.add_argument("--winds", choices=("in", "out"), help="which way the papyrus winds from the x axis to the y axis (default: found)")
    p.add_argument("--fibres", action="store_true", help="follow the papyrus fibres too, in the scroll team's map of them for this scan")
    p.add_argument("--fibre-map", metavar="MAP", help="the same with another map of the fibres: a .lasagna.json file or its address")
    p.add_argument("--no-mend", action="store_true", help="leave the count as it is where the heights are at odds, and only say so")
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
    for text in [*in_words(out["mended"]), *adrift(out["slabs"]), *torn_in_words(out["torn_apart"]), *odds_in_words(out["at_odds"])]:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
