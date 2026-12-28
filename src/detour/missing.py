"""The papyrus of a numbered scroll that lies on none of the pieces that were traced so far, cut out of its turns as surfaces.

A piece covers the turn that it really lies on, also where it has slid there from another, and only what no piece covers is missing.
The surfaces are laid flat, so `detour-read` and the ink models see what is written on them in its own shape and size.
"""

import csv
import glob
import json
import os

import numpy as np
import tifffile
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from .flat import laid_flat
from .numbered import surface
from .tifxyz import surface_area, write_surface

EVERY = 4  # rows and columns of a turn of which one is asked whether a piece lies there: 0.3 mm apart
CLOSE = 500.0  # micrometres: strips narrower than twice this do not count, neither missing ones between two pieces nor covered ones
OVERLAP = 2000.0  # micrometres by which a surface reaches onto the pieces beside it, so that letters at their edge are whole
SMALL = 0.1  # square centimetres of the smallest part that is worth a surface, and of the least that a piece covers of a turn to be named
TOUCH = 0.05  # turns: two parts on turns that follow on each other are one gap where they come this close
GAPS, BESIDE = 5, 4  # how many gaps the command tells of, the largest first, and how many pieces beside each


def within(there, near: float, step: float) -> np.ndarray:
    """The places of a grid that lie at most `near` from one that is `there`; `step` is the distance from one place to the next."""
    return ndi.distance_transform_edt(~there, sampling=step) <= near if there.any() else np.zeros(there.shape, bool)


def beside(there, step: float) -> np.ndarray:
    """The places of a grid that are not `there`, less those in strips narrower than twice `CLOSE`."""
    return within(~within(there, CLOSE, step), CLOSE, step)


def not_covered(points, step: float, traced) -> tuple[np.ndarray, np.ndarray]:
    """The part of a turn on which no piece lies, as a mask of its grid, and which of the traced points lie on the rest of it.

    `points` is the grid, NaN where there is no papyrus, `step` the micrometres from one point to the next, and `traced` holds the
    points of the pieces to which this turn is the nearest.
    """
    seen = np.isfinite(points[..., 0])
    if not len(traced):
        return seen, np.zeros(0, bool)
    spot = np.flatnonzero(seen)[cKDTree(points[seen]).query(traced)[1]]
    covered = ~seen
    covered.flat[spot] = True
    part = seen & ~beside(beside(covered, step), step)
    label, many = ndi.label(part, np.ones((3, 3)))
    part &= (np.bincount(label.ravel(), minlength=many + 1) * (step * 1e-4) ** 2 >= SMALL)[label]
    lies = ~part.flat[spot]
    return part if lies.any() else seen, lies


def write_part(points, filled, part, step: float, meta: dict, folder: str, um: float, **more) -> None:
    """Writes the `part` of a turn, a mask of every `EVERY`-th row and column, and a strip of the turn all round it, laid flat."""
    kept = within(part, OVERLAP, step * EVERY)
    row, column = (np.minimum((np.arange(n) + EVERY // 2) // EVERY, m - 1) for n, m in zip(points.shape, part.shape))
    points = np.where(kept[np.ix_(row, column)][..., None], points, np.nan)
    crop = tuple(np.s_[at.min() : at.max() + 1] for at in np.nonzero(np.isfinite(points[..., 0])))
    points, filled, net = laid_flat(points[crop], None if filled is None else filled[crop], step / um)
    write_surface(
        points,
        folder,
        step / um,
        "detour-where",
        meta["target_volume"],
        1.0,
        um,
        surface_area(points, 2),
        packed="zlib",
        filled=filled,
        turn=meta["turn"],
        true_to_size=round(net.true(), 4),
        **{k: meta[k] for k in ("coordinates",) if k in meta},  # the same scan and scale as the whole turn
        **more,
    )


def write_missing(roll: str, pieces: list, turns, um: float, out: str) -> list[dict]:
    """Writes the part of every turn in the folder `roll` that none of `pieces` covers, and a table with a row for every turn, which it returns.

    `turns` are the same turns, on which `where.find` found the pieces, and `um` is the size of a voxel. A turn that no piece touches
    gets no surface of its own, since the roll holds it already. The pieces of a row are those on the rest of the turn, the one that
    covers most of it first.
    """
    on = [np.isfinite(piece.turn) for piece in pieces]
    points, turn = (np.concatenate([getattr(piece, name)[k] for piece, k in zip(pieces, on)]) for name in ("points", "turn"))
    whose = np.repeat(np.arange(len(pieces)), [k.sum() for k in on])
    each = np.array([piece.area_cm2 / np.isfinite(piece.points[..., 0]).sum() for piece in pieces])  # what one of its points stands for
    rows = []
    for path in sorted(glob.glob(os.path.join(glob.escape(roll), "turns", "t[0-9]*"))):
        with open(os.path.join(path, "meta.json")) as f:
            meta = json.load(f)
        whole, here, marks = surface(path), turn == meta["turn"], os.path.join(path, "filled.tif")
        filled, step = tifffile.imread(marks) > 0 if os.path.exists(marks) else None, um / meta["scale"][0]
        thin = whole[::EVERY, ::EVERY]
        part, lies = not_covered(thin, step * EVERY, points[here])
        area = surface_area(whole, 2) * (um * 1e-4) ** 2
        one = area / np.isfinite(thin[..., 0]).sum()  # what one place of the mask stands for
        row = {"turn": meta["turn"], "area_cm2": area, "missing_cm2": part.sum() * one}
        row |= dict.fromkeys(("filled_cm2", "from_turn", "to_turn", "from_z", "to_z", "surface"))
        covers = np.bincount(whose[here][lies], minlength=len(pieces)) * each
        named = max(int((covers >= SMALL).sum()), int(lies.any()))
        row["pieces"] = [pieces[k].name for k in np.argsort(-covers, kind="stable")[:named]]
        rows.append(row)
        if part.any():
            place, z = turns.place(whole, meta["turn"])[::EVERY, ::EVERY][part], thin[..., 2][part]
            row |= {"from_turn": place.min(), "to_turn": place.max(), "from_z": z.min(), "to_z": z.max(), "surface": path}
            row["filled_cm2"] = None if filled is None else filled[::EVERY, ::EVERY][part].sum() * one
            if row["pieces"]:
                row["surface"] = os.path.join(out, "missing", os.path.basename(path))
                write_part(whole, filled, part, step, meta, row["surface"], um, missing_cm2=row["missing_cm2"])
    with open(os.path.join(out, "missing.csv"), "w", newline="") as f:
        table = csv.DictWriter(f, list(rows[0]))
        table.writeheader()
        for row in rows:
            table.writerow({k: round(float(v), 3) if isinstance(v, float) else v for k, v in row.items()} | {"pieces": ";".join(row["pieces"])})
    return rows


def spans(numbers: list[int]) -> str:
    """Whole numbers in order, those that follow on each other joined: "1 to 4, 7"."""
    ends = [k for k, n in enumerate(numbers) if n + 1 not in numbers]
    parts = zip([0, *(k + 1 for k in ends)], ends)
    return ", ".join(f"{numbers[a]} to {numbers[b]}" if b > a else f"{numbers[a]}" for a, b in parts)


def gaps(rows: list[dict]) -> list[list[dict]]:
    """The rows of the turns that some piece covers only in part, those joined whose missing parts go on from turn to turn, the largest gap first."""
    found = []
    for row in rows:
        if row["pieces"] and row["surface"]:
            last = found[-1][-1] if found else None
            if last and row["turn"] == last["turn"] + 1 and row["from_turn"] <= last["to_turn"] + TOUCH:
                found[-1].append(row)
            else:
                found.append([row])
    return sorted(found, key=lambda gap: -sum(row["missing_cm2"] for row in gap))


def missing_in_words(rows: list[dict]) -> str:
    """The table as lines to read."""
    whole, bare = (sum(row[k] for row in rows) for k in ("area_cm2", "missing_cm2"))
    if not bare:
        return f"Nothing is missing: these pieces cover all {whole:.1f} cm2 of the numbered turns."
    said = [f"Missing: {bare:.1f} of {whole:.1f} cm2 lie on none of these pieces"]
    untouched, open_ = [row["turn"] for row in rows if not row["pieces"]], gaps(rows)
    if untouched:
        said.append(f"none lies on turn{'s' * (len(untouched) > 1)} {spans(untouched)}")
    for gap in open_[:GAPS]:
        names = list(dict.fromkeys(name for row in sorted(gap, key=lambda row: -row["missing_cm2"]) for name in row["pieces"]))
        said.append(f"turn {gap[0]['from_turn']:.2f} to {gap[-1]['to_turn']:.2f}: {sum(row['missing_cm2'] for row in gap):.1f} cm2")
        said[-1] += f", beside {', '.join(names[:BESIDE])}" + f" and {len(names) - BESIDE} more" * (len(names) > BESIDE)
    if len(open_) > GAPS:
        said.append(f"{len(open_) - GAPS} smaller gap{'s' * (len(open_) > GAPS + 1)}")
    return "\n    ".join(said)
