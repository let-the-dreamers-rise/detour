"""The `detour-where` command: says on which turns of a numbered scroll any piece of it lies, whoever traced it.

A piece that stays on its sheet comes one turn further each time it has gone round the roll. So the place of a point along the
papyrus, as the numbered turns give it, less the way that the piece has gone to get there, is the same all over the piece. Where
it changes by whole turns the two have parted: the piece has slid onto another sheet, or the count has.
"""

import argparse
import csv
import glob
import json
import os
import re
import sys
from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import breadth_first_order, minimum_spanning_tree

from .axis import load_axis
from .catalog import published
from .missing import missing_in_words, write_missing
from .numbered import Turns, common_turn, from_axis, read, surface
from .spiral import fitted_turn, write_numbers
from .tifxyz import surface_area
from .volume import web_address

APART = 250.0  # micrometres from one point of a piece that is looked up to the next
MARGIN = 1000.0  # micrometres above and below the pieces in which the turns are read
EVERY = 2  # rows and columns of the turns of which one is used: 0.15 mm apart, the turns are still true to a few micrometres
PARTS, TALL = 64, 1000.0  # two pieces are the same papyrus where both have points in one cell, a 64th of a turn wide and this many micrometres high
ALIKE = 0.2  # share of a piece that has to be the same papyrus as another before the command says so. Pieces that only touch share less
MARKS, HIGH = 8, 2400.0  # one numbered point for the fitter in every eighth of a turn, and in so many micrometres of height
SAFE = 3  # points of a piece between a numbered one and the next edge or slide, that one included, if the piece is that wide
BEGIN = 0.02  # turns: so close to where the fitter begins a turn, a small shift would change the number


@dataclass
class Piece:
    """A surface that somebody traced, at points `APART` from each other in the scan's voxels, and where it lies."""

    name: str
    points: np.ndarray  # rows x columns x xyz, NaN where there is none
    area_cm2: float
    beyond: float = 1.0  # share of it at heights that were not numbered
    place: np.ndarray | None = None  # rows x columns: how far out along the papyrus, if the piece stays on the sheet that most of it is on
    met: np.ndarray | None = None  # the same by the turn that is nearest to every point, NaN where none is near
    turn: np.ndarray | None = None  # the number of that turn
    off: np.ndarray | None = None  # by how many turns the two differ


def gone_round(points, angle) -> np.ndarray:
    """How far round the roll every point of a grid lies from the first, in turns, whichever way the grid lies on the sheet.

    `angle` says so only up to whole turns. The points are joined by the shortest steps, over holes too, each less than half a turn.
    """
    seen = np.isfinite(angle)
    nearest = tuple(ndi.distance_transform_edt(~seen, return_distances=False, return_indices=True))
    points, angle, number = points[nearest].reshape(-1, 3), angle[nearest].ravel(), np.arange(angle.size).reshape(angle.shape)
    a, b = np.concatenate([[number[:-1].ravel(), number[1:].ravel()], [number[:, :-1].ravel(), number[:, 1:].ravel()]], 1)
    long = 1 + np.linalg.norm(points[a] - points[b], axis=1)  # a step of no length would be no step
    order, before = breadth_first_order(minimum_spanning_tree(coo_matrix((long, (a, b)), (len(angle),) * 2).tocsr()), 0, directed=False)
    before = before[order[1:]]
    way = [0.0] * len(angle)
    for k, last, step in zip(order[1:].tolist(), before.tolist(), ((angle[order[1:]] - angle[before] + 0.5) % 1 - 0.5).tolist()):
        way[k] = way[last] + step
    return np.where(seen, np.reshape(way, seen.shape), np.nan)


def surfaces(path: str) -> list[str]:
    """The tifxyz folders that a path stands for: itself, those that lie in it, or those that fit its wildcards, which not every shell fills in."""
    if web_address(path) or os.path.exists(os.path.join(path, "x.tif")):
        return [path]
    pattern = os.path.join(glob.escape(path), "*") if os.path.isdir(path) else path
    found = [os.path.dirname(p) for p in sorted(glob.glob(os.path.join(pattern, "x.tif")))]
    if not found:
        raise ValueError(f"{path} holds no tifxyz surface.")
    return found


def about_piece(path: str, volume: str) -> tuple[str, float]:
    """The name of a tifxyz folder and how many voxels of the scan `volume` one of its own is. A surface that lies in another scan is refused."""
    path = path.rstrip("/")
    meta = json.loads(read(path, "meta.json"))
    belongs = meta.get("coordinates") or {}
    named = re.search(r"-on-(\d{14})-", os.path.basename(path))
    other = belongs.get("volume_uuid") or (named and named[1])
    if other and other != volume:
        raise ValueError(f"{path} lies in the voxels of scan {other}, and the turns in those of scan {volume}. Give the copy of it for that scan.")
    above, folder = os.path.split(path)
    segment, kind = os.path.split(above)
    name = meta.get("name") or (os.path.basename(segment) if kind == "mesh" else folder)  # the scroll project keeps a segment's surfaces in <segment>/mesh
    return name, 1 / belongs.get("scale_factor", 1.0)


def read_piece(path: str, volume: str, um: float, scale: float | None) -> Piece:
    """A tifxyz folder, here or on the web. `volume` is the scan that the turns lie in, `um` its voxel size."""
    name, own = about_piece(path, volume)
    points = surface(path, scale or own)
    if not all(np.isfinite(np.diff(points[..., 0], axis=k)).any() for k in (0, 1)):
        raise ValueError(f"{path} holds no surface.")
    area = surface_area(points) * (um * 1e-4) ** 2
    steps = [max(int(APART / um / np.nanmedian(np.linalg.norm(np.diff(points, axis=k), axis=-1))), 1) for k in (0, 1)]
    return Piece(name, points[:: steps[0], :: steps[1]].copy(), area)  # a copy, or the whole surface would stay in memory


def find(piece: Piece, turns: Turns, near: float) -> None:
    """Finds where the piece lies on `turns`: a point lies on a turn that is at most `near` voxels away."""
    seen = np.isfinite(piece.points[..., 0])
    z = piece.points[..., 2]
    within = (z >= turns.heights[0]) & (z <= turns.heights[1])
    piece.beyond = 1 - within[seen].mean()
    piece.met, piece.turn = np.full((2, *seen.shape), np.nan)
    if not within.any():
        return
    way, place, _, turn = turns.look_up(piece.points[within], near)
    if not np.isfinite(way).any():
        return
    piece.met[within], piece.turn[within] = place, turn
    off = np.full(seen.shape, np.nan)
    gone = turns.seam * gone_round(piece.points, from_axis(piece.points, turns.axis)[0])
    off[within] = turns.seam * way - gone[within]
    piece.off = common_turn(off)[1]
    most = piece.off == 0
    piece.place = gone + np.median(piece.met[most] - gone[most])


def same_papyrus(pieces: list[Piece], um: float) -> list[tuple[int, float]]:
    """For every piece the other one that has the most of its papyrus, and what share of it."""
    cells = []
    for k, piece in enumerate(pieces):
        on = np.isfinite(piece.met)
        cells.append([np.full(on.sum(), k), np.floor(piece.met[on] * PARTS), np.floor(piece.points[..., 2][on] * um / TALL)])
    which, *cells = np.concatenate(cells, 1).astype(int)
    if not len(which):
        return [(0, 0.0)] * len(pieces)
    cell = np.unique(cells, axis=1, return_inverse=True)[1].ravel()
    points = coo_matrix((np.ones(len(which)), (which, cell)), (len(pieces), cell.max() + 1)).tocsr()
    shared = (points @ (points > 0).T.astype(float)).toarray()
    np.fill_diagonal(shared, 0)
    other = shared.argmax(1)
    return list(zip(other.tolist(), (shared[np.arange(len(pieces)), other] / np.maximum(points.sum(1).A1, 1)).tolist()))


def describe(piece: Piece, twin: str, share: float) -> dict:
    """A row of the table: where the piece lies, where it leaves its sheet, and which other piece is the same papyrus."""
    row = {"piece": piece.name, "area_cm2": piece.area_cm2, "beyond": piece.beyond}
    row |= dict.fromkeys(("from_turn", "to_turn", "on_one_sheet", "elsewhere", "by_turns", "leaves_x", "leaves_y", "leaves_z"))
    if piece.off is None:
        return row | {"no_turn_near": None if piece.beyond == 1 else 1.0, "same_as": None, "same_share": None}
    asked = np.isfinite(piece.points[..., 0]).sum() * (1 - piece.beyond)
    most, elsewhere = piece.off == 0, np.isfinite(piece.off) & (piece.off != 0)
    row |= {"from_turn": np.nanmin(piece.place[most]), "to_turn": np.nanmax(piece.place[most])}
    row |= {"on_one_sheet": most.sum() / asked, "elsewhere": elsewhere.sum() / asked}
    if elsewhere.any():
        by, many = np.unique(piece.off[elsewhere], return_counts=True)
        by = by[many.argmax()]
        there = np.argwhere(piece.off == by)
        far = ndi.distance_transform_edt(~most)[tuple(there.T)]
        next_to_it = there[far == far.min()]
        row |= {"by_turns": int(by), **dict(zip(("leaves_x", "leaves_y", "leaves_z"), piece.points[tuple(next_to_it[len(next_to_it) // 2])]))}
    row["no_turn_near"] = 1 - row["on_one_sheet"] - row["elsewhere"]
    return row | {"same_as": twin if share > 0 else None, "same_share": share}


def in_words(row: dict) -> str:
    """The row as lines to read."""
    said = f"{row['piece']}: {row['area_cm2']:.1f} cm2"
    if row["on_one_sheet"] is None:
        return f"{said}, at heights that were not numbered" if row["beyond"] == 1 else f"{said}, no numbered turn near"
    if row["beyond"] >= 0.005:
        said += f", {1 - row['beyond']:.0%} of it at heights that were numbered. Of that part"
    found = [f"{row['on_one_sheet']:.0%} on one sheet, turn {row['from_turn']:.2f} to {row['to_turn']:.2f}"]
    if row["elsewhere"] >= 0.005:
        by, spot = row["by_turns"], ", ".join(f"{row[k]:.0f}" for k in ("leaves_x", "leaves_y", "leaves_z"))
        found.append(f"{row['elsewhere']:.0%} elsewhere, mostly {abs(by)} turn{'s' * (abs(by) > 1)} further {'out' if by > 0 else 'in'}")
        found[-1] += f". It leaves the sheet near {spot}"
    if row["no_turn_near"] >= 0.005:
        found.append(f"{row['no_turn_near']:.0%} with no turn near")
    if row["same_share"] >= ALIKE:
        found.append(f"{row['same_share']:.0%} the same papyrus as {row['same_as']}")
    return "\n    ".join([said, *found])


def numbered_marks(piece: Piece, turns: Turns, um: float) -> np.ndarray:
    """Points of the piece with the fitter's number of each: rows of x, y, z, number.

    They lie on the piece's own sheet and as far as can be from its edges, from holes and from where it leaves the sheet, so that
    they stay on it when the fitter thins the piece.
    """
    on = piece.off == 0
    points, deep = piece.points[on], ndi.distance_transform_edt(np.pad(on, 1))[1:-1, 1:-1][on]
    away = points[:, :2] - turns.axis.at(points[:, 2])
    number, round_it = fitted_turn(piece.met[on], *away.T, turns.seam)
    cell = np.stack([number, np.floor(round_it * MARKS), np.floor(points[:, 2] * um / HIGH)])
    order = np.lexsort([-deep, *cell])
    order = order[(number[order] > 0) & (np.abs(round_it[order] - 0.5) < 0.5 - BEGIN) & (deep[order] >= min(SAFE, deep.max()))]
    first = np.unique(cell[:, order], axis=1, return_index=True)[1]
    return np.c_[points, number][order[first]]


def finished(roll: str, *names: str) -> list:
    """The folder's axis, and what the files of these names hold. `detour-roll` writes them last of all."""
    held = []
    for name in ("umbilicus.json", *names):
        path = os.path.join(roll, name)
        if not os.path.exists(path):
            raise ValueError(f"{roll} is no folder that detour-roll has finished: it holds no {name}.")
        with open(path) as f:
            held.append(json.load(f))
    return [load_axis(os.path.join(roll, "umbilicus.json")), *held[1:]]


def run(args) -> list[dict]:
    axis, roll, scan, marks = finished(args.roll, "roll.json", "spiral-inputs.json", "abs_winding.json")
    um, belong = scan["scroll"]["voxel_size_um"], {k: v for k, v in marks.items() if k == "coordinates"}
    paths, pieces = [found for path in args.pieces for found in surfaces(path)], []
    if args.published:
        found = published(roll["scan"])
        if not found:
            raise ValueError(f"The scroll team's catalog holds no published surface in the voxels of {roll['scan']}.")
        paths += found
    for path in paths:
        pieces.append(read_piece(path, scan["volume_uuid"], um, args.scale))
        if len(paths) > 1:
            print(f"read {len(pieces)} of {len(paths)}: {pieces[-1].name}", file=sys.stderr, flush=True)
    names = [piece.name for piece in pieces]
    for piece, path in zip(pieces, paths):
        piece.name = path if names.count(piece.name) > 1 else piece.name
    spots = np.array(args.at or [], float).reshape(-1, 3)
    heights = np.concatenate([spots[:, 2], *([np.nanmin(p.points[..., 2]), np.nanmax(p.points[..., 2])] for p in pieces)])
    low, high = roll["heights"]
    if heights.min() > high or heights.max() < low:
        raise ValueError(f"Nothing that is asked for lies at the heights that {args.roll} has numbered, {low:.0f} to {high:.0f}.")
    turns = Turns(os.path.join(args.roll, "turns"), axis, 1.0, (heights.min() - MARGIN / um, heights.max() + MARGIN / um), EVERY)
    for spot, (_, place, far, _) in zip(spots, turns.look_up(spots, args.near / um).T if len(spots) else []):
        found = f"turn {place:.2f}, {far * um:.0f} µm from its surface" if np.isfinite(place) else f"no turn within {args.near:.0f} µm"
        print(f"{', '.join(f'{v:g}' for v in spot)}: {found}")
    for piece in pieces:
        find(piece, turns, args.near / um)
    rows = [describe(piece, pieces[other].name, share) for piece, (other, share) in zip(pieces, same_papyrus(pieces, um) if pieces else [])]
    for row in rows:
        print(in_words(row))
    if args.out and rows:
        os.makedirs(args.out, exist_ok=True)
        with open(os.path.join(args.out, "where.csv"), "w", newline="") as f:
            table = csv.DictWriter(f, list(rows[0]))
            table.writeheader()
            table.writerows({k: round(float(v), 4) if isinstance(v, float) else v for k, v in row.items()} for row in rows)
        numbered = {piece.name: numbered_marks(piece, turns, um) for piece in pieces if piece.off is not None}
        write_numbers(os.path.join(args.out, "abs_winding.json"), numbered, belong)
    if args.missing:
        print(missing_in_words(write_missing(args.roll, pieces, turns, um, args.out)))
    return rows


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="detour-where", description="Say on which turns of a numbered scroll pieces of it lie, whoever traced them.")
    p.add_argument("roll", help="folder that detour-roll wrote")
    p.add_argument("pieces", nargs="*", help="tifxyz surfaces, here or on the web, or folders that hold some, in the voxels of the same scan")
    p.add_argument("--published", action="store_true", help="also take every surface of this scroll that the scroll team has published in the voxels of the scan")
    p.add_argument("--at", nargs=3, type=float, action="append", metavar=("X", "Y", "Z"), help="also say on which turn this point of the scan lies")
    p.add_argument("-o", "--out", help="folder for where.csv and for abs_winding.json, the turn numbers of the pieces for the spiral fitter")
    p.add_argument("--missing", action="store_true", help="also write what none of the pieces covers, as surfaces and as missing.csv")
    p.add_argument("--near", type=float, default=56.0, help="a point lies on a turn that is at most so many micrometres away (default: %(default)s)")
    p.add_argument("--scale", type=float, help="voxels of the scan in one voxel of the pieces (default: what their meta.json says, or 1)")
    args = p.parse_args(argv)
    if not (args.pieces or args.published or args.at):
        p.error("name a piece, or a point with --at, or take the published pieces with --published")
    if args.missing and not (args.out and (args.pieces or args.published)):
        p.error("--missing needs the pieces that there are, and a folder to write to with -o")
    try:
        run(args)
    except (ValueError, OSError, KeyError) as e:
        print(f"detour-where: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
