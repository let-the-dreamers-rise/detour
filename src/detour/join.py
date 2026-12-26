"""The `detour-join` command: finds pieces of one sheet in neighbouring blocks and merges them into one surface."""

import argparse
import json
import os
import sys
from dataclasses import dataclass, field

import numpy as np
import tifffile
from scipy.interpolate import LinearNDInterpolator
from scipy.ndimage import distance_transform_edt
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

from .tifxyz import SPACING, frame, identity
from .tracer import SAME

BESIDE = 1.5 * SPACING  # two pieces meet where their points are this close along the sheet
LAYERS = 5 * SPACING  # farther across the sheet than this, a point says nothing about the other piece
LEAST = 30  # points that must meet
SHARE = 0.8  # of them, the share that must lie on the same layer
RIM = 2  # grid cells at the edge of a piece that give way to the inside of another
SIDES = ((((1, 0), (0, 0)), ((0, 1), (0, 0))), (((0, 0), (1, 0)), ((0, 0), (0, 1))))  # padding for the step before and after a point, by axis
TORN = 4 * SPACING  # neighbours in a joined grid farther apart than this are not on one stretch of sheet
RIVAL = 0.25  # no other piece of the same block may reach this share of the best partner's points


@dataclass
class Piece:
    """One traced sheet read back from its tifxyz folder, in voxels of the prediction."""

    path: str
    block: str
    points: np.ndarray  # rows x cols x (x, y, z), NaN where there is no surface
    units: float  # how many output voxels make one voxel of the prediction
    source: str
    kept: np.ndarray = field(init=False)  # which grid points `flat` and `normals` list
    flat: np.ndarray = field(init=False)
    normals: np.ndarray = field(init=False)
    tree: cKDTree = field(init=False)
    bounds: np.ndarray = field(init=False)  # lowest and highest x y z

    def __post_init__(self):
        n = np.cross(np.gradient(self.points, axis=0), np.gradient(self.points, axis=1))
        n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)
        self.kept = ok = np.isfinite(n).all(-1) & np.isfinite(self.points).all(-1)
        self.flat, self.normals = self.points[ok], n[ok]
        self.tree = cKDTree(self.flat) if len(self.flat) else None
        self.bounds = np.array([self.flat.min(0), self.flat.max(0)]) if len(self.flat) else np.zeros((2, 3))


def load_piece(folder: str) -> Piece:
    with open(os.path.join(folder, "meta.json")) as f:
        meta = json.load(f)
    points = np.dstack([tifffile.imread(os.path.join(folder, f"{k}.tif")) for k in "xyz"]).astype(float)
    points[points[..., 2] < 0] = np.nan
    units = 1 / (meta["scale"][0] * SPACING)
    if min(points.shape[:2]) < 2:
        raise ValueError(f"{folder} holds no surface.")
    block = os.path.dirname(os.path.abspath(folder))
    return Piece(folder, block, points / units, units, meta.get("target_volume", ""))


def meeting(a: Piece, b: Piece) -> tuple[int, float]:
    """How many points of `a` have `b` beside them, and the share of those that lie on b's layer."""
    apart = (a.bounds[0] > b.bounds[1] + BESIDE) | (b.bounds[0] > a.bounds[1] + BESIDE)
    if a.tree is None or b.tree is None or apart.any():
        return 0, 0.0
    near = ((a.flat >= b.bounds[0] - BESIDE) & (a.flat <= b.bounds[1] + BESIDE)).all(1)
    p = a.flat[near]
    if len(p) < LEAST:
        return 0, 0.0
    k = b.tree.query(p)[1]
    gap = p - b.flat[k]
    across = np.abs((gap * b.normals[k]).sum(1))
    along = np.sqrt(np.maximum((gap**2).sum(1) - across**2, 0))
    met = (along < BESIDE) & (across < LAYERS)
    return int(met.sum()), float((across[met] <= SAME).mean()) if met.any() else 0.0


def find_joins(pieces: list[Piece]) -> list[tuple[int, int, int, float]]:
    """Pairs of pieces from different blocks that are clearly one sheet, as (first, second, points, share)."""
    met = {}
    for i, a in enumerate(pieces):
        for j in range(i + 1, len(pieces)):
            if a.block != pieces[j].block:
                n, share = max(meeting(a, pieces[j]), meeting(pieces[j], a), key=lambda m: m[0] * m[1])
                if n:
                    met[i, j] = n, share
    best = {}
    for (i, j), (n, share) in met.items():
        for one, other in ((i, j), (j, i)):
            best.setdefault((one, pieces[other].block), []).append((n * share, other))
    joins = []
    for (i, j), (n, share) in met.items():
        rivals = [v for one, other in ((i, j), (j, i)) for v, k in best[one, pieces[other].block] if k != other]
        if n >= LEAST and share >= SHARE and max(rivals, default=0) < RIVAL * n * share:
            joins.append((i, j, n, share))
    return joins


def group(pieces: list[Piece], joins) -> tuple[list[list[int]], list[tuple[int, int]]]:
    """Pieces grouped into sheets, strongest joins first, and the joins refused.

    Two pieces of one block are different sheets, so a join that would bring them together is refused.
    """
    member = {i: [i] for i in range(len(pieces))}
    refused = []
    for i, j, n, share in sorted(joins, key=lambda k: -k[2] * k[3]):
        if member[i] is member[j]:
            continue
        both = member[i] + member[j]
        if len({pieces[k].block for k in both}) < len(both):
            refused.append((i, j))
            continue
        for k in both:
            member[k] = both
    return [sorted(g) for g in {id(g): g for g in member.values()}.values()], refused


def _facing(pieces: list[Piece]) -> np.ndarray:
    """A sign for the normals of each piece, so that all pieces of the sheet face the same way as most of its area."""
    size = np.array([len(q.flat) for q in pieces])
    votes = np.zeros((len(pieces),) * 2)
    for i, a in enumerate(pieces):
        for j, b in enumerate(pieces):
            if i != j:
                d, k = b.tree.query(a.flat, distance_upper_bound=4 * BESIDE)
                near = np.isfinite(d)
                votes[i, j] = (a.normals[near] * b.normals[k[near]]).sum()
    votes += votes.T
    sign, strength = np.zeros(len(pieces)), np.zeros(len(pieces))
    sign[size.argmax()] = 1
    while (sign == 0).any():
        strength = np.where(sign == 0, votes @ sign, 0)
        k = np.where(sign == 0, np.abs(strength), -1).argmax()
        sign[k] = -1 if strength[k] < 0 else 1
    return sign if (sign * size).sum() >= 0 else -sign


def _links(pieces: list[Piece], p, n) -> tuple[np.ndarray, np.ndarray]:
    """Pairs of points (first, second) that are neighbours on the sheet, and their weights. All points end up connected."""
    pairs, start = [], 0
    for q in pieces:
        index = np.full(q.kept.shape, -1)
        index[q.kept] = np.arange(start, start + len(q.flat))
        start += len(q.flat)
        pairs += [np.c_[index[1:].ravel(), index[:-1].ravel()], np.c_[index[:, 1:].ravel(), index[:, :-1].ravel()]]
    pairs = np.concatenate(pairs)
    pairs = pairs[(pairs >= 0).all(1)]
    owner = np.repeat(np.arange(len(pieces)), [len(q.flat) for q in pieces])
    tree = cKDTree(p)
    d, k = tree.query(p, k=9, distance_upper_bound=BESIDE)
    i, j = np.nonzero(np.isfinite(d))
    met = np.c_[i, k[i, j]]
    met = met[(owner[met[:, 0]] != owner[met[:, 1]]) & (np.abs(((p[met[:, 0]] - p[met[:, 1]]) * n[met[:, 0]]).sum(1)) <= SAME)]
    pairs = np.r_[pairs, met]
    # every island but the largest is tied, more loosely, to the nearest point of the largest
    part = connected_components(coo_matrix((np.ones(len(pairs)), pairs.T), (len(p),) * 2), directed=False)[1]
    main = np.flatnonzero(part == np.bincount(part).argmax())
    rest = np.flatnonzero(part != part[main[0]])
    if not len(rest):
        return pairs, np.ones(len(pairs))
    d, k = cKDTree(p[main]).query(p[rest])
    nearest = np.lexsort((d, part[rest]))
    first = nearest[np.unique(part[rest][nearest], return_index=True)[1]]
    return np.r_[pairs, np.c_[rest[first], main[k[first]]]], np.r_[np.ones(len(pairs)), np.full(len(first), 0.1)]


def _flatten(pieces: list[Piece], p, n) -> tuple[np.ndarray, np.ndarray]:
    """Coordinates (up, along) of every point on the sheet laid flat, distances between neighbours kept as well as they can be.

    Also returns the two directions in space, as points x (up, along) x (x, y, z).
    """
    along = np.c_[n[:, 1], -n[:, 0], np.zeros(len(n))]
    along /= np.maximum(np.linalg.norm(along, axis=1, keepdims=True), 1e-9)
    up = np.cross(along, n)
    pairs, weight = _links(pieces, p, n)
    i, j = pairs.T
    step = p[i] - p[j]
    want = np.c_[(step * (up[i] + up[j])).sum(1), (step * (along[i] + along[j])).sum(1)] / 2
    rows = np.arange(len(pairs))
    d = coo_matrix((np.r_[weight, -weight], (np.r_[rows, rows], np.r_[i, j])), (len(pairs), len(p))).tocsc()
    # least squares for the differences; the last point stays at 0
    normal, right = (d.T @ d).tocsc()[:-1, :-1], (d.T @ (weight[:, None] * want))[:-1]
    flat = np.r_[splu(normal, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0, options={"SymmetricMode": True}).solve(right), np.zeros((1, 2))]
    # moved so that most points fall on a grid of SPACING, which then cuts little off the edges
    flat -= np.angle(np.exp(2j * np.pi * flat / SPACING).mean(0)) * SPACING / (2 * np.pi)
    return flat, np.stack([up, along], 1)


def _reach(points, kept) -> np.ndarray:
    """Half a cell diagonal of a piece's own grid at each kept point, and at least SPACING; the piece can be coarser than the joined grid."""
    steps = [np.linalg.norm(np.diff(points, axis=k), axis=-1) for k in (0, 1)]
    sides = [np.fmax(np.pad(t, before, constant_values=np.nan), np.pad(t, after, constant_values=np.nan)) for t, (before, after) in zip(steps, SIDES)]
    return np.maximum(SPACING, 0.55 * np.hypot(*np.nan_to_num(sides)))[kept]


def _cut_jumps(points) -> np.ndarray:
    """`points` without those on either side of a step so long that no sheet lies between them."""
    torn = np.zeros(points.shape[:2], bool)
    for axis in (0, 1):
        ends = np.argwhere(np.linalg.norm(np.diff(points, axis=axis), axis=-1) > TORN)
        for k in (0, 1):
            torn[tuple((ends + k * np.eye(2, dtype=int)[axis]).T)] = True
    return np.where(torn[..., None], np.nan, points)


def merge(pieces: list[Piece]) -> np.ndarray:
    """One grid of points for the pieces of a sheet. Where two pieces overlap but disagree, nothing is kept."""
    p = np.concatenate([q.flat for q in pieces])
    n = np.concatenate([sign * q.normals for sign, q in zip(_facing(pieces), pieces)])
    flat, directions = _flatten(pieces, p, n)
    grid = SPACING * np.stack(np.meshgrid(*(np.arange(a, b + 1) for a, b in np.rint(np.array([flat.min(0), flat.max(0)]).T / SPACING)), indexing="ij"), -1)
    layers = np.full((len(pieces),) + grid.shape[:2] + (6,), np.nan)  # position and normal
    ends = np.cumsum([len(q.flat) for q in pieces])
    for layer, q, end in zip(layers, pieces, ends):
        mine = slice(end - len(q.flat), end)
        own = np.full(q.points.shape[:2] + (2,), np.nan)
        own[q.kept] = flat[mine]
        d, k = cKDTree(flat[mine]).query(grid.reshape(-1, 2))
        inside = d <= _reach(own, q.kept)[k]
        k, at = k[inside], grid.reshape(-1, 2)[inside]
        found = LinearNDInterpolator(flat[mine], np.c_[p[mine], n[mine]])(at)
        # just past the edge the sheet goes on straight, for half a step
        edge = np.isnan(found[:, 0]) & (d[inside] <= SPACING / 2)
        k = k[edge]
        found[edge] = np.c_[p[mine][k] + ((at[edge] - flat[mine][k])[..., None] * directions[mine][k]).sum(1), n[mine][k]]
        layer[inside.reshape(grid.shape[:2])] = found
    # a sheet cut by the side of its block is measured too thin there, so a rim counts only where no other piece reaches
    depth = np.stack([distance_transform_edt(np.pad(np.isfinite(layer[..., 0]), 1))[1:-1, 1:-1] for layer in layers])
    depth[(depth <= RIM) & (depth.max(0) > RIM)] = 0
    seen = (depth > 0).any(0)
    out = np.full(grid.shape[:2] + (3,), np.nan)
    weight, known = depth[:, seen], np.where(depth[:, seen, None] > 0, layers[:, seen], np.nan)
    mean = np.nansum(weight[..., None] * known, axis=0) / weight.sum(0)[:, None]
    height = (known[..., :3] * mean[:, 3:]).sum(-1) / np.maximum(np.linalg.norm(mean[:, 3:], axis=1), 1e-9)
    out[seen] = np.where((np.nanmax(height, axis=0) - np.nanmin(height, axis=0) <= SAME)[:, None], mean[:, :3], np.nan)
    return _cut_jumps(out)


def surface_area(p) -> float:
    """Area of the quads whose four corners are present, in square voxels."""
    a = np.linalg.norm(np.cross(p[1:, :-1] - p[:-1, :-1], p[:-1, 1:] - p[:-1, :-1]), axis=-1)
    b = np.linalg.norm(np.cross(p[1:, :-1] - p[1:, 1:], p[:-1, 1:] - p[1:, 1:]), axis=-1)
    return float(np.nansum(a + b) / 2)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="detour-join", description="Join sheets traced in neighbouring blocks into larger surfaces.")
    p.add_argument("blocks", nargs="+", help="folders of traced sheets, one per block, as written by `detour --stack -o`")
    p.add_argument("-o", "--out", required=True, help="folder for the joined sheets")
    p.add_argument("--voxel-um", type=float, help="voxel size of the coordinates in micrometres, to report cm2")
    args = p.parse_args(argv)
    try:
        if len({os.path.abspath(b) for b in args.blocks}) < 2:
            raise ValueError("Give at least two different block folders.")
        folders = [os.path.join(b, n) for b in args.blocks for n in sorted(os.listdir(b)) if os.path.exists(os.path.join(b, n, "meta.json"))]
        pieces = [load_piece(f) for f in folders]
        if len({(q.units, q.source) for q in pieces}) > 1:
            raise ValueError("The blocks come from different predictions or use different --coords, so they cannot be joined.")
        joins = find_joins(pieces)
        groups, refused = group(pieces, joins)
        report = []
        for g in sorted((g for g in groups if len(g) > 1), key=lambda g: -len(g)):
            name = f"joined_{len(report):03d}"
            grid = merge([pieces[k] for k in g]) * pieces[g[0]].units
            write_grid(grid, os.path.join(args.out, name), pieces[g[0]], args.voxel_um)
            area = surface_area(grid)
            size = f"{area * (args.voxel_um * 1e-4) ** 2:.2f} cm2" if args.voxel_um else f"{area:.0f} square voxels"
            print(f"{name}: {size} from {len(g)} pieces")
            report.append({"name": name, "pieces": [pieces[k].path for k in g], "area_vx2": area})
    except (ValueError, OSError, KeyError) as e:
        print(f"detour-join: {e}", file=sys.stderr)
        return 1
    if not report:
        print("detour-join: no two pieces are clearly the same sheet", file=sys.stderr)
        return 1
    with open(os.path.join(args.out, "joins.json"), "w") as f:
        links = [{"a": pieces[i].path, "b": pieces[j].path, "points": n, "same_layer": share} for i, j, n, share in joins]
        json.dump({"sheets": report, "joins": links, "refused": [[pieces[i].path, pieces[j].path] for i, j in refused]}, f, indent=2)
    if refused:
        print(f"{len(refused)} joins were refused because they would merge two sheets of one block", file=sys.stderr)
    return 0


def write_grid(grid, folder: str, like: Piece, voxel_um: float | None):
    """Write a merged surface as a tifxyz folder."""
    ok = np.isfinite(grid).all(-1)
    os.makedirs(folder, exist_ok=True)
    for k, name in enumerate("xyz"):
        tifffile.imwrite(os.path.join(folder, f"{name}.tif"), np.where(ok, grid[..., k], -1).astype("f4"))
    meta = {
        "format": "tifxyz",
        "type": "seg",
        **identity(folder, np.where(ok[..., None], grid, -1).astype("f4")),
        "source": "detour-join",
        "target_volume": like.source,
        **frame(like.source, like.units),
        "scale": [1 / (SPACING * like.units)] * 2,
        "bbox": [grid[ok].min(0).tolist(), grid[ok].max(0).tolist()],
        "area_vx2": surface_area(grid),
    }
    if voxel_um:
        meta["area_cm2"] = meta["area_vx2"] * (voxel_um * 1e-4) ** 2
    with open(os.path.join(folder, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)


if __name__ == "__main__":
    sys.exit(main())
