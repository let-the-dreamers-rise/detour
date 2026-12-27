"""Which way the papyrus winds: seen on the sheets that can be followed once round, or read in the team's catalog.

A sheet that is followed once round comes to lie on itself, on the outside where the papyrus winds outwards as the angle grows.
In a crushed roll few sheets can be followed that far, and wherever two of them touch a trace may slip onto the wrong one. So
pieces are joined into sheets surest first, and never two that more surely lie on each other.
"""

import gzip
import json
import re
import zlib

import numba
import numpy as np

from .volume import download, web_address

CLEAR = 0.8  # share of what was followed once round that must lie on the same side
SEEN = 1e-3  # and the share of all neighbours that this must be
FAR = 8  # ways round that are told apart when two pieces must not be one sheet
FLAGS = ("z_direction_is_top_to_bottom", "left_handed_coordinates")


@numba.njit(cache=True)
def _root(above, further, x):
    """The piece that stands for the sheet of `x`, and how many ways round `x` lies further than it."""
    root, gone = x, 0
    while above[root] != root:
        gone += further[root]
        root = above[root]
    left = gone
    while above[x] != root:
        above[x], further[x], left, x = root, left, left - further[x], above[x]
    return root, gone


@numba.njit(cache=True)
def _place(p, q, gone, pieces):
    """One number for `q` lying `gone` ways round further than `p`."""
    if p > q:
        p, q, gone = q, p, -gone
    return (p * pieces + q) * (2 * FAR + 1) + min(max(gone, -FAR), FAR) + FAR


@numba.njit(cache=True)
def _sheets(pieces, a, b, gone, same):
    """Joins pieces into sheets, in the order of the evidence. Returns `above` and `further` for `_root`.

    Where `same`, `b` is one sheet with `a` and lies `gone` ways round further. Elsewhere they lie on each other: they may still
    be one sheet, but not at the same way round.
    """
    above, further = np.arange(pieces), np.zeros(pieces, np.int64)
    first, last, count = np.full(pieces, -1), np.full(pieces, -1), np.zeros(pieces, np.int64)  # what lies on a sheet, as a list
    after = np.full(2 * len(a), -1)
    barred = numba.typed.Dict.empty(numba.types.int64, numba.types.boolean)
    for i in range(len(a)):
        (p, x), (q, y) = _root(above, further, a[i]), _root(above, further, b[i])
        if p == q:
            continue
        if not same[i]:
            barred[_place(p, q, x - y, pieces)] = True
            for root, entry in ((p, 2 * i), (q, 2 * i + 1)):
                if first[root] < 0:
                    first[root] = entry
                else:
                    after[last[root]] = entry
                last[root] = entry
                count[root] += 1
            continue
        way = x + gone[i] - y
        if _place(p, q, way, pieces) in barred:
            continue
        if count[p] < count[q]:
            p, q, way = q, p, -way
        above[q], further[q] = p, way
        entry = first[q]
        while entry >= 0:  # what must not be one with q must not be one with p from now on
            one, other = (a, b) if entry % 2 == 0 else (b, a)
            (_, x), (r, y) = _root(above, further, one[entry // 2]), _root(above, further, other[entry // 2])
            if r != p:
                barred[_place(p, r, x - y, pieces)] = True
            entry = after[entry]
        if first[q] >= 0:
            if first[p] < 0:
                first[p] = first[q]
            else:
                after[last[p]] = first[q]
            last[p] = last[q]
            count[p] += count[q]
    return above, further


@numba.njit(cache=True)
def _outside_itself(above, further, inner, outer, weight):
    """The weight of the pairs whose outer piece is one sheet with the inner one, a way round back and a way round further on."""
    back = on = 0.0
    for i in range(len(inner)):
        (p, x), (q, y) = _root(above, further, inner[i]), _root(above, further, outer[i])
        if p == q and y - x == -1:
            back += weight[i]
        elif p == q and y - x == 1:
            on += weight[i]
    return back, on


def once_round(pieces: int, links, seam, inner, outer, costs, behind) -> np.ndarray:
    """What lies directly outside a sheet and is that sheet again: one way round back, one way round further on, and all that lies outside one.

    `links` and `seam` are pieces that are one sheet and what it costs to part them, on a ray and over the end of the last ray.
    `costs` says for every pair of neighbours what it costs to put them 0, 1, 2… turns apart, and `behind` what it costs on top
    that one sheet lies behind itself without having gone round.
    """
    likely, cheapest = costs.argmin(0), costs.min(0)
    apart = costs[0] - cheapest
    ends = [np.concatenate(v).astype(np.int64) for v in zip(links[:2], seam[:2], (inner, outer))]
    gone, same = (np.repeat(v, [len(links[0]), len(seam[0]), len(inner)]) for v in ([0, 1, 0], [True, True, False]))
    price = np.concatenate([links[2], seam[2], np.where(likely > 0, apart + behind, 0)])
    order = np.argsort(-price, kind="stable")
    order = order[price[order] > 0]
    above, further = _sheets(pieces, *(v[order] for v in (*ends, gone, same)))
    weight = np.where(likely == 1, np.minimum(apart, np.delete(costs, 1, 0).min(0) - cheapest), 0).astype(np.float64)
    return np.array([*_outside_itself(above, further, ends[0][-len(inner) :], ends[1][-len(inner) :], weight), weight.sum()])


def sense(back: float, on: float, every: float) -> tuple[int, float]:
    """Which way the papyrus winds by the sums that `once_round` returns, and the share of what was seen that says so.

    1 is outwards as the angle grows from the x axis to the y axis, -1 inwards, and 0 not clear.
    """
    seen = back + on
    share = max(back, on) / seen if seen else 0.0
    if seen < SEEN * every or share < CLEAR:
        return 0, share
    return (1 if on > back else -1), share


def catalog_flags(scan: str) -> dict:
    """The two properties of a scan that settle the direction, from the catalog of the bucket it lies in; without those it leaves open.

    The catalog is the file metadata.json at the top of the team's open data, and a scan is …/<scroll>/volumes/<scan>-….zarr there.
    """
    found = re.fullmatch(r"(https?://[^/]+)/([^/]+)/volumes/(\d{14})[^/]*", (web_address(scan) or "").rstrip("/"))
    raw = download(f"{found[1]}/metadata.json") if found else None
    if raw is None:
        return {}
    try:
        catalog = json.loads(gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw)
        about = catalog["samples"][found[2]]["volumes"][found[3]]["properties"]
        flags = {name: about.get(name) for name in FLAGS}
    except (AttributeError, EOFError, KeyError, OSError, TypeError, ValueError, zlib.error):
        return {}
    return {name: flag for name, flag in flags.items() if isinstance(flag, bool)}


def catalog_sense(flags: dict) -> int:
    """The direction by the team's rule that every scroll shows the same spiral from its top: outwards where the two flags are equal. 0 without both."""
    if len(flags) < len(FLAGS):
        return 0
    return 1 if flags[FLAGS[0]] == flags[FLAGS[1]] else -1


def runs_down(seam: int, left_handed: bool) -> bool:
    """Whether z runs from the top of a scroll that winds `seam` to its bottom, by the same rule."""
    return left_handed == (seam > 0)
