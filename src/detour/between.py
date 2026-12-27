"""Between: what lies between two lines that follow each other on a ray, and the odds that it is 0, 1 or 2 turns of papyrus.

One turn further out there is one more sheet. Where the map misses a sheet there are two, and where it shows one sheet twice
there is none. The scan is read along every ray. The readings of all rays that cross the same two patches are averaged, what
lies around the two patches is added, and boosted trees turn this into odds. The trees learned from sheets whose turns are
known, the first public layers of PHerc. 0139 and one hand-verified sheet of PHerc. Paris 4 that goes round 48 times: between
two of them that can be trusted, the turns must add up to the difference of their numbers.
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from importlib import resources

import numba
import numpy as np
from scipy import ndimage

from .lines import Ring
from .rays import KNOT, RAYS, Rays

BEFORE = np.arange(-8.0, 17.0, 2.0)  # where the brightness is read, from the inner line outwards
INSIDE = 12  # and at so many places evenly spread between the two lines
BEYOND = 40  # how far a ray is read beyond its last line
WEIGHS = 14 / 64  # brightness, 0 air and 1 papyrus, that is taken off before matter is weighed
HOLLOW, DENSE = 27 / 64, 42 / 64  # below the first it is air, above the second a sheet
DARK = 0.3  # a patch on which the scan is darker than this lies in the air
NAMES = [f"inner{int(d):+d}" for d in BEFORE] + [f"outer{-int(d):+d}" for d in BEFORE[::-1]] + [f"inside{k}" for k in range(INSIDE)]
NAMES += ["gap", "weight", "air", "sheets", "spread", "lines"]
AROUND = ("gap", "weight", "air", "sheets")  # readings that are also taken from around a pair
WHERE = {"next": 4, "last": 4, "next2": 2, "last2": 2, "beside_inner": 4, "beside_outer": 4, "wide_inner": 3, "wide_outer": 3}
WHERE |= {"local": 2, "against_local": 2, "against_wide": 2, "with_next": 2, "with_last": 2}  # and how many of them
SIZES = ["size_inner", "size_outer", "share_inner", "share_outer", "close_inner", "close_outer", "beyond", "within"]
READINGS = NAMES + [f"{name}_{q}" for name, k in WHERE.items() for q in AROUND[:k]] + SIZES  # all that the judge goes by
LEAST = np.array([1.0, 1 / 64])  # gap and weight that ratios are at least taken against
DOUBT = 0.002  # no number of turns is ever given smaller odds
BACKWARDS = 12.0  # what it costs, for every ray, that the outer line lies further in by a turn


@dataclass
class Pairs:
    """Patches that follow each other on rays: numbers of both, on how many rays, and the mean readings between them."""

    inner: np.ndarray
    outer: np.ndarray
    rays: np.ndarray
    readings: np.ndarray  # pairs x names
    names: list[str]

    def get(self, name: str) -> np.ndarray:
        return self.readings[:, self.names.index(name)]

    def only(self, names: list[str]) -> "Pairs":
        """The same pairs with these readings alone."""
        return Pairs(self.inner, self.outer, self.rays, self.readings[:, [self.names.index(q) for q in names]], list(names))


def _planes(scan, heights, points):
    """Planes of the scan at `heights` that hold all `points` (y, x), and the y and x where they begin, in its voxels."""
    points = points.reshape(-1, 2) / scan.size - scan.half
    low, high = np.maximum(points.min(0).astype(int) - 2, 0), np.minimum(points.max(0).astype(int) + 3, scan.shape[1:])
    low = np.minimum(low, high - 1)  # one voxel where all of them lie outside
    box = ((0, 0), (int(low[0]), int(high[0])), (int(low[1]), int(high[1])))
    return scan.read(box, planes=_nearest(scan, heights)), low


def _nearest(scan, heights):
    """Number of the plane of the scan next to every height."""
    return np.floor(np.asarray(heights) / scan.size - scan.half + 0.5).astype(int)


def brightness(scan, rays: Rays, lines, planes: int = 2) -> tuple[float, float]:
    """Brightness of air and of papyrus: the darkest value that is common beside the lines, and the middle value on them.

    Where sheets lie close together, what the scan shows between them is mostly brighter than air, so that the most common value is not it.
    """
    beside, on, start = np.zeros(65536, np.int64), [], lines.start
    for i in np.linspace(0, len(lines.heights) - 1, planes + 2)[1:-1].astype(int):
        z, ray = float(lines.heights[i]), np.repeat(np.arange(RAYS), lines.count[i])
        r = lines.radius[start[i * RAYS] : start[(i + 1) * RAYS]]
        for shift in (0.0, -7.0, 7.0):
            points = rays.place(z, ray, r + shift)
            if shift == 0:
                image, first = _planes(scan, [z], np.concatenate([points - 8, points + 8]))
            y, x = (points / scan.size - scan.half - first).round().astype(int).T
            ok = (x >= 0) & (y >= 0) & (x < image.shape[2]) & (y < image.shape[1])
            v = image[0, y[ok], x[ok]]
            v = v[v > 0]
            if shift == 0:
                on.append(v)
            beside += np.bincount(v, minlength=65536)
    on = np.concatenate(on)
    if len(on) < 100:
        raise ValueError("The scan shows nothing where the lines are. Check that map and scan belong together.")
    papyrus = float(np.median(on))
    wide = max(int(papyrus) // 20, 1)
    common = np.convolve(beside[: int(papyrus) + 1], np.ones(wide), "same")[: max(int(papyrus * 0.8), 1)]
    peak = (common == ndimage.maximum_filter1d(common, 4 * wide + 1)) & (common >= common.max() / 10)
    return float(np.argmax(peak)), papyrus


def pairs_of(ring: Ring):
    """Every two lines that follow each other in different patches, the number of their pair of patches, and those patches."""
    a, b = ring.order()
    key = ring.patch[a].astype(np.int64) * ring.patches + ring.patch[b]
    known, number = np.unique(key, return_inverse=True)
    return a, b, number.astype(np.int32), (known // ring.patches).astype(np.int32), (known % ring.patches).astype(np.int32)


@numba.njit(cache=True, nogil=True, fastmath=True)
def _at(profile, x, top):
    x = min(max(x, 0.0), top - 2.0)
    k = int(x)
    return profile[k] + (profile[k + 1] - profile[k]) * (x - k)


@numba.njit(cache=True, nogil=True, fastmath=True)
def _read_row(image, way, start, radius, a, b, slot, air, papyrus, before, out, rays):
    """Adds up the readings of one row of rays: those of lines a and b go to row slot of `out`, and count one in `rays`.

    `way` holds the points (y, x) of every ray in voxels of the image, `KNOT` units apart.
    """
    h, w = image.shape
    most = int(radius[start[0] : start[-1]].max()) + BEYOND + 2
    light, mass = np.empty(most, np.float32), np.empty(most + 1, np.float32)
    unit, places, t = 1.0 / (papyrus - air), len(before), 0
    for j in range(len(start) - 1):
        while t < len(a) and a[t] < start[j]:
            t += 1
        if t >= len(a) or a[t] >= start[j + 1]:
            continue
        top = min(int(radius[start[j + 1] - 1]) + BEYOND, int((way.shape[1] - 1) * KNOT))
        mass[0] = 0
        for k in range(top):
            m = int(k / KNOT)
            f = k / KNOT - m
            y, x = way[j, m, 0] * (1 - f) + way[j, m + 1, 0] * f, way[j, m, 1] * (1 - f) + way[j, m + 1, 1] * f
            i, l = int(np.floor(y)), int(np.floor(x))
            v = 0.0
            if 0 <= i < h - 1 and 0 <= l < w - 1:
                u, q = x - l, y - i
                v = (image[i, l] * (1 - u) + image[i, l + 1] * u) * (1 - q) + (image[i + 1, l] * (1 - u) + image[i + 1, l + 1] * u) * q
            light[k] = v = (v - air) * unit
            mass[k + 1] = mass[k] + max(v - WEIGHS, 0.0)
        while t < len(a) and a[t] < start[j + 1]:
            p, u, z = radius[a[t]], radius[b[t]], out[slot[t]]
            gap = u - p
            rays[slot[t]] += 1
            for d in range(places):
                z[d] += _at(light, p + before[d], top)
                z[places + d] += _at(light, u - before[places - 1 - d], top)
            for d in range(INSIDE):
                z[2 * places + d] += _at(light, p + gap * (d + 0.5) / INSIDE, top)
            longest, run, sheets, dense = 0, 0, 0, False
            for k in range(int(p) + 1, min(int(u) + 1, top)):
                if light[k] < HOLLOW:
                    run += 1
                    longest = max(longest, run)
                    dense = False
                else:
                    run = 0
                    if light[k] > DENSE and not dense:
                        sheets += 1
                        dense = True
            f = 2 * places + INSIDE
            z[f] += gap
            z[f + 1] += _at(mass, u, top) - _at(mass, p, top)
            z[f + 2] += longest
            z[f + 3] += sheets
            z[f + 4] += gap * gap
            t += 1


def read_between(ring: Ring, scan, rays: Rays, air: float, papyrus: float, workers: int = 2) -> Pairs:
    """Mean readings between every two patches that follow each other, from the scan seen by `scan`."""
    a, b, number, inner, outer = pairs_of(ring)
    lines, start = ring.lines, ring.lines.start
    total, number_of = np.zeros((len(inner), len(NAMES) - 1), np.float32), np.zeros(len(inner), np.int32)
    layer = _nearest(scan, lines.heights) // scan.chunks[0]  # rows in the same layer of chunks are read together, unless they are too many
    spans = [
        part for rows in np.split(np.arange(len(layer)), np.flatnonzero(np.diff(layer)) + 1) for part in np.array_split(rows, -(-len(rows) // 48))
    ]

    def read(rows):
        lo, hi = np.searchsorted(a, [start[rows[0] * RAYS], start[(rows[-1] + 1) * RAYS]])
        known, slot = np.unique(number[lo:hi], return_inverse=True)
        out, count = np.zeros((len(known), total.shape[1]), np.float32), np.zeros(len(known), np.int32)
        if hi > lo:
            far = float(lines.radius[start[rows[0] * RAYS] : start[(rows[-1] + 1) * RAYS]].max()) + BEYOND
            knots, z = int(far / KNOT) + 2, lines.heights[rows]
            image, first = _planes(scan, z, rays.at(z[[0, -1]])[:, :, :knots])
            for k, i in enumerate(rows):
                m0, m1 = np.searchsorted(a, [start[i * RAYS], start[(i + 1) * RAYS]])
                if m1 > m0:
                    way = rays.at(z[k])[0, :, :knots] / scan.size - scan.half - first
                    _read_row(
                        image[k], way, start[i * RAYS : (i + 1) * RAYS + 1], lines.radius, a[m0:m1], b[m0:m1], slot[m0 - lo : m1 - lo],
                        air, papyrus, BEFORE, out, count,
                    )  # fmt: skip
        return known, out, count

    with ThreadPoolExecutor(workers) as pool:
        for known, part, count in pool.map(read, spans):
            total[known] += part
            number_of[known] += count
    mean = total / np.maximum(number_of, 1)[:, None]
    gap = mean[:, NAMES.index("gap")]
    mean[:, -1] = np.sqrt(np.maximum(mean[:, -1] - gap * gap, 0))
    return Pairs(inner, outer, number_of, np.c_[mean, np.log2(np.maximum(number_of, 1))].astype(np.float32), NAMES)


def in_the_open(pairs: Pairs, ring: Ring) -> np.ndarray:
    """Which patches lie outside the papyrus: in the air, and with nothing but other such patches further out on most of their rays.

    Where a scan is cut out along the roll, the maps show lines along the edge, often a few behind each other.
    """
    a, b, rays = pairs.inner, pairs.outer, pairs.rays.astype(float)
    light = [np.bincount(a, rays * pairs.get(f"inner{d:+d}"), ring.patches) + np.bincount(b, rays * pairs.get(f"outer{d:+d}"), ring.patches) for d in (-2, 0, 2)]
    seen = np.bincount(a, rays, ring.patches) + np.bincount(b, rays, ring.patches)
    dark, lines = (seen > 0) & (np.max(light, 0) < DARK * seen), np.bincount(ring.patch[ring.patch >= 0], minlength=ring.patches)
    out = np.zeros(ring.patches, bool)
    while True:
        more = dark & (np.bincount(a, rays * ~out[b], ring.patches) < lines / 2)
        if np.array_equal(more, out):
            return out
        out = more


def surroundings(pairs: Pairs, ring: Ring) -> np.ndarray:
    """What lies around every pair: the pairs before and after it on the same rays, those of the patches beside it, and sizes."""
    a, b, rays = pairs.inner.astype(np.int64), pairs.outer.astype(np.int64), pairs.rays.astype(float)
    x = np.stack([pairs.get(q) for q in AROUND], 1).astype(float)
    n = ring.patches

    def mean(patch, values, weight):
        total = np.bincount(patch, weight, n)
        return np.stack([np.bincount(patch, weight * v, n) for v in values.T], 1) / np.maximum(total, 1e-9)[:, None], total

    outwards, below = mean(a, x, rays)
    inwards, above = mean(b, x, rays)
    usual = (x * rays[:, None]).sum(0) / max(rays.sum(), 1.0)
    outwards[below == 0], inwards[above == 0] = usual, usual

    def further(values, out):
        moved, total = mean(a if out else b, values[b if out else a], rays)
        moved[total == 0] = values.mean(0)
        return moved

    out2, in2 = further(outwards, True), further(inwards, False)
    out3, in3 = further(out2, True), further(in2, False)
    la, lb, trust = ring.links
    i, j, w = np.r_[la, lb], np.r_[lb, la], np.r_[trust, trust]
    beside = []
    for own in (outwards, inwards):
        near, total = mean(i, own[j], w)
        near[total == 0] = own[total == 0]
        far, total = mean(i, near[j], w)
        far[total == 0] = near[total == 0]
        beside.append((near, far))
    (side_out, wide_out), (side_in, wide_in) = beside
    size = np.maximum(np.maximum(below, above), 1)
    close = np.bincount(i, w, n) / (4 * np.sqrt(size))
    k = slice(0, 2)  # gap and weight
    own, after, ahead = x[:, k], outwards[b][:, k], inwards[a][:, k]
    local = (own + after + out2[b][:, k] + out3[b][:, k] + ahead + in2[a][:, k] + in3[a][:, k]) / 7
    wide = (wide_out[a][:, k] + wide_in[b][:, k]) / 2
    parts = [
        outwards[b], inwards[a], out2[b][:, k], in2[a][:, k], side_out[a], side_in[b], wide_out[a][:, :3], wide_in[b][:, :3],
        local, own / np.maximum(local, LEAST), own / np.maximum(wide, LEAST), (own + after) / np.maximum(2 * local, LEAST), (own + ahead) / np.maximum(2 * local, LEAST),
        np.stack([np.log2(size[a]), np.log2(size[b]), rays / size[a], rays / size[b], close[a], close[b], np.log2(1 + below[b]), np.log2(1 + above[a])], 1),
    ]  # fmt: skip
    return np.concatenate(parts, 1).astype(np.float32)


@numba.njit(cache=True, nogil=True, parallel=True)
def _leaves(x, root, feature, threshold, left, right, value, base):
    """Sum of the leaves that every row of x falls into, one sum for each column of `root` (trees x classes)."""
    trees, classes = root.shape
    out = np.empty((len(x), classes), np.float64)
    for i in numba.prange(len(x)):
        for c in range(classes):
            s = base[c]
            for t in range(trees):
                k = root[t, c]
                while feature[k] >= 0:
                    k = left[k] if x[i, feature[k]] <= threshold[k] else right[k]
                s += value[k]
            out[i, c] = s
    return out


class Judge:
    """Odds of 0, 1 and 2 turns from the readings, by the boosted trees that come with the package."""

    def __init__(self, path=None):
        with resources.files("detour").joinpath("data/turns_between.npz").open("rb") if path is None else open(path, "rb") as f:
            self.trees = dict(np.load(f))
        if [str(v) for v in self.trees["names"]] != READINGS:
            raise ValueError("These trees were taught on other readings than this version takes.")

    def odds(self, pairs: Pairs, ring: Ring) -> np.ndarray:
        """One row for every pair, summing to 1."""
        t = self.trees
        x = np.c_[pairs.readings, surroundings(pairs, ring)]
        s = _leaves(x, t["root"], t["feature"], t["threshold"], t["left"], t["right"], t["value"], t["base"])
        s = np.exp(s - s.max(1, keepdims=True))
        return s / s.sum(1, keepdims=True)

    def costs(self, pairs: Pairs, odds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """What it costs, for every ray, that the outer patch lies more (`up`) or less (`down`) than 0, 1, 2 and 3 turns further out.

        The sum over the four is the negative logarithm of the odds, up to a constant. Beyond two turns nothing was taught;
        there each turn is priced like the second one of a pair with as much papyrus as is left for it.
        """
        p = np.maximum(odds, DOUBT)
        first = np.log(p[:, 0] / p[:, 1])
        second = np.maximum(np.log(p[:, 1] / p[:, 2]), first + 0.2)
        table, gaps, weights = (self.trees[k] for k in ("second_turn", "gap_steps", "weight_steps"))
        gap = np.clip(np.digitize(pairs.get("gap"), gaps) - 1, 0, len(gaps) - 2)

        def another(weight):
            return table[gap, np.clip(np.digitize(weight, weights) - 1, 0, len(weights) - 2)]

        third = np.maximum(np.maximum(another(pairs.get("weight") * 2 / 3), 1.0), second + 0.5)
        fourth = np.maximum(np.maximum(another(pairs.get("weight") / 2), 1.5), third + 0.5)
        steps = np.stack([first, second, third, fourth])
        rise, fall = np.maximum(steps, 0), np.maximum(-steps, 0)
        return np.diff(rise, axis=0, prepend=0), -np.diff(fall, axis=0, prepend=BACKWARDS)
