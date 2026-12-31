"""Rays: ways from the core of a scroll to its outside that cross every sheet as squarely as they can, whatever shape the roll was pressed into.

Let heat flow easily along the papyrus and badly from sheet to sheet, cool the core and warm the outside. The lines of equal
heat then follow the sheets, round sharp bends and through folds. A second field, which hardly changes across the sheets and
grows by 1 on the way round, tells the rays apart. No ray may run back over a sheet that it has crossed.
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numba
import numpy as np
import scipy.ndimage as ndi
import scipy.sparse as sp
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

RAYS = 1440  # rays per turn
UP = 128.0  # height between two cross-sections in which the rays are drawn; between them they are interpolated
SIDE = 160.0  # as long as the axis runs further to the side than this between two of them, one more is drawn between them,
ROW = 8.0  # down to this distance in height
KNOT = 32.0  # and between points this far from each other along a ray
START = 64.0  # distance along a ray at which it leaves the core
CORE = 60.0  # radius of the disc round the axis that is kept cold
COARSE = 1.5  # the map is read on its finest level whose voxels are at least this large
PIXELS = 8  # voxels of that level in one cell of the heat fields, along each side
PLANES = (-40.0, 0.0, 40.0)  # heights round a cross-section from which the way of the sheets is taken
LEAK = 1e-3  # how well heat flows from sheet to sheet, along a sheet it is up to 1
SLANT = 0.1  # how much rays that keep even distances count against rays that meet the sheets squarely
LEAN = 0.5  # how far a ray may lean over from squarely, as a tangent
CLOSE = 0.7  # how many rays there must be everywhere along a sheet, as a share of what there would be at even distances
PUSH = 20.0  # how hard these two conditions push at most where they can't be met, in shares of the fewest rays there may be
FIRM, STEPS = 10.0, 30  # how firmly every step towards them holds on to the last one, and how many steps are taken
AIR = 0.01  # how much a cell without clear sheet counts, as a share of one with it
ORDER = 0.3  # and how much it counts for the two conditions: rays that change places in the air miss the sheets behind it
HOLD = 1.0  # how firmly a ray stays where it is in the cross-section next to it
FIRST = 0.05  # the rays start where this many sheets lie further in
FAR = 200.0  # largest step that a sheet is thought to make from one ray to the next
BEND = np.array([-0.5, 0.5, -0.5, 0.5]), np.array([-0.5, -0.5, 0.5, 0.5])  # slope of a cell in x and y from its corners 00, 01, 10, 11
CHECK = np.array([0.5, -0.5, -0.5, 0.5])  # what the slopes do not see


def _corners(h: int, w: int) -> np.ndarray:
    a = (np.arange(h)[:, None] * (w + 1) + np.arange(w)).ravel()
    return np.stack([a, a + 1, a + w + 1, a + w + 2])


def _slope(f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Slope in y and x of every cell."""
    a, b, c, d = f[:-1, :-1], f[:-1, 1:], f[1:, :-1], f[1:, 1:]
    return (c - a + d - b) / 2, (b - a + d - c) / 2


def _flow(ny, nx, along, across) -> np.ndarray:
    """What the four corners of every cell do to each other when heat flows `along` the direction (ny, nx) and `across` it.

    One slope for each cell, taken from all its corners, keeps heat that flows along the sheets from leaking across them whatever
    way they run on the grid (Günter and others, Journal of Computational Physics 209, 2005).
    """
    bx, by = BEND
    xx, yy, xy = (v.ravel() for v in (across + (along - across) * nx * nx, across + (along - across) * ny * ny, (along - across) * nx * ny))
    pairs = (np.multiply.outer(p, q)[..., None] for p, q in ((bx, bx), (by, by), (bx, by), (by, bx), (CHECK, CHECK)))
    a, b, c, d, e = pairs
    return a * xx + b * yy + (c + d) * xy + e * np.broadcast_to(across, nx.shape).ravel()


def _balance(flow, corners, held, value, pull=0.0):
    """Solves for the field at the corners of the cells that is in balance under a load. It is `value` where `held`; `pull` ties a corner to nothing."""
    n, shape = held.size, held.shape
    rows, cols = np.repeat(corners, 4, 0), np.tile(corners, (4, 1))
    used = flow.any((0, 1))
    touched = np.zeros(n, bool)
    touched[corners[:, used]] = True
    free = np.flatnonzero(touched & ~held.ravel())
    number = np.full(n, -1, np.int32)
    number[free] = np.arange(len(free), dtype=np.int32)
    r, c, v = number[rows[:, used]].ravel(), number[cols[:, used]].ravel(), flow.reshape(16, -1)[:, used].ravel()
    known = np.where(held, value, 0.0).ravel()
    q = (r >= 0) & (c < 0)
    given = np.bincount(r[q], v[q] * known[cols[:, used].ravel()[q]], len(free))
    q = (r >= 0) & (c >= 0)
    m = sp.csc_matrix((v[q], (r[q], c[q])), (len(free), len(free)))
    if np.any(pull):
        m = m + sp.diags(np.broadcast_to(np.asarray(pull, float).ravel(), (n,))[free])
    solver = splu(m.tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options={"SymmetricMode": True})

    def under(load=0.0) -> np.ndarray:
        out = np.where(held, value, np.nan).ravel()
        out[free] = solver.solve(np.broadcast_to(np.asarray(load, float).ravel(), (n,))[free] - given)
        return out.reshape(shape)

    return under


def _allowed(lean, turn, least):
    """The slopes nearest to these, across the sheets and along them, with which a ray leans over by no more than `LEAN` and has the next one near."""
    more, size = turn - least, 1 + LEAN * LEAN
    fine = np.abs(lean) <= LEAN * more
    more = np.where(fine, more, np.maximum(LEAN * np.abs(lean) + more, 0.0) / size)
    return np.where(fine, lean, np.sign(lean) * LEAN * more), more + least


@dataclass
class Section:
    """A cross-section of the map in cells of `size` units: which way the sheets run in each, how clearly, and how much sheet it holds."""

    top: float  # y and x of its first corner
    left: float
    size: float
    ty: np.ndarray
    tx: np.ndarray
    clear: np.ndarray
    sheet: np.ndarray  # length of sheet in every cell, in cells

    @classmethod
    def of(cls, images, top: float, left: float, size: float, pixels: int = PIXELS) -> "Section":
        """`images` are planes of the map near one height, whose sides are multiples of `pixels`, the voxels along a side of a cell."""
        _, h, w = images.shape
        h, w = h // pixels, w // pixels
        total = np.zeros((4, h, w))
        for image in images:
            image = image.astype(np.float32) / 255
            gy, gx = ndi.gaussian_filter(image, 1.5, (1, 0)), ndi.gaussian_filter(image, 1.5, (0, 1))
            near = ndi.gaussian_filter(image, 0.7)
            edge = np.hypot(np.diff(near, axis=0, append=0), np.diff(near, axis=1, append=0))
            for k, v in enumerate((gy * gy, gx * gx, gy * gx, edge)):
                total[k] += v.reshape(h, pixels, w, pixels).mean((1, 3)) / len(images)
        yy, xx, yx = (ndi.gaussian_filter(v, 1.0) for v in total[:3])
        size2, whole = np.hypot(xx - yy, 2 * yx), xx + yy
        some = whole > 0.05 * whole.max(initial=0)
        usual = np.median(whole[some]) if some.any() else 1.0
        clear = size2 / np.maximum(whole, 1e-12) * np.minimum(4 * whole / usual, 1)
        normal = 0.5 * np.arctan2(2 * yx, xx - yy)
        return cls(top, left, size, np.cos(normal), -np.sin(normal), clear, total[3] * pixels / 2)

    def corner(self, y, x):
        """A point in cells, counted from the first corner."""
        return (np.asarray(y) - self.top) / self.size, (np.asarray(x) - self.left) / self.size

    def heat(self, y: float, x: float, far: float) -> np.ndarray:
        """0 on the disc round (y, x), 1 from `far` on, and in between as the sheets lead it."""
        h, w = self.clear.shape
        (cy, cx), (i, j) = self.corner(y, x), np.ogrid[: h + 1, : w + 1]
        apart = np.hypot(i - cy, j - cx) * self.size
        outside = apart >= far
        held = outside | (apart <= max(CORE, 0.8 * self.size))
        return _balance(_flow(self.ty, self.tx, LEAK + self.clear**2, LEAK), _corners(h, w), held, np.where(outside, 1.0, 0.0))()

    def lines(self, heat: np.ndarray, bins: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Some values of the heat, between which of them every cell lies (-1 for none), and how long a line of equal heat is there, in cells."""
        middle = (heat[:-1, :-1] + heat[:-1, 1:] + heat[1:, :-1] + heat[1:, 1:]).ravel() / 4
        level = np.unique(np.quantile(middle[(middle > 0) & (middle < 1)], np.linspace(0, 1, bins + 1)))
        at = np.digitize(middle, level) - 1
        at[(at >= len(level) - 1) | (middle >= 1)] = -1
        q = at >= 0
        return level, at, np.bincount(at[q], np.hypot(*_slope(heat)).ravel()[q], len(level) - 1) / np.diff(level)

    def sheets_within(self, heat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Some values of the heat, and how many sheets lie further in than each: the length of sheet between two lines of equal heat over that of the lines."""
        level, at, line = self.lines(heat, 500)
        length = np.bincount(at[at >= 0], self.sheet.ravel()[at >= 0], len(level) - 1)
        return level, np.r_[0, np.cumsum(length / np.maximum(line, 1.0))]

    def angle(self, y: float, x: float) -> np.ndarray:
        """The plain angle of every corner seen from the axis, as a share of a turn from x towards y."""
        h, w = self.clear.shape
        cy, cx = self.corner(y, x)
        i, j = np.ogrid[: h + 1, : w + 1]
        return np.arctan2(i - cy, j - cx) / (2 * np.pi) % 1.0

    def round(self, heat: np.ndarray, start: float, y: float, x: float, far: float, before: tuple | None = None) -> np.ndarray:
        """Which ray every corner lies on, as a share of a turn from x towards y; NaN further in than `start` and beyond `far`.

        Rays that meet the sheets squarely run together where a sheet bends one way and apart where it bends the other way. Rays at
        even distances run along the sheets there, or even back over them. The field weighs one against the other, under two
        conditions: no ray leans over by more than `LEAN`, and none is left far from the next one. They are met by turns with the
        balance of the field (alternating directions, Boyd and others 2011). They hold in the air and in crushed sheet too, or rays
        change places there. In the slit at the core of a flattened roll they can't be met, so cells without sheet count for less
        and the push of the conditions has a limit: else it grows without end there and bends all rays around. `before` holds this
        field in the cross-section next to this one, on the same corners, y and x of the axis there, and how far away in height it is.
        """
        h, w = self.clear.shape
        cy, cx = self.corner(y, x)
        i, j = np.ogrid[:h, :w]
        top = np.maximum(np.maximum(heat[:-1, :-1], heat[:-1, 1:]), np.maximum(heat[1:, :-1], heat[1:, 1:]))
        used = (top > start) & (np.hypot(i + 0.5 - cy, j + 0.5 - cx) * self.size < far)
        gy, gx = _slope(heat.astype(float))
        steep = np.maximum(np.hypot(gy, gx), 1e-300)
        gy, gx = (gy / steep).ravel(), (gx / steep).ravel()
        area = np.searchsorted(np.sort(top[used]), top) + 1.0  # cells further in: rays shall keep even distances most of all far out
        paper = np.clip(ndi.gaussian_filter(self.sheet, 0.7) / 0.15, 0, 1) * np.clip(self.clear / 0.5, 0, 1)
        weight = np.where(used, area / used.sum(), 0.0)
        weight, firm = (weight * np.maximum(paper, AIR)).ravel(), FIRM * (weight * np.maximum(paper, ORDER)).ravel()
        _, at, line = self.lines(heat, 200)
        least = np.where(at >= 0, CLOSE / np.maximum(ndi.gaussian_filter1d(line, 2, mode="nearest"), 1.0)[at], 0.0)
        flow, corners = _flow(gy, gx, weight + firm, SLANT * weight + firm), _corners(h, w)
        over = ((i == int(np.floor(cy))) & (j + 0.5 > cx) & used).ravel()  # the cells where a turn ends and the next begins
        shift = np.zeros((4, h * w))
        shift[2:, over] = 1.0
        load = -np.bincount(corners.ravel(), np.einsum("ijc,jc->ic", flow, shift).ravel(), heat.size)
        angle, held = self.angle(y, x), np.zeros(heat.shape, bool)
        if before is None:
            held.ravel()[corners[0, np.flatnonzero(used)[-1]]] = True
            under = _balance(flow, corners, held, np.zeros(heat.shape))
        else:
            known = np.isfinite(before[0])
            value = np.where(known, before[0], 0.0) + np.round(angle - self.angle(*before[1]))  # the turn ends elsewhere there
            share = np.bincount(corners.ravel(), np.tile(weight / 4, 4), held.size).reshape(held.shape)
            pull = np.where(known, HOLD * share * (self.size / before[2]) ** 2, 0.0)
            under, load = _balance(flow, corners, held, 0.0, pull), load + (pull * value).ravel()

        (bx, by), wish, owed = BEND, np.zeros((2, h * w)), np.zeros((2, h * w))  # slopes across the sheets and along them
        for _ in range(STEPS):
            lean, turn = firm * (wish - owed)
            push = np.multiply.outer(by, lean * gy + turn * gx) + np.multiply.outer(bx, lean * gx - turn * gy)
            out = under(load + np.bincount(corners.ravel(), push.ravel(), heat.size))
            at_corners = np.nan_to_num(out).ravel()[corners] + shift
            dy, dx = by @ at_corners, bx @ at_corners
            slopes = np.stack([dy * gy + dx * gx, dy * gx - dx * gy]) + owed
            owed = slopes - np.stack(_allowed(*slopes, least))
            owed *= np.minimum(1, PUSH * least / np.maximum(np.hypot(*owed), 1e-300))
            wish = slopes - owed
        if before is None:
            out -= np.angle(np.exp(2j * np.pi * (out - angle)[np.isfinite(out)]).mean()) / (2 * np.pi)
        return out

    def rays(self, ray: np.ndarray, heat: np.ndarray, start: float, y: float, x: float, far: float, knots: int) -> tuple[np.ndarray, int]:
        """The points of every ray (rays x knots x (y, x)), and how many knots are needed to hold all sheets."""
        cy, cx = self.corner(y, x)
        a = np.arange(8 * RAYS) / (8 * RAYS) * 2 * np.pi
        rim = np.c_[cy + np.sin(a) * (far / self.size - 1.5), cx + np.cos(a) * (far / self.size - 1.5)]
        first = _on_rim(ray, rim)
        way, ends = _trace(ray, heat, first, start, knots, KNOT / self.size, 0.25)
        seen = ndi.maximum_filter(self.sheet > 0.05, 3)
        p = np.clip(way.astype(int), 0, np.array(seen.shape) - 1)
        met = seen[p[..., 0], p[..., 1]] & (np.arange(knots) < ends[:, None])
        last = knots - met[:, ::-1].argmax(1)
        return way * self.size + np.array([self.top, self.left]), int(last[met.any(1)].max(initial=int(START / KNOT) + 1)) + 3


@numba.njit(cache=True, nogil=True)
def _bilinear(f, y, x):
    i, j = int(y), int(x)
    u, v = y - i, x - j
    return (f[i, j] * (1 - v) + f[i, j + 1] * v) * (1 - u) + (f[i + 1, j] * (1 - v) + f[i + 1, j + 1] * v) * u


@numba.njit(cache=True, nogil=True)
def _inwards(ray, heat, y, x, share, start, step, out, limit):
    """Follows the line where `ray` is `share` from (y, x) inwards to where the heat is `start`, and leaves out every part that leads back outwards.

    The points go to `out`. Their number is returned, 0 if the line is not there after `limit` steps: in a narrow bend it can go round for ever.
    """
    h, w = ray.shape[0] - 1, ray.shape[1] - 1
    n, least = 0, np.inf
    for _ in range(limit):
        i, j = int(y), int(x)
        a = ray[i, j]
        b, c, d = ray[i, j + 1], ray[i + 1, j], ray[i + 1, j + 1]
        gy = gx = 0.0
        size = 1.0
        if not np.isnan(a + b + c + d):
            b, c, d = b - np.round(b - a), c - np.round(c - a), d - np.round(d - a)
            u, v = y - i, x - j
            gy, gx = (c - a) * (1 - v) + (d - b) * v, (b - a) * (1 - u) + (d - c) * u
            size = max(np.hypot(gy, gx), 1e-12)
            off = share - ((a * (1 - v) + b * v) * (1 - u) + (c * (1 - v) + d * v) * u)
            off = min(max((off - np.round(off)) / size, -step), step)
            y, x = y + off * gy / size, x + off * gx / size
            if not (0 <= y < h and 0 <= x < w):
                return 0
        warm = _bilinear(heat, y, x)
        if warm < least:
            out[n, 0], out[n, 1] = y, x
            n += 1
            if warm <= start:
                low, high = 0.0, 1.0
                for _ in range(20 if n > 1 else 0):
                    f = (low + high) / 2
                    y, x = out[n - 2, 0] * (1 - f) + out[n - 1, 0] * f, out[n - 2, 1] * (1 - f) + out[n - 1, 1] * f
                    low, high = (f, high) if _bilinear(heat, y, x) > start else (low, f)
                out[n - 1, 0], out[n - 1, 1] = y, x
                return n if n > 1 else 0
            least = warm
        y, x = y + step * gx / size, x - step * gy / size
        if not (0 <= y < h and 0 <= x < w) or gy == gx == 0.0:
            return 0
    return 0


def _on_rim(ray: np.ndarray, rim: np.ndarray) -> np.ndarray:
    """Where on the outer rim, given by many points in order, every ray begins."""
    i, j = rim.astype(int).T
    u, v = (rim - np.c_[i, j]).T
    a = ray[i, j]
    b, c, d = (w - np.round(w - a) for w in (ray[i, j + 1], ray[i + 1, j], ray[i + 1, j + 1]))
    share = (a * (1 - v) + b * v) * (1 - u) + (c * (1 - v) + d * v) * u
    share = np.unwrap(share, period=1.0)
    share = np.maximum.accumulate(np.r_[share - 1, share, share + 1]) + np.arange(3 * len(rim)) * 1e-12
    want = np.arange(RAYS) / RAYS
    want += np.ceil(share[len(rim)] - want)
    at = np.interp(want, share, np.arange(-len(rim), 2 * len(rim)))
    q = np.floor(at).astype(int)
    f = (at - q)[:, None]
    return rim[q % len(rim)] * (1 - f) + rim[(q + 1) % len(rim)] * f


@numba.njit(cache=True, nogil=True)
def _trace(ray, heat, first, start, knots, gap, step):
    """The points of every ray, `gap` apart from the core outwards, in cells, and how many of them lie before its end.

    A ray that does not get to the core is laid between the next ones on both sides that do.
    """
    rays = len(first)
    way, ends = np.empty((rays, knots, 2), np.float32), np.zeros(rays, np.int32)
    path = np.empty((int(40 * ray.shape[0] / step), 2))
    for q in range(rays):
        n = _inwards(ray, heat, first[q, 0], first[q, 1], q / rays, start, step, path, len(path))
        if n == 0:
            continue
        path[:n] = path[:n][::-1].copy()
        k, gone = int(START / KNOT), 0.0
        s = min(4, n - 1)
        dy, dx = path[s, 0] - path[0, 0], path[s, 1] - path[0, 1]
        size = max(np.hypot(dy, dx), 1e-9)
        dy, dx = dy / size, dx / size
        for m in range(k + 1):
            way[q, m, 0], way[q, m, 1] = path[0, 0] - (k - m) * gap * dy, path[0, 1] - (k - m) * gap * dx
        m, need = k + 1, gap
        for p in range(1, n):
            dy, dx = path[p, 0] - path[p - 1, 0], path[p, 1] - path[p - 1, 1]
            size = np.hypot(dy, dx)
            while m < knots and gone + size >= need:
                f = (need - gone) / size
                way[q, m, 0], way[q, m, 1] = path[p - 1, 0] + f * dy, path[p - 1, 1] + f * dx
                m, need = m + 1, need + gap
            gone += size
        ends[q] = m
        dy, dx = way[q, m - 1, 0] - way[q, m - 2, 0], way[q, m - 1, 1] - way[q, m - 2, 1]
        for e in range(m, knots):
            way[q, e, 0], way[q, e, 1] = way[q, e - 1, 0] + dy, way[q, e - 1, 1] + dx
    there = np.flatnonzero(ends)
    for q in np.flatnonzero(ends == 0) if len(there) else there:
        i = np.searchsorted(there, q)
        a, b = there[i - 1], there[i % len(there)]
        f = np.float32((q - a) % rays / max((b - a) % rays, 1))
        way[q], ends[q] = way[a] * (1 - f) + way[b] * f, min(ends[a], ends[b])
    return way, ends


@numba.njit(cache=True, nogil=True)
def _place(way, k, f, ray, r, out):
    """Points at distances r along rays, between cross-sections k and k + 1 at share f of the way up, NaN where r is."""
    last = way.shape[2] - 2
    for q in range(len(r)):
        if np.isnan(r[q]):
            out[q] = np.nan
            continue
        x = r[q] / KNOT
        m = min(int(x), last)
        x -= m
        above = min(k[q] + 1, len(way) - 1)
        for d in range(2):
            low = way[k[q], ray[q], m, d] * (1 - x) + way[k[q], ray[q], m + 1, d] * x
            high = way[above, ray[q], m, d] * (1 - x) + way[above, ray[q], m + 1, d] * x
            out[q, d] = low * (1 - f[q]) + high * f[q]


@numba.njit(cache=True, nogil=True, inline="always")
def _spot(ray, r, last):
    """The point at distance r along one ray, and the direction of the ray there."""
    out = np.empty(4)
    for q in range(3):
        x = min(max(r + (q - 1) * KNOT / 2, 0.0) / KNOT, last + 1.0 - 1e-9)
        m = int(x)
        x -= m
        y, x = ray[m, 0] * (1 - x) + ray[m + 1, 0] * x, ray[m, 1] * (1 - x) + ray[m + 1, 1] * x
        if q == 0:
            out[2], out[3] = -y, -x
        elif q == 1:
            out[0], out[1] = y, x
        else:
            out[2] += y
            out[3] += x
    size = max(np.hypot(out[2], out[3]), 1e-9)
    out[2] /= size
    out[3] /= size
    return out


@numba.njit(cache=True, nogil=True)
def _further(ray, other, out):
    """How much further along the `other` ray a sheet lies that both meet squarely, for a sheet at every point of `ray`."""
    last, gone = len(ray) - 2, 0.0
    for m in range(len(ray)):
        a = _spot(ray, m * KNOT, last)
        for _ in range(30):
            b = _spot(other, m * KNOT + gone, last)
            y, x = a[2] + b[2], a[3] + b[3]
            off = ((a[0] - b[0]) * y + (a[1] - b[1]) * x) / max(np.hypot(y, x), 1e-9)
            gone = min(max(gone + min(max(0.9 * off, -8.0), 8.0), -FAR), FAR)
            if abs(off) < 0.01:
                break
        out[m] = gone


@numba.njit(cache=True, nogil=True, parallel=True)
def _steps(way):
    """The same for all rays of some cross-sections, to the next ray and to the same ray in the cross-section above."""
    sections, rays, points = way.shape[:3]
    beside, above = np.zeros((sections, rays, points), np.float32), np.zeros((sections, rays, points), np.float32)
    for q in numba.prange(sections * rays):
        k, j = q // rays, q % rays
        _further(way[k, j], way[k, (j + 1) % rays], beside[k, j])
        if k + 1 < sections:
            _further(way[k, j], way[k + 1, j], above[k, j])
    return beside, above


@numba.njit(cache=True, nogil=True, parallel=True)
def _ahead(radius, start, k, f, rise, beside, above, out):
    rays, last = beside.shape[1], beside.shape[2] - 2
    for i in numba.prange(len(k)):
        low, high = k[i], min(k[i] + 1, len(beside) - 1)
        for j in range(rays):
            for c in range(start[i * rays + j], start[i * rays + j + 1]):
                x = radius[c] / KNOT
                m = min(int(x), last)
                x -= m
                a = beside[low, j, m] * (1 - x) + beside[low, j, m + 1] * x
                b = beside[high, j, m] * (1 - x) + beside[high, j, m + 1] * x
                out[0, c] = radius[c] + a * (1 - f[i]) + b * f[i]
                out[1, c] = radius[c] + rise[i] * (above[low, j, m] * (1 - x) + above[low, j, m + 1] * x)


@dataclass
class Rays:
    """Where every ray runs: points `KNOT` units apart from the core outwards, in some cross-sections, and in between by interpolation."""

    heights: np.ndarray  # of the cross-sections
    way: np.ndarray  # cross-sections x rays x points x (y, x)

    @property
    def length(self) -> float:
        return (self.way.shape[2] - 1) * KNOT

    def _between(self, z):
        """The cross-section below every height, and how far up to the next one it lies."""
        k = np.clip(np.searchsorted(self.heights, z, side="right") - 1, 0, max(len(self.heights) - 2, 0))
        above = np.minimum(k + 1, len(self.heights) - 1)
        return k, np.clip((z - self.heights[k]) / np.maximum(self.heights[above] - self.heights[k], 1e-9), 0, 1)

    def at(self, heights, rays=slice(None)) -> np.ndarray:
        """All points of some rays at some heights: heights x rays x points x (y, x)."""
        k, f = self._between(np.atleast_1d(np.asarray(heights, float)))
        f = f[:, None, None, None].astype(np.float32)
        return self.way[k][:, rays] * (1 - f) + self.way[np.minimum(k + 1, len(self.heights) - 1)][:, rays] * f

    def place(self, z, ray, r) -> np.ndarray:
        """The points (y, x) at heights z and distances r along rays, for any shapes that fit together; NaN where r is."""
        z, ray, r = np.broadcast_arrays(np.asarray(z, float), np.asarray(ray), np.asarray(r, float))
        k, f = self._between(z.ravel())
        out = np.empty((r.size, 2))
        _place(self.way, k, f, ray.ravel(), r.ravel(), out)
        return out.reshape(*r.shape, 2)

    def ahead(self, heights, start, radius) -> np.ndarray:
        """Where the sheets that cross the rays of some rows at distances `radius` cross the next ray, and the same ray one row higher.

        `start` says where the crossings of every ray begin, row by row. The sheets are taken to run squarely to the rays and straight up.
        Two rays that bend side by side are not equally long from one sheet to the next, so the distances differ, in crushed
        rolls often by more than half of what lies between two sheets.
        """
        k, f = self._between(heights)
        part, first = self.way[k.min() : k.max() + 2], k - k.min()
        rise = np.diff(heights, append=heights[-1:]) / np.diff(self.heights, append=np.inf)[k]
        out = np.empty((2, len(radius)), np.float32)
        _ahead(radius, start, first, f, rise, *_steps(part), out)
        return out


@numba.njit(cache=True, nogil=True, inline="always")
def _knot(way, k, f, ray, m, d):
    """One coordinate of point m of a ray at share f of the way from cross-section k to the next."""
    above, ray = min(k + 1, len(way) - 1), ray % way.shape[1]
    return way[k, ray, m, d] * (1 - f) + way[above, ray, m, d] * f


@numba.njit(cache=True, nogil=True)
def _in_cell(way, k, f, ray, m, y, x):
    """Where a point lies in the cell between two rays and between points m and m + 1 of them: its shares of the way to the next ray and outwards.

    Within the cell both are between 0 and 1. For a point outside they show in which direction it lies.
    """
    ay, ax = _knot(way, k, f, ray, m, 0), _knot(way, k, f, ray, m, 1)
    by, bx = _knot(way, k, f, ray + 1, m, 0) - ay, _knot(way, k, f, ray + 1, m, 1) - ax
    cy, cx = _knot(way, k, f, ray, m + 1, 0) - ay, _knot(way, k, f, ray, m + 1, 1) - ax
    dy, dx = _knot(way, k, f, ray + 1, m + 1, 0) - ay - by - cy, _knot(way, k, f, ray + 1, m + 1, 1) - ax - bx - cx
    y, x, u, v = y - ay, x - ax, 0.5, 0.5
    for _ in range(4):
        oy, ox = y - (by * u + cy * v + dy * u * v), x - (bx * u + cx * v + dx * u * v)
        uy, ux, vy, vx = by + dy * v, bx + dx * v, cy + dy * u, cx + dx * u
        det = uy * vx - ux * vy
        if abs(det) < 1e-6:
            break
        u += min(max((oy * vx - ox * vy) / det, -3.0), 3.0)
        v += min(max((uy * ox - ux * oy) / det, -3.0), 3.0)
    return u, v


@numba.njit(cache=True, nogil=True)
def _find(points, first, way, k, f, near, ray, r):
    """Follows every path from cell to cell, beginning at the point of a ray that is `near` its first point. NaN from where the way is lost."""
    knots = way.shape[2]
    for q in range(len(first) - 1):
        j, m = near[q] // knots, min(near[q] % knots, knots - 2)
        for p in range(first[q], first[q + 1]):
            found = False
            for _ in range(80):
                u, v = _in_cell(way, k[p], f[p], j, m, points[p, 1], points[p, 2])
                beside = -1e-3 <= u <= 1.001
                if beside and -1e-3 <= v <= 1.001:
                    found = True
                    break
                aside, on = int(min(max(np.floor(u), -6.0), 6.0)), min(max(m + int(min(max(np.floor(v), -3.0), 3.0)), 0), knots - 2)
                if aside == 0 and on == m:  # before the first point of the ray or beyond its last one
                    found = beside
                    break
                j, m = j + aside, on
            if not found:
                ray[p : first[q + 1]] = np.nan
                r[p : first[q + 1]] = np.nan
                break
            ray[p], r[p] = j + u, (m + v) * KNOT


class Finder:
    """Finds the rays that points in space lie on, the reverse of `Rays.place`, between two heights."""

    def __init__(self, rays: "Rays", low: float, high: float):
        self.rays = rays
        (self.lowest, top), _ = rays._between(np.array([low, high], float))
        top = min(top + 1, len(rays.way) - 1)
        self.trees = [cKDTree(rays.way[k].reshape(-1, 2)) for k in range(self.lowest, top + 1)]

    def find(self, points: np.ndarray, first: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The ray, with a fraction, and the distance along it for every point (z, y, x) of some paths; `first` says where each path begins.

        The rays are counted on over the last one, so that a path which passes ray 0 makes no step there. Both are NaN from where a
        path leaves the rays.
        """
        k, f = self.rays._between(points[:, 0].astype(float))
        begin = first[:-1]
        section = np.clip(k[begin] + (f[begin] > 0.5), self.lowest, self.lowest + len(self.trees) - 1)
        near = np.zeros(len(begin), np.int64)
        for at in np.unique(section):
            here = section == at
            near[here] = self.trees[at - self.lowest].query(points[begin[here], 1:])[1]
        ray, r = np.empty(len(points)), np.empty(len(points))
        _find(points, first, self.rays.way, k, f, near, ray, r)
        return ray, r


def straight_rays(axis, low: float, high: float, length: float) -> Rays:
    """Rays that run straight out from the axis at even angles."""
    heights = _sections(axis, low, high)
    angle, r = np.arange(RAYS) / RAYS * 2 * np.pi, np.arange(0, length + 2 * KNOT, KNOT)
    fan = np.stack([np.sin(angle)[:, None] * r, np.cos(angle)[:, None] * r], -1)
    return Rays(heights, (axis.at(heights)[:, None, None, ::-1] + fan).astype(np.float32))


def _sections(axis, low: float, high: float) -> np.ndarray:
    """Heights of the cross-sections between two heights: the faster the axis runs to the side, the closer together."""
    rows, count = int(UP / ROW), int(np.ceil((high - low) / UP - 1e-6))
    path = np.hypot(*np.diff(axis.at(low + ROW * np.arange(count * rows + 1)), axis=0).T)
    at, run = np.arange(0, len(path) + 1, rows), np.r_[0, np.cumsum(path)]
    while len(far := np.flatnonzero((np.diff(run[at]) > SIDE) & (np.diff(at) > 1))):
        at = np.sort(np.r_[at, (at[far] + at[far + 1]) // 2])
    return low + ROW * at


def draw_rays(view, axis, low: float, high: float, far: float, workers: int = 2) -> Rays:
    """Rays for all heights between two, drawn in the map seen by `view`, whose papyrus lies within `far` of the axis."""
    while view.size < COARSE and (coarser := view.coarser()):
        view = coarser
    heights = _sections(axis, low, high)
    centre = axis.at(heights)[:, ::-1]
    size, wide = PIXELS * view.size, far * 1.05
    corner = np.floor(((centre.min(0) - wide) / view.size - view.half) / PIXELS - 2).astype(int) * PIXELS
    cells = (np.ceil(((centre.max(0) + wide) / view.size - view.half - corner) / PIXELS) + 2).astype(int)
    top, left = (corner + view.half - 0.5) * view.size  # the first corner of the first voxel

    def warm(k):
        z = np.floor((heights[k] + np.array(PLANES)) / view.size - view.half + 0.5).astype(int)
        planes = np.unique(np.clip(z, 0, view.shape[0] - 1))
        box = ((0, 0), *((int(a), int(a + n * PIXELS)) for a, n in zip(corner, cells)))
        section = Section.of(view.read(box, planes=planes), top, left, size)
        heat = section.heat(*centre[k], wide)
        level, within = section.sheets_within(heat)
        return section, heat.astype(np.float32), float(np.interp(FIRST, within, level)), float(within[-1])

    with ThreadPoolExecutor(workers) as pool:
        done = list(pool.map(warm, range(len(heights))))
    knots, middle = int(2.5 * far / KNOT), len(heights) // 2
    ways, needed = [None] * len(heights), [0] * len(heights)

    def lead(order, before):
        for k in order:
            section, heat, start, _ = done[k]
            near = before and (*before[:2], abs(heights[k] - before[2]))
            ray = section.round(heat, start, *centre[k], wide, near)
            ways[k], needed[k] = section.rays(ray, heat, start, *centre[k], wide, knots)
            before = ray, centre[k], heights[k]
        return before

    first = lead([middle], None)
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(lead, (range(middle + 1, len(heights)), range(middle - 1, -1, -1)), (first, first)))
    return Rays(heights, np.stack([w[:, : max(needed)] for w in ways]).astype(np.float32))
