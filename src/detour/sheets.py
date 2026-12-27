"""Clean sheets from numbered lines: one radius for every turn, row and ray, small holes filled, cut wherever a sheet would jump.

All arrays are turns x rows x rays and hold NaN where nothing is kept. The papyrus goes on over the end of a turn: turn t at
the last ray is followed at ray 0 by turn t + `seam`, which is t - 1 where the roll winds inwards as the angle grows. A sheet
does not lie equally far along neighbouring rays, so points are compared after each has been taken along the way that the
sheet should run there.
"""

from dataclasses import dataclass

import numba
import numpy as np

from .lines import Lines

NEAR = 6.0  # a line this far from the smooth surface of its turn is not used, in units
JUMP = 4.0  # a step that neither the rays nor the sheet around it explain by more than this is a jump, in units
APART = 2.0  # least distance of two turns on one ray, in units
HOLE = (6, 10)  # holes of fewer rows or rays than this are filled
SMOOTH = ((5, 8, 25), (3, 5, 12), (2, 4, 8))  # rows and rays to either side, and least number of lines, of the medians
WIDER = 10  # rays that are added on both sides of a turn, enough for all of these


def widen(sheet: np.ndarray, rays: int = WIDER, seam: int = -1) -> np.ndarray:
    """`rays` more rays on both sides, taken from the turns that the papyrus goes on as there."""
    none = np.full_like(sheet[:1], np.nan)
    further_in, further_out = np.concatenate([none, sheet[:-1]]), np.concatenate([sheet[1:], none])
    after, ahead = (further_in, further_out) if seam < 0 else (further_out, further_in)
    return np.concatenate([ahead[..., -rays:], sheet, after[..., :rays]], -1)


@numba.njit(cache=True, nogil=True)
def _from_nearest(step):
    """Gives every turn that has no step on a ray that of the nearest turn that has one there, and 0 where none has."""
    turns, cells = step.shape
    for c in range(cells):
        last = -1
        for t in range(turns + 1):
            if t < turns and np.isnan(step[t, c]):
                continue
            for q in range(last + 1, t):
                near = last if last >= 0 and (t == turns or q - last <= t - q) else t
                step[q, c] = step[near, c] if near < turns else 0.0
            last = t


@numba.njit(cache=True, nogil=True)
def _innermost(start, turn, pick):
    """The first line of every turn on every ray: the writing is on the inner side, and a split sheet shows a second line."""
    for c in range(len(start) - 1):
        for q in range(start[c + 1] - 1, start[c] - 1, -1):
            if 0 <= turn[q] < len(pick):
                pick[turn[q], c] = q


def _picked(values, pick, shape):
    """The values of the lines that were picked, NaN where none was."""
    return np.where(pick >= 0, values[pick], np.float32(np.nan)).reshape(shape)


@dataclass
class Course:
    """How the turns should run: how far out each gets from the first ray to every other, and from the first row to every other.

    Both are turns x rows x rays with `WIDER` more rays on both sides.
    """

    along: np.ndarray
    up: np.ndarray

    @classmethod
    def of(cls, lines: Lines, turn: np.ndarray, ahead: np.ndarray, turns: int, seam: int) -> "Course":
        """From the turn of every line and `ahead`, where its sheet should cross the next ray and the next row."""
        pick = np.full((turns, lines.count.size), -1, np.int32)
        _innermost(lines.start, turn, pick)
        whole = []
        for place, axis in zip(ahead, (2, 1)):
            step = _picked(place - lines.radius, pick, (turns, -1))
            _from_nearest(step)
            step = np.roll(widen(step.reshape(turns, *lines.count.shape), WIDER, seam), 1, axis)
            step[(slice(None),) * axis + (0,)] = 0
            whole.append(np.cumsum(np.nan_to_num(step, copy=False), axis, out=step))
        return cls(*whole)


@numba.njit(cache=True, nogil=True)
def _nearest(start, radius, turn, smooth, pick, near):
    """The line of every turn and ray that lies nearest to the smooth surface, if it is near enough."""
    pick[:] = -1
    for c in range(len(start) - 1):
        for q in range(start[c], start[c + 1]):
            t = turn[q]
            if 0 <= t < len(smooth):
                d = abs(radius[q] - smooth[t, c])
                if d <= near and not (pick[t, c] >= 0 and abs(radius[pick[t, c]] - smooth[t, c]) <= d):
                    pick[t, c] = q


@numba.njit(cache=True, nogil=True, parallel=True)
def _medians(wide, along, up, high, long, least):
    """The middle of what the points around every place say about it, each taken there along the course of the sheet."""
    turns, rows, rays = wide.shape
    rays -= 2 * WIDER
    out = np.full((turns, rows, rays), np.nan, np.float32)
    for t in numba.prange(turns):
        seen = np.empty((2 * high + 1) * (2 * long + 1), np.float32)
        for i in range(rows):
            for j in range(WIDER, WIDER + rays):
                m = 0
                for y in range(max(i - high, 0), min(i + high + 1, rows)):
                    way = along[t, y, j] - up[t, y, j] + up[t, i, j]
                    for x in range(j - long, j + long + 1):
                        v = wide[t, y, x]
                        if not np.isnan(v):
                            seen[m] = v - along[t, y, x] + way
                            m += 1
                if m >= least:
                    out[t, i, j - WIDER] = np.median(seen[:m])
    return out


@numba.njit(cache=True, nogil=True, inline="always")
def _gap(wide, course, t, i, x, di, dx, most):
    """The course of the sheet across a hole of fewer than `most` points at (i, x), in one direction: value and trust (0 where it is wider)."""
    rows, rays = wide.shape[1:]
    low = high = 0
    for q in range(1, most + 1):
        y, z = i - q * di, x - q * dx
        if y < 0 or z < 0:
            break
        if not np.isnan(wide[t, y, z]):
            low = q
            break
    for q in range(1, most + 1 - low):
        y, z = i + q * di, x + q * dx
        if y >= rows or z >= rays:
            break
        if not np.isnan(wide[t, y, z]):
            high = q
            break
    if not (low and high):
        return 0.0, 0.0
    a = wide[t, i - low * di, x - low * dx] - course[t, i - low * di, x - low * dx]
    b = wide[t, i + high * di, x + high * dx] - course[t, i + high * di, x + high * dx]
    return course[t, i, x] + (a * high + b * low) / (low + high), 1.0 / (low + high)


@numba.njit(cache=True, nogil=True, parallel=True)
def _filled(wide, along, up, high, long):
    turns, rows, rays = wide.shape
    rays -= 2 * WIDER
    out = wide[:, :, WIDER : WIDER + rays].copy()
    for t in numba.prange(turns):
        for i in range(rows):
            for j in range(rays):
                if not np.isnan(out[t, i, j]):
                    continue
                a, p = _gap(wide, along, t, i, j + WIDER, 0, 1, long)
                b, q = _gap(wide, up, t, i, j + WIDER, 1, 0, high)
                if p + q > 0:
                    out[t, i, j] = (a * p + b * q) / (p + q)
    return out


@numba.njit(cache=True, nogil=True)
def _in_order(sheet, least):
    """Drops points that do not lie outside the turn below them, and says how many."""
    turns, rows, rays = sheet.shape
    dropped = 0
    for i in range(rows):
        for j in range(rays):
            below = -1
            for t in range(turns):
                if not np.isnan(sheet[t, i, j]):
                    if below >= 0 and sheet[t, i, j] < sheet[below, i, j] + least:
                        sheet[t, i, j] = np.nan
                        dropped += 1
                    else:
                        below = t
    return dropped


@numba.njit(cache=True, nogil=True, inline="always")
def _step(wide, course, t, i, x, di, dx):
    """What the course of the sheet leaves unexplained of its step to the next point."""
    return wide[t, i + di, x + dx] - wide[t, i, x] - course[t, i + di, x + dx] + course[t, i, x]


@numba.njit(cache=True, nogil=True, parallel=True)
def _jumps(wide, along, up, limit, high, long):
    """Points beside a step that neither the course of the sheet nor the steps around it explain."""
    turns, rows, rays = wide.shape
    rays -= 2 * WIDER
    out = np.zeros((turns, rows, rays), np.bool_)
    for t in numba.prange(turns):
        seen = np.empty((2 * high + 1) * (2 * long + 1), np.float32)
        for way in range(2):
            di, dx, course = (0, 1, along) if way == 0 else (1, 0, up)
            for i in range(rows - di):
                for j in range(-1 if way == 0 else 0, rays):
                    x = j + WIDER
                    s = _step(wide, course, t, i, x, di, dx)
                    if np.isnan(s) or abs(s) <= limit:
                        continue
                    m = 0
                    for y in range(max(i - high, 0), min(i + high + 1, rows - di)):
                        for z in range(x - long, x + long + 1):
                            v = _step(wide, course, t, y, z, di, dx)
                            if not np.isnan(v):
                                seen[m] = v
                                m += 1
                    if abs(s - np.median(seen[:m])) > limit:
                        if j >= 0:
                            out[t, i, j] = True
                        if j + dx < rays:
                            out[t, i + di, j + dx] = True
    return out


def sheet_lines(sheet: np.ndarray, heights: np.ndarray) -> tuple[Lines, np.ndarray]:
    """The points of some sheets as lines, and the turn of each."""
    s = np.moveaxis(sheet, 0, -1)
    seen = np.isfinite(s)
    return Lines(seen.sum(-1).astype(np.uint8), s[seen], heights), np.nonzero(seen)[2].astype(np.int32)


def cut_jumps(sheet: np.ndarray, course: Course, seam: int = -1):
    """Takes away, in place, both sides of every step that neither the course of the sheet nor the steps around it explain."""
    sheet[_jumps(widen(sheet, WIDER, seam), course.along, course.up, JUMP, 3, 5)] = np.nan


def clean_sheets(lines, turn: np.ndarray, ahead: np.ndarray, turns: int | None = None, seam: int = -1) -> tuple[np.ndarray, np.ndarray]:
    """Radius of every turn (turns x rows x rays), and which of its points were seen rather than filled in.

    `turn` holds the turn of every line, below 0 where it has none, and `ahead` where the sheet of every line should cross the
    next ray and the next row. Of several lines with one number on a ray the one that lies nearest to the sheet around it is
    used. Small holes are filled along the course of the sheet, points that would lie inside the turn below are dropped, and
    both sides of a jump are cut away, so a sheet falls apart there instead of changing layers.
    """
    turn = np.asarray(turn, np.int32)
    turns = int(turn.max()) + 1 if turns is None else turns
    start, shape = lines.start, (turns, *lines.count.shape)
    course, pick = Course.of(lines, turn, ahead, turns, seam), np.full((turns, lines.count.size), -1, np.int32)
    _innermost(start, turn, pick)
    sheet = _picked(lines.radius, pick, shape)
    for high, long, least in SMOOTH:
        smooth = _medians(widen(sheet, WIDER, seam), course.along, course.up, high, long, least)
        _nearest(start, lines.radius, turn, smooth.reshape(turns, -1), pick, NEAR)
        sheet = _picked(lines.radius, pick, shape)
    _in_order(sheet, APART)
    seen = np.isfinite(sheet)
    sheet = _filled(widen(sheet, WIDER, seam), course.along, course.up, *HOLE)
    _in_order(sheet, APART)
    cut_jumps(sheet, course, seam)
    return sheet, seen & np.isfinite(sheet)


@numba.njit(cache=True, nogil=True)
def _root(parent, k):
    while parent[k] != k:
        parent[k] = parent[parent[k]]
        k = parent[k]
    return k


@numba.njit(cache=True, nogil=True)
def _join_row(row, labels, labels_above, parent, size, count, seam):
    """Labels one row (turns x rays) by the pieces that its points belong to, and adds the points to the pieces' sizes."""
    turns, rays = row.shape
    for t in range(turns):
        for j in range(rays):
            labels[t, j] = -1
            if np.isnan(row[t, j]):
                continue
            k = _root(parent, labels[t, j - 1]) if j and labels[t, j - 1] >= 0 else -1
            if labels_above[t, j] >= 0:
                q = _root(parent, labels_above[t, j])
                if k < 0:
                    k = q
                parent[q] = k
            if k < 0:
                k = count
                parent[k], size[k] = k, 0.0
                count += 1
            labels[t, j] = k
            size[k] += row[t, j]
    for t in range(turns):  # over the end of every turn
        q = t + seam
        if 0 <= q < turns and labels[t, rays - 1] >= 0 and labels[q, 0] >= 0:
            parent[_root(parent, labels[q, 0])] = _root(parent, labels[t, rays - 1])
    return count


def piece_shares(rows, seam: int = -1) -> np.ndarray:
    """Share of the papyrus in every connected piece, largest first. `rows` gives the radii of all turns (turns x rays) row by row.

    Points next to each other belong together, also over the end of a turn: at a jump `cut_jumps` has left none.
    """
    labels = labels_above = None
    parent, size, count = np.empty(0, np.int64), np.empty(0), 0
    for row in rows:
        row = np.asarray(row, np.float32)
        if labels is None:
            labels, labels_above = np.empty(row.shape, np.int64), np.full(row.shape, -1, np.int64)
        if count + row.size > len(parent):
            parent, size = (np.concatenate([v[:count], np.empty(max(count, row.size) * 2, v.dtype)]) for v in (parent, size))
        count = _join_row(row, labels, labels_above, parent, size, count, seam)
        labels, labels_above = labels_above, labels
    piece = np.array([_root(parent, k) for k in range(count)], np.int64)
    whole = np.sort(np.bincount(piece, size[:count]))[::-1]
    return whole[whole > 0] / max(whole.sum(), 1e-9)
