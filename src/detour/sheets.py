"""Clean sheets from numbered lines: one radius for every turn, row and ray, holes filled, cut wherever a sheet would jump.

All arrays are turns x rows x rays and hold NaN where nothing is kept. The papyrus goes on over the end of a turn: turn t at
the last ray is followed at ray 0 by turn t + `seam`, which is t - 1 where the roll winds inwards as the angle grows. A sheet
does not lie equally far along neighbouring rays, so points are compared after each has been taken along the way that the
sheet should run there.
"""

from dataclasses import dataclass

import numba
import numpy as np

from .lines import Lines
from .slabs import FINE

NEAR = 6.0  # a line this far from the smooth surface of its turn is not used, in units
JUMP = 4.0  # a step that neither the rays nor the sheet around it explain by more than this may be a jump, in units,
HALFWAY = 0.5  # and it is one if it also reaches this share of the way to the next turn
APART = 2.0  # least distance of two turns on one ray, in units
HOLE = (40, 80)  # holes of fewer rows or rays than this are filled
SWEEPS, OVER = 60, 1.8  # how often every filled point moves to where its neighbours want it, and how much further, to be there sooner
SMOOTH = ((5, 8, 25), (3, 5, 12), (2, 4, 8))  # rows and rays to either side, and least number of lines, of the medians
WIDER = 10  # rays that are added on both sides of a turn, enough for the medians
FILLED = 2**15  # what a radius on disk is raised by where the map shows nothing and the sheet was filled in


def as_radius(stored, only_seen: bool = False) -> np.ndarray:
    """Radii in units, NaN where nothing is kept, or `only_seen` where nothing was seen."""
    kept = (0 < stored) & (stored < FILLED) if only_seen else stored > 0
    return np.where(kept, (stored % FILLED) / np.float32(FINE), np.float32(np.nan))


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


@numba.njit(cache=True, nogil=True)
def _beside(along, up, t, i, j, k, seam):
    """The next point to the left, to the right, below or above (k from 0 to 3), and how far out the sheet should run from there to here.

    Its turn is -1 where the papyrus ends.
    """
    turns, rows, rays = up.shape[0], up.shape[1], up.shape[2] - 2 * WIDER
    x = j + WIDER
    if k > 1:
        y = i - 1 if k == 2 else i + 1
        return (t, y, j, up[t, i, x] - up[t, y, x]) if 0 <= y < rows else (-1, i, j, np.float32(0))
    j += 1 if k else -1
    way = along[t, i, x] - along[t, i, j + WIDER]
    if j < 0:
        t, j = t - seam, rays - 1
    elif j == rays:
        t, j = t + seam, 0
    return (t, i, j, way) if 0 <= t < turns else (-1, i, j, np.float32(0))


@numba.njit(cache=True, nogil=True)
def _look(sheet, along, up, t, i, j, k, most, seam):
    """After how many steps in one direction the sheet is met again, 0 if not within `most`, and where it should lie here to get there."""
    way = 0.0
    for steps in range(1, most + 1):
        t, i, j, step = _beside(along, up, t, i, j, k, seam)
        if t < 0:
            break
        way += step
        if not np.isnan(sheet[t, i, j]):
            return steps, sheet[t, i, j] + way
    return 0, 0.0


@numba.njit(cache=True, nogil=True, parallel=True)
def _bridged(sheet, along, up, high, long, seam):
    """The sheets with straight bridges over their holes, along the rows and the columns that are short enough; the shorter one counts more."""
    turns, rows, rays = sheet.shape
    out = sheet.copy()
    for turn in numba.prange(turns):
        t = np.int64(turn)  # the counter of a parallel loop has no sign
        for i in range(rows):
            for j in range(rays):
                if not np.isnan(sheet[t, i, j]):
                    continue
                value = trust = 0.0
                for k, most in ((0, long), (2, high)):
                    p, a = _look(sheet, along, up, t, i, j, k, most, seam)
                    q, b = _look(sheet, along, up, t, i, j, k + 1, most - p, seam) if p else (0, 0.0)
                    if q:
                        value += (a * q + b * p) / (p + q) ** 2
                        trust += 1 / (p + q)
                if trust:
                    out[t, i, j] = value / trust
    return out


@numba.njit(cache=True, nogil=True, parallel=True)
def _room(sheet, where, least):
    """Between which radii every point of `where` has to lie: outside the next turn below it that was seen and inside the next one above."""
    out = np.empty((len(where), 2), np.float32)
    for n in numba.prange(len(where)):
        t, i, j = where[n, 0], where[n, 1], where[n, 2]
        out[n, 0], out[n, 1] = -np.inf, np.inf
        for q in range(t - 1, -1, -1):
            if not np.isnan(sheet[q, i, j]):
                out[n, 0] = sheet[q, i, j] + (t - q) * least
                break
        for q in range(t + 1, len(sheet)):
            if not np.isnan(sheet[q, i, j]):
                out[n, 1] = sheet[q, i, j] - (q - t) * least
                break
    return out


@numba.njit(cache=True, nogil=True, parallel=True)
def _settle(sheet, where, room, along, up, sweeps, over, seam):
    """Moves every point of `where` to where its neighbours want it, again and again.

    Two that lie side by side never move at the same time, so the result does not depend on the number of threads.
    """
    for sweep in range(2 * sweeps):
        for n in numba.prange(len(where)):
            t, i, j = where[n, 0], where[n, 1], where[n, 2]
            if (i + j) % 2 != sweep % 2:
                continue
            value, many = 0.0, 0
            for k in range(4):
                a, b, c, way = _beside(along, up, t, i, j, k, seam)
                if a >= 0 and not np.isnan(sheet[a, b, c]):
                    value += sheet[a, b, c] + way
                    many += 1
            if many:
                now = sheet[t, i, j]
                sheet[t, i, j] = min(max(now + over * (value / many - now), room[n, 0]), room[n, 1])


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


def _filled(sheet, course: Course, seam: int) -> np.ndarray:
    """The sheets with their holes filled so that every filled point lies in the middle of its neighbours, along the course of the sheet.

    It stays between the turns that were seen on both sides, and is left out where these leave no room and beyond the core.
    """
    out = _bridged(sheet, course.along, course.up, *HOLE, seam)
    where = np.argwhere(np.isnan(sheet) & np.isfinite(out))
    room = _room(sheet, where, APART)
    fits = room[:, 0] <= room[:, 1]
    out[tuple(where[~fits].T)] = np.nan
    where, room = where[fits], room[fits]
    at = tuple(where.T)
    out[at] = np.clip(out[at], *room.T)
    _settle(out, where, room, course.along, course.up, SWEEPS, OVER, seam)
    out[out <= 0] = np.nan  # that would lie beyond the core, where the rays begin
    _in_order(out, APART)
    return np.where(np.isnan(sheet), out, sheet)  # nothing that was seen is given up for it


@numba.njit(cache=True, nogil=True, inline="always")
def _step(wide, course, t, i, x, di, dx):
    """What the course of the sheet leaves unexplained of its step to the next point."""
    return wide[t, i + di, x + dx] - wide[t, i, x] - course[t, i + di, x + dx] + course[t, i, x]


@numba.njit(cache=True, nogil=True)
def _gap(wide, t, i, x, way):
    """How far the next turn on one side lies away, or one step of it if only the second or third was found; 0 where none was."""
    for n in range(1, 4):
        q = t + way * n
        if not 0 <= q < len(wide):
            break
        if not np.isnan(wide[q, i, x]):
            return abs(wide[q, i, x] - wide[t, i, x]) / n
    return 0.0


@numba.njit(cache=True, nogil=True, parallel=True)
def _jumps(wide, along, up, limit, halfway, high, long):
    """Points beside a step that neither the course of the sheet nor the steps around it explain and that may lead to another turn."""
    turns, rows, rays = wide.shape
    rays -= 2 * WIDER
    out = np.zeros((turns, rows, rays), np.bool_)
    for turn in numba.prange(turns):
        t = np.int64(turn)
        seen = np.empty((2 * high + 1) * (2 * long + 1), np.float32)
        for way in range(2):
            di, dx, course = (0, 1, along) if way == 0 else (1, 0, up)
            for i in range(rows - di):
                for j in range(-1 if way == 0 else 0, rays):
                    x = j + WIDER
                    s = _step(wide, course, t, i, x, di, dx)
                    if np.isnan(s) or abs(s) <= limit:
                        continue
                    side = 1 if s > 0 else -1
                    ahead, behind = _gap(wide, t, i, x, side), _gap(wide, t, i + di, x + dx, -side)
                    most = max(limit, halfway * (min(ahead, behind) if ahead and behind else ahead + behind))
                    if abs(s) <= most:
                        continue
                    m = 0
                    for y in range(max(i - high, 0), min(i + high + 1, rows - di)):
                        for z in range(x - long, x + long + 1):
                            v = _step(wide, course, t, y, z, di, dx)
                            if not np.isnan(v):
                                seen[m] = v
                                m += 1
                    if abs(s - np.median(seen[:m])) > most:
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
    """Takes away, in place, both sides of every step that may lead to another turn.

    That is one which neither the course of the sheet nor the steps around it explain, and which reaches half the way there.
    """
    sheet[_jumps(widen(sheet, WIDER, seam), course.along, course.up, JUMP, HALFWAY, 3, 5)] = np.nan


def clean_sheets(lines, turn: np.ndarray, ahead: np.ndarray, turns: int | None = None, seam: int = -1) -> tuple[np.ndarray, np.ndarray]:
    """Radius of every turn (turns x rows x rays), and which of its points were seen rather than filled in.

    `turn` holds the turn of every line, below 0 where it has none, and `ahead` where the sheet of every line should cross the
    next ray and the next row. Of several lines with one number on a ray the one that lies nearest to the sheet around it is
    used, and one that lies inside the turn below is dropped. Holes of up to `HOLE` rows or rays are filled. Both sides of a
    jump are cut away, so a sheet falls apart there instead of changing layers.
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
    sheet = _filled(sheet, course, seam)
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
