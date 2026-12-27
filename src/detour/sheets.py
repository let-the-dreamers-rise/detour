"""Clean sheets from numbered lines: one radius for every turn, row and ray, small holes filled, cut wherever a sheet would jump.

All arrays are turns x rows x rays and hold NaN where nothing is kept. The papyrus goes on over the end of a turn: turn t at
the last ray is followed at ray 0 by turn t + `seam`, which is t - 1 where the roll winds inwards as the angle grows.
"""

import numba
import numpy as np

NEAR = 6.0  # a line this far from the smooth surface of its turn is not used, in voxels
JUMP = 4.0  # a step that the slope of the sheet leaves unexplained by more than this is a jump, in voxels
APART = 2.0  # least distance of two turns on one ray, in voxels
HOLE = (6, 10)  # holes of fewer rows or rays than this are filled
SMOOTH = ((5, 8, 25), (3, 5, 12), (2, 4, 8))  # rows and rays to either side, and least number of lines, of the medians


def widen(sheet: np.ndarray, rays: int, seam: int = -1) -> np.ndarray:
    """`rays` more rays on both sides, taken from the turns that the papyrus goes on as there."""
    none = np.full_like(sheet[:1], np.nan)
    further_in, further_out = np.concatenate([none, sheet[:-1]]), np.concatenate([sheet[1:], none])
    after, ahead = (further_in, further_out) if seam < 0 else (further_out, further_in)
    return np.concatenate([ahead[..., -rays:], sheet, after[..., :rays]], -1)


@numba.njit(cache=True, nogil=True)
def _innermost(start, radius, turn, sheet):
    """The first line of every turn on every ray: the writing is on the inner side, and a split sheet shows a second line."""
    for c in range(len(start) - 1):
        for q in range(start[c], start[c + 1]):
            t = turn[q]
            if 0 <= t < len(sheet) and not (sheet[t, c] <= radius[q]):
                sheet[t, c] = radius[q]


@numba.njit(cache=True, nogil=True)
def _nearest(start, radius, turn, smooth, sheet, near):
    """The line of every turn and ray that lies nearest to the smooth surface, if it is near enough."""
    sheet[:] = np.nan
    for c in range(len(start) - 1):
        for q in range(start[c], start[c + 1]):
            t = turn[q]
            if 0 <= t < len(smooth):
                d = abs(radius[q] - smooth[t, c])
                if d <= near and not (abs(sheet[t, c] - smooth[t, c]) <= d):
                    sheet[t, c] = radius[q]


@numba.njit(cache=True, nogil=True, parallel=True)
def _medians(wide, k, high, long, least):
    turns, rows, rays = wide.shape
    rays -= 2 * k
    out = np.full((turns, rows, rays), np.nan, np.float32)
    for t in numba.prange(turns):
        seen = np.empty((2 * high + 1) * (2 * long + 1), np.float32)
        for i in range(rows):
            for j in range(rays):
                m = 0
                for y in range(max(i - high, 0), min(i + high + 1, rows)):
                    for x in range(j + k - long, j + k + long + 1):
                        v = wide[t, y, x]
                        if not np.isnan(v):
                            seen[m] = v
                            m += 1
                if m >= least:
                    out[t, i, j] = np.median(seen[:m])
    return out


@numba.njit(cache=True, nogil=True, inline="always")
def _gap(wide, t, i, x, di, dx, most):
    """Straight line across a hole of at most `most` points at (i, x), in one direction: value and trust (0 where it is wider)."""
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
    a, b = wide[t, i - low * di, x - low * dx], wide[t, i + high * di, x + high * dx]
    return (a * high + b * low) / (low + high), 1.0 / (low + high)


@numba.njit(cache=True, nogil=True, parallel=True)
def _filled(wide, k, high, long):
    turns, rows, rays = wide.shape
    rays -= 2 * k
    out = wide[:, :, k : k + rays].copy()
    for t in numba.prange(turns):
        for i in range(rows):
            for j in range(rays):
                if not np.isnan(out[t, i, j]):
                    continue
                a, p = _gap(wide, t, i, j + k, 0, 1, long)
                b, q = _gap(wide, t, i, j + k, 1, 0, high)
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


@numba.njit(cache=True, nogil=True, parallel=True)
def _jumps(wide, k, limit, high, long):
    """Points beside a step that the slope of the sheet around it does not explain."""
    turns, rows, rays = wide.shape
    rays -= 2 * k
    out = np.zeros((turns, rows, rays), np.bool_)
    for t in numba.prange(turns):
        seen = np.empty((2 * high + 1) * (2 * long + 1), np.float32)
        for i in range(rows):
            for j in range(-1, rays):
                x = j + k
                if np.isnan(wide[t, i, x]):
                    continue
                for way in range(2):
                    di, dx = (0, 1) if way == 0 else (1, 0)
                    if i + di >= rows or (way == 1 and j < 0) or np.isnan(wide[t, i + di, x + dx]):
                        continue
                    step = wide[t, i + di, x + dx] - wide[t, i, x]
                    if abs(step) <= limit:
                        continue
                    m = 0
                    for y in range(max(i - high, 0), min(i + high + 1, rows - di)):
                        for z in range(x - long, x + long + 1):
                            v = wide[t, y + di, z + dx] - wide[t, y, z]
                            if not np.isnan(v):
                                seen[m] = v
                                m += 1
                    if abs(step - np.median(seen[:m])) > limit:
                        if j >= 0:
                            out[t, i, j] = True
                        if way == 1:
                            out[t, i + 1, j] = True
                        elif j + 1 < rays:
                            out[t, i, j + 1] = True
    return out


def cut_jumps(sheet: np.ndarray, seam: int = -1):
    """Takes away, in place, both sides of every step that the slope of the sheet around it does not explain."""
    sheet[_jumps(widen(sheet, 8, seam), 8, JUMP, 3, 5)] = np.nan


def clean_sheets(lines, turn: np.ndarray, turns: int | None = None, seam: int = -1) -> tuple[np.ndarray, np.ndarray]:
    """Radius of every turn (turns x rows x rays), and which of its points were seen rather than filled in.

    `turn` holds the turn of every line, below 0 where it has none. Of several lines with one number on a ray the one that
    lies nearest to the sheet around it is used. Small holes are filled along straight lines, points that would lie inside the
    turn below are dropped, and both sides of a jump are cut away, so a sheet falls apart there instead of changing layers.
    """
    turn = np.asarray(turn, np.int32)
    turns = int(turn.max()) + 1 if turns is None else turns
    start, shape = lines.start, (turns, *lines.count.shape)
    sheet = np.full((turns, lines.count.size), np.nan, np.float32)
    _innermost(start, lines.radius, turn, sheet)
    for high, long, least in SMOOTH:
        smooth = _medians(widen(sheet.reshape(shape), long, seam), long, high, long, least)
        _nearest(start, lines.radius, turn, smooth.reshape(turns, -1), sheet, NEAR)
    sheet = sheet.reshape(shape)
    _in_order(sheet, APART)
    seen = np.isfinite(sheet)
    high, long = HOLE
    sheet = _filled(widen(sheet, long, seam), long, high, long)
    _in_order(sheet, APART)
    cut_jumps(sheet, seam)
    return sheet, seen & np.isfinite(sheet)


@numba.njit(cache=True, nogil=True)
def _root(parent, k):
    while parent[k] != k:
        parent[k] = parent[parent[k]]
        k = parent[k]
    return k


@numba.njit(cache=True, nogil=True)
def _join_row(row, above, labels, labels_above, parent, size, count, limit, seam):
    """Labels one row (turns x rays) by the pieces that its points belong to, and adds the points to the pieces' sizes."""
    turns, rays = row.shape
    for t in range(turns):
        for j in range(rays):
            labels[t, j] = -1
            if np.isnan(row[t, j]):
                continue
            k = -1
            if j and labels[t, j - 1] >= 0 and abs(row[t, j] - row[t, j - 1]) <= limit:
                k = _root(parent, labels[t, j - 1])
            if labels_above[t, j] >= 0 and abs(row[t, j] - above[t, j]) <= limit:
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
        if 0 <= q < turns and labels[t, rays - 1] >= 0 and labels[q, 0] >= 0 and abs(row[t, rays - 1] - row[q, 0]) <= limit:
            parent[_root(parent, labels[q, 0])] = _root(parent, labels[t, rays - 1])
    return count


def piece_shares(rows, seam: int = -1, limit: float = JUMP + 1) -> np.ndarray:
    """Share of the papyrus in every connected piece, largest first. `rows` gives the radii of all turns (turns x rays) row by row.

    Neighbours belong together where they lie within `limit` of each other, also over the end of a turn.
    """
    above = labels = labels_above = None
    parent, size, count = np.empty(0, np.int64), np.empty(0), 0
    for row in rows:
        row = np.asarray(row, np.float32)
        if above is None:
            above, labels, labels_above = np.full_like(row, np.nan), np.empty(row.shape, np.int64), np.full(row.shape, -1, np.int64)
        if count + row.size > len(parent):
            parent, size = (np.concatenate([v[:count], np.empty(max(count, row.size) * 2, v.dtype)]) for v in (parent, size))
        count = _join_row(row, above, labels, labels_above, parent, size, count, limit, seam)
        above, labels, labels_above = row, labels_above, labels
    piece = np.array([_root(parent, k) for k in range(count)], np.int64)
    whole = np.sort(np.bincount(piece, size[:count]))[::-1]
    return whole[whole > 0] / max(whole.sum(), 1e-9)
