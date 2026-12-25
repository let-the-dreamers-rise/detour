"""Links between sheet crossings on neighbouring rays, and the risk that a link changes sheet."""

from importlib import resources

import numba
import numpy as np

GAP_COST = 5.0  # cost of leaving one crossing without a partner
MAX_STEP = 16.0  # largest radius change between neighbouring rays, in voxels
OPEN_GAP = 60.0  # gap recorded where no neighbouring sheet is seen


@numba.njit(cache=True)
def _align(a, b, gap, tol, oa, ob, oi, oj, w):
    """Order-preserving alignment of the crossings of two rays; appends the matched pairs."""
    n, m = len(a), len(b)
    score = np.full((n, m), 1e18)
    back = np.full((n, m), -1)
    best_end, k = 1e18, -1
    for x in range(n):
        for y in range(m):
            d = b[y] - a[x]
            if abs(d) > tol:
                continue
            c = 0.3 * abs(d)
            best, arg = c + gap * 0.5 * (x + y), -1
            for u in range(max(0, x - 4), x):
                for v in range(max(0, y - 4), y):
                    if score[u, v] < 1e17:
                        t = score[u, v] + c + 0.5 * abs(d - (b[v] - a[u])) + gap * 0.5 * ((x - u - 1) + (y - v - 1))
                        if t < best:
                            best, arg = t, u * m + v
            score[x, y], back[x, y] = best, arg
            e = best + gap * 0.5 * ((n - 1 - x) + (m - 1 - y))
            if e < best_end:
                best_end, k = e, x * m + y
    while k >= 0:
        oi[w], oj[w] = oa + k // m, ob + k % m
        w += 1
        k = back[k // m, k % m]
    return w


@numba.njit(cache=True)
def _align_all(r, off, rows, cols, di, dj, oi, oj):
    w = 0
    for i in range(rows - di):
        for j in range(cols - dj):
            c, d = i * cols + j, (i + di) * cols + j + dj
            if off[c + 1] > off[c] and off[d + 1] > off[d]:
                w = _align(r[off[c] : off[c + 1]], r[off[d] : off[d + 1]], GAP_COST, MAX_STEP, off[c], off[d], oi, oj, w)
    return w


def build_links(r, thickness, off, rows, cols):
    """Link ends `a`, `b` and the 12 link features, for steps along the ray fan and along z."""
    n = len(r)
    cell = np.repeat(np.arange(rows * cols), np.diff(off))
    step = {}
    for name, (di, dj) in (("t", (0, 1)), ("z", (1, 0))):
        oi, oj = np.empty(n, "i8"), np.empty(n, "i8")
        k = _align_all(r, off, rows, cols, di, dj, oi, oj)
        fwd, back = np.full(n + 1, -1), np.full(n + 1, -1)
        fwd[oi[:k]], back[oj[:k]] = oj[:k], oi[:k]
        step[name], step["-" + name] = fwd, back
    same = cell[:-1] == cell[1:]
    up, down, d = np.full(n, OPEN_GAP), np.full(n, OPEN_GAP), np.diff(r)
    up[:-1][same], down[1:][same] = d[same], d[same]
    ends_a, ends_b, feats = [], [], []
    for name, other in (("t", "z"), ("z", "t")):
        a = np.flatnonzero(step[name][:-1] >= 0)
        b = step[name][a]
        loops = []
        for o in (other, "-" + other):
            p, q = step[o][a], step[o][b]
            s = np.where(p >= 0, step[name][p], -1)
            loops.append(np.where((s < 0) | (q < 0), 0, np.where(s == q, 1, -1)))
        before, after = step["-" + name][a], step[name][b]
        d1 = r[b] - r[a]
        d0 = np.where(before >= 0, r[a] - r[before], np.nan)
        d2 = np.where(after >= 0, r[after] - r[b], np.nan)
        ends_a.append(a)
        ends_b.append(b)
        feats.append(
            np.c_[
                np.minimum(up[a], up[b]), np.minimum(down[a], down[b]), np.abs(d1), np.abs(d1 - d0), np.abs(d1 - d2),
                up[b] - up[a], down[b] - down[a], thickness[a], thickness[b],
                loops[0] + loops[1], np.minimum(*loops), np.full(len(a), name == "z"),
            ]
        )  # fmt: skip
    return np.concatenate(ends_a), np.concatenate(ends_b), np.concatenate(feats)


@numba.njit(parallel=True, cache=True)
def _trees(x, roots, feature, threshold, nan_left, left, right, leaf, value, baseline):
    out = np.empty(len(x))
    for i in numba.prange(len(x)):
        s = baseline
        for t in roots:
            while not leaf[t]:
                v = x[i, feature[t]]
                go_left = nan_left[t] if np.isnan(v) else v <= threshold[t]
                t = left[t] if go_left else right[t]
            s += value[t]
        out[i] = 1.0 / (1.0 + np.exp(-s))
    return out


def link_risk(features):
    """Chance that each link joins two different sheets, from the boosted trees shipped with the package."""
    with resources.files("detour").joinpath("data/link_risk.npz").open("rb") as f:
        m = dict(np.load(f))
    return _trees(
        np.asarray(features, "f8"), m["roots"], m["feature"], m["threshold"], m["nan_left"],
        m["left"], m["right"], m["leaf"], m["value"], float(m["baseline"]),
    )  # fmt: skip
