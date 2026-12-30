"""Heights: every height of a finished count against every other one, by what the papyrus itself shows along the strip.

A place of the papyrus looks alike at all heights. Where the numbers of one height are off, its places look like those of another
turn at all the others. That also names mistakes over which every sheet was followed well, and hardly anything else shows those.
"""

from dataclasses import dataclass
from importlib import resources
from itertools import combinations, pairwise

import numba
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .barcode import HIGH, PLACES

BANDS = 2  # codes that make one height, 9.6 mm of a scroll
BESIDE = 3  # turns before and after a turn whose mean at the same ray is taken off its readings
SHIFTS = np.arange(-6, 7)  # turns by which the numbers of two heights may differ
LAGS = np.arange(-6, 7)  # places by which the papyrus may have slid round between two heights
SLID = 0.5  # nats that every place of such a lag costs
WIDE, DEEP = 12, 2  # places and turns on each side of a place that are looked at with it
WAVES = (4, 6, 9, 12, 18, 24, 36, 48, 72, 144, np.inf)  # lengths in places at which a reading is cut into waves
CLIP = 3.0  # spreads beyond which a reading counts no more
BLOCK, SECTOR = 4, 18  # turns and places of a cell, in which every height gets one correction
MOST = 16.0  # nats at most that two heights speak against a shift in one cell, so that no single pair outvotes all others
FEW = 4  # comparisons of a height that count in full, as all of them share its own noise
STEP = 1.0  # nats that a correction costs for each turn by which it differs from the one next to it, in height or along the strip
SURE = 8.0  # nats that a correction must save to be believed
LEFT = 0.15  # share of the disagreement in a cell that may stay: where more does, the heights can't be compared there
CELLS = 3  # cells side by side that must need the same correction to be named


@dataclass
class Kin:
    """How closely the readings of a place go together at two heights, learned from PHerc. 0139."""

    mean: np.ndarray  # of every reading
    into: np.ndarray  # readings x mixtures: those mixtures of readings that go together
    ties: np.ndarray  # distances x waves x mixtures: the correlation of a mixture at two heights, for waves of every length
    apart: np.ndarray  # the greatest distance, in heights, that each row of `ties` is for
    whole: np.ndarray | None = None  # distances in heights x mixtures: the correlation of a mixture with all its waves, the last row for all beyond
    worth: np.ndarray | None = None  # independent samples of every mixture in a place

    @classmethod
    def load(cls) -> "Kin":
        """The weights that come with the package."""
        with resources.files("detour").joinpath("data/heights_kin.npz").open("rb") as f:
            stored = dict(np.load(f))
        return cls(*(stored[name] for name in ("mean", "into", "ties", "apart", "whole", "worth")))

    def tie(self, distance: int) -> np.ndarray:
        return self.ties[min(np.searchsorted(self.apart, distance), len(self.ties) - 1)]


def own_look(codes: np.ndarray) -> np.ndarray:
    """Evened codes (codes x places x readings) less what the same ray shows on the turns around: what is left belongs to the turn itself."""
    turns = codes.shape[1] // PLACES
    v = codes[:, : turns * PLACES].reshape(len(codes), turns, PLACES, -1)
    known = np.isfinite(v)
    v = np.where(known, v, 0.0)
    total, seen = np.zeros_like(v), np.zeros_like(v)
    for d in range(1, BESIDE + 1):
        for to, of in ((slice(d, None), slice(None, -d)), (slice(None, -d), slice(d, None))):
            total[:, to] += v[:, of]
            seen[:, to] += known[:, of]
    out = np.where(known & (seen > BESIDE), v - total / np.maximum(seen, 1), np.nan)
    return (out / _spread(out, (1, 2))).reshape(len(codes), turns * PLACES, -1)


def _spread(v: np.ndarray, axis) -> np.ndarray:
    """Standard deviation of what is known, 1 where nothing or nothing but one value is."""
    known = np.isfinite(v)
    n = np.maximum(known.sum(axis, keepdims=True), 1)
    v = np.where(known, v, 0.0)
    spread = np.sqrt(np.maximum((v**2).sum(axis, keepdims=True) / n - (v.sum(axis, keepdims=True) / n) ** 2, 0.0))
    return np.where(spread > 1e-6, spread, 1.0)


def _cut_in_waves(v: np.ndarray) -> np.ndarray:
    """places x mixtures -> places x waves x mixtures."""
    n = len(v)
    long = 1 << int(np.ceil(np.log2(n + 512)))
    parts, often = np.fft.rfft(v, long, 0), np.fft.rfftfreq(long)
    out = np.empty((n, len(WAVES) - 1, v.shape[1]), np.float32)
    for k, (short, wide) in enumerate(pairwise(WAVES)):
        out[:, k] = np.fft.irfft(parts * ((often >= 1 / wide) & (often < 1 / short))[:, None], long, 0)[:n]
    return out


def mixtures(codes: np.ndarray, kin: Kin) -> tuple[np.ndarray, np.ndarray]:
    """What the evened codes of a height (codes x places x readings) show together: places x mixtures, 0 where unknown, and where known."""
    codes = own_look(codes)
    seen = np.isfinite(codes)
    code = np.where(seen.any(0), np.where(seen, codes, 0.0).sum(0) / np.maximum(seen.sum(0), 1), np.nan)
    code /= _spread(code, 0)
    known = np.isfinite(code).all(1)
    mixed = np.clip((np.clip(np.where(known[:, None], code, 0.0), -4, 4) - kin.mean) @ kin.into, -CLIP, CLIP)
    return np.where(known[:, None], mixed, 0.0), known


@dataclass
class Look:
    """One height, ready to be compared with the others."""

    waves: np.ndarray  # places x waves x mixtures, 0 where unknown
    known: np.ndarray

    @classmethod
    def of(cls, codes: np.ndarray, kin: Kin) -> "Look":
        """From the evened codes of a height: codes x places x readings."""
        mixed, known = mixtures(codes, kin)
        waves = _cut_in_waves(mixed)
        spread = waves[known].std(0) if known.any() else np.ones(waves.shape[1:])
        return cls(np.clip(waves / np.maximum(spread, 1e-6), -CLIP, CLIP), known)


@numba.njit(cache=True, nogil=True, parallel=True, fastmath=True)
def _meet(a, b, own_a, own_b, base, moves):
    """base - own_a[x] - own_b[z] + a[x] . b[z] for z = x + move, and whether both are known (own < 0 where not)."""
    n, m = a.shape
    out, known = np.zeros((n, len(moves)), np.float32), np.zeros((n, len(moves)), np.bool_)
    for x in numba.prange(n):
        if own_a[x] < 0:
            continue
        for q in range(len(moves)):
            z = x + moves[q]
            if 0 <= z < len(b) and own_b[z] >= 0:
                total = np.float32(0)
                for k in range(m):
                    total += a[x, k] * b[z, k]
                out[x, q] = base - own_a[x] - own_b[z] + total
                known[x, q] = True
    return out, known


def _around(v: np.ndarray) -> np.ndarray:
    """Sums over `WIDE` places and `DEEP` turns on each side, along the first axis."""
    n = len(v)
    c = np.concatenate([np.zeros((1, *v.shape[1:])), np.cumsum(v, 0, dtype=float)])
    i = np.arange(n)
    wide = c[np.minimum(i + WIDE + 1, n)] - c[np.maximum(i - WIDE, 0)]
    out = wide.copy()
    for d in range(PLACES, min(DEEP * PLACES + 1, n), PLACES):
        out[d:] += wide[:-d]
        out[:-d] += wide[d:]
    return out


def evidence(a: Look, b: Look, tie: np.ndarray, shifts: np.ndarray = SHIFTS) -> np.ndarray:
    """How well turn t of a goes with turn t + shift of b around every place: places x shifts, in nats, 0 where not better than chance."""
    worth = np.array([2 * (1 / short - 1 / wide) for short, wide in pairwise(WAVES)])[:, None]  # independent samples in a place
    left = 1 - tie**2
    apart, both, base = worth * tie**2 / (2 * left), np.sqrt(worth * tie / left), -0.5 * float((worth * np.log(left)).sum())
    used = (tie > 0).ravel()
    (u, own_u), (v, own_v) = (
        ((h.waves * both).reshape(len(h.waves), -1)[:, used].astype(np.float32), np.where(h.known, (h.waves**2 * apart).sum((1, 2)), -1).astype(np.float32))
        for h in (a, b)
    )
    met, known = (m.reshape(len(u), len(shifts), len(LAGS)) for m in _meet(u, v, own_u, own_v, base, (shifts[:, None] * PLACES + LAGS).ravel()))
    low = np.where(known, met, np.inf).min(1, keepdims=True)  # a shift that leads out of the other strip is as bad as the worst one
    met = np.where(known, met, np.where(np.isfinite(low), low, 0.0))
    return (_around(met) - SLID * np.abs(LAGS)).max(2).astype(np.float32)


def losses(evidence: np.ndarray, known: np.ndarray) -> np.ndarray:
    """What every shift costs in each cell, in nats: blocks of turns x sectors x shifts, 0 for all where little is known."""
    n = len(evidence) // (BLOCK * PLACES) * BLOCK * PLACES
    loss = (evidence.max(1, keepdims=True) - evidence)[:n] * known[:n, None]
    parts = (n // (BLOCK * PLACES), BLOCK, PLACES // SECTOR, SECTOR)
    seen = known[:n].reshape(parts).sum((1, 3))
    total = loss.reshape(*parts, -1).sum((1, 3))
    return np.where((seen >= BLOCK * SECTOR / 4)[..., None], np.minimum(total / np.maximum(seen, 1)[..., None], MOST), 0.0)


def compared(looks: list[Look], kin: Kin) -> np.ndarray:
    """The losses of all pairs of heights: blocks x sectors x heights x heights x shifts, the lower of the two heights first, 0 elsewhere.

    Where a height is compared with many others each of them counts for less.
    """
    n = len(looks)
    out = np.zeros((len(looks[0].known) // (BLOCK * PLACES), PLACES // SECTOR, n, n, len(SHIFTS)))
    for i, j in combinations(range(n), 2):
        fit = evidence(looks[i], looks[j], kin.tie(j - i))
        # a place at which no shift does better than chance is not to be found again at the other height, as past the end of its strip
        out[:, :, i, j] = losses(fit, looks[i].known & (fit.max(1) > 0))
    heard = out.max(-1) > 0
    others = np.maximum((heard | heard.transpose(0, 1, 3, 2)).any(-1).sum(-1) - 1, 1)
    return out * np.minimum(1.0, FEW / others)[..., None, None, None]


@numba.njit(cache=True, nogil=True)
def _cost(loss, c, beside, step):
    """What the corrections c of all heights cost in one cell: loss is heights x heights x shifts, `beside` the corrections in the cells around."""
    n, middle = len(c), loss.shape[2] // 2
    total = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            total += loss[i, j, min(max(c[i] - c[j] + middle, 0), 2 * middle)]
        if i:
            total += step * abs(c[i] - c[i - 1])
        for k in range(len(beside)):
            total += step * abs(c[i] - beside[k, i])
    return total


@numba.njit(cache=True, nogil=True)
def _settled(loss, c, beside, step):
    """The corrections of one cell, better and better: runs of neighbouring heights move together, the move that saves most first."""
    n, middle = len(c), loss.shape[2] // 2
    trial, now = c.copy(), _cost(loss, c, beside, step)
    for _ in range(4 * n):
        best, move = now - 1e-6, (0, 0, 0)
        for low in range(n):
            for high in range(low + 1, n + 1):
                for d in range(-middle, middle + 1):
                    if d == 0:
                        continue
                    trial[:] = c
                    trial[low:high] += d
                    if trial.max() - trial.min() > middle:
                        continue
                    cost = _cost(loss, trial, beside, step)
                    if cost < best:
                        best, move = cost, (low, high, d)
        if move[2] == 0:
            break
        c[move[0] : move[1]] += move[2]
        now = best
    return c


@numba.njit(cache=True, nogil=True)
def _around_cell(c, a, q):
    """The corrections in the cells next to one: the blocks before and after, the sectors on both sides (past the last one the next block follows)."""
    blocks, quarters, n = c.shape
    out, m = np.zeros((4, n), np.int64), 0
    for b, r in ((a - 1, q), (a + 1, q), (a, q - 1), (a, q + 1)):
        b, r = b + r // quarters, r % quarters
        if 0 <= b < blocks:
            out[m] = c[b, r]
            m += 1
    return out[:m]


@numba.njit(cache=True, nogil=True)
def _heard(loss):
    """The heights that can be compared with another one in a cell."""
    n = len(loss)
    out = np.zeros(n, np.bool_)
    for i in range(n):
        for j in range(i + 1, n):
            if loss[i, j].max() > 0:
                out[i] = out[j] = True
    return out


@numba.njit(cache=True, nogil=True)
def _most(loss, c):
    """The correction that most of the heights heard in a cell share, or 0 if none is."""
    best, most = 0, 0
    for i in np.flatnonzero(_heard(loss)):
        votes = (_heard(loss) & (c == c[i])).sum()
        if votes > most or (votes == most and c[i] < best):
            best, most = c[i], votes
    return best


@numba.njit(cache=True, nogil=True)
def settle(loss, step=STEP, rounds=12):
    """The turns to add to every height in every cell that make the numbers agree best: blocks x sectors x heights, 0 for what most heights say."""
    blocks, quarters, n = loss.shape[:3]
    c, alone = np.zeros((blocks, quarters, n), np.int64), np.zeros((0, n), np.int64)
    for a in range(blocks):
        for q in range(quarters):
            c[a, q] = _settled(loss[a, q], c[a, q].copy(), alone, step)
            c[a, q] -= _most(loss[a, q], c[a, q])
    for _ in range(rounds):
        changed = False
        for a in range(blocks):
            for q in range(quarters):
                new = _settled(loss[a, q], c[a, q].copy(), _around_cell(c, a, q), step)
                changed |= bool((new != c[a, q]).any())
                c[a, q] = new
        if not changed:
            break
    return c


@numba.njit(cache=True, nogil=True)
def saved(loss, c):
    """The nats that each correction saves: what it would cost to take it back, along with those of the heights next to it that have the same one."""
    blocks, quarters, n = c.shape
    out, alone = np.zeros((blocks, quarters, n)), np.zeros((0, n), np.int64)
    for a in range(blocks):
        for q in range(quarters):
            now = _cost(loss[a, q], c[a, q], alone, 0.0)
            for i in range(n):
                if c[a, q, i]:
                    low, high = i, i + 1
                    while low > 0 and c[a, q, low - 1] == c[a, q, i]:
                        low -= 1
                    while high < n and c[a, q, high] == c[a, q, i]:
                        high += 1
                    trial = c[a, q].copy()
                    trial[low:high] = 0
                    out[a, q, i] = _cost(loss[a, q], trial, alone, 0.0) - now
    return out


@numba.njit(cache=True, nogil=True)
def outvoted(loss, c):
    """Whether a height is heard in a cell and more of those heard there have the correction 0 than its own. If not, nobody can say who is right."""
    blocks, quarters, n = c.shape
    out = np.zeros((blocks, quarters, n), np.bool_)
    for a in range(blocks):
        for q in range(quarters):
            heard = _heard(loss[a, q])
            for i in np.flatnonzero(heard):
                out[a, q, i] = (heard & (c[a, q] == 0)).sum() > (heard & (c[a, q] == c[a, q, i])).sum()
    return out


def left(loss: np.ndarray, c: np.ndarray) -> np.ndarray:
    """The share of the disagreement that stays in every cell with the corrections c: near 0 where all heights agree, 1 with shifts drawn by lot."""
    middle, (i, j) = loss.shape[-1] // 2, np.triu_indices(loss.shape[2], 1)
    pairs, at = loss[:, :, i, j], np.clip(c[..., i] - c[..., j] + middle, 0, 2 * middle)
    return np.take_along_axis(pairs, at[..., None], -1).sum((2, 3)) / np.maximum(pairs.mean(-1).sum(-1), 1e-9)


def _areas(c: np.ndarray) -> list[tuple[np.ndarray, np.ndarray, int]]:
    """Cells side by side that need the same correction: their blocks, their heights and the correction, the largest area first."""
    blocks, quarters, n = c.shape
    flat, number = c.reshape(blocks * quarters, n), np.arange(c.size).reshape(blocks * quarters, n)
    links = []
    for along, up in ((1, 0), (quarters, 0), (0, 1)):  # to the next sector, the next block and the next height
        here, there = (slice(None, len(flat) - along), slice(None, n - up)), (slice(along, None), slice(up, None))
        same = (flat[here] != 0) & (flat[here] == flat[there])
        links.append(np.stack([number[here][same], number[there][same]]))
    a, b = np.concatenate(links, 1)
    area = connected_components(coo_matrix((np.ones(len(a)), (a, b)), (c.size, c.size)), directed=False)[1]
    cells = np.flatnonzero(flat.ravel())
    which, size = np.unique(area[cells], return_counts=True)
    parts = [cells[area[cells] == k] for k in which[np.argsort(-size, kind="stable")]]
    return [(at // n // quarters, at % n, int(flat.flat[at[0]])) for at in parts]


def in_heights(codes: np.ndarray, z: np.ndarray) -> list[tuple[np.ndarray, list[int]]]:
    """A slab's codes in parts of about 9.6 mm, each with its lowest and its greatest height; z holds the height of every row."""
    parts = np.array_split(np.arange(len(codes)), max(len(codes) // BANDS, 1))
    return [(codes[at], [round(float(z[at[0] * HIGH])), round(float(z[min((at[-1] + 1) * HIGH, len(z)) - 1]))]) for at in parts]


def at_odds(parts: list[tuple[np.ndarray, list[int]]], kin: Kin | None = None) -> list[dict]:
    """The areas where a height has other numbers than most of the others, the largest first.

    A height is given by its evened codes and by where it begins and ends (`in_heights`). An area holds its lowest and its greatest
    height, its first and its last turn, how many turns its numbers are `short` of those of the others, negative where they are too
    high, and how many cells of 90 degrees, 4 turns and one height it fills.
    """
    if len(parts) < 3:
        return []  # of two that differ nobody can say which is right
    kin, places = kin or Kin.load(), max(v.shape[1] for v, _ in parts)
    looks = [Look.of(np.concatenate([v, np.full((len(v), places - v.shape[1], v.shape[2]), np.nan)], 1), kin) for v, _ in parts]
    loss = compared(looks, kin)
    c = settle(loss)
    known = np.stack([look.known for look in looks], 1)[: len(c) * BLOCK * PLACES].reshape(len(c), BLOCK, -1, SECTOR, len(looks))
    c[(saved(loss, c) < SURE) | (left(loss, c) > LEFT)[..., None] | ~outvoted(loss, c) | ~known.any((1, 3))] = 0
    out = []
    for block, height, short in _areas(c):
        if len(block) >= CELLS:
            turns = (block[:, None] * BLOCK + np.arange(BLOCK))[known.any((2, 3))[block, :, height]]  # those that the heights have
            z = [parts[height.min()][1][0], parts[height.max()][1][1]]
            out.append({"z": z, "turns": [int(turns.min()), int(turns.max())], "short": short, "cells": len(block)})
    return out
