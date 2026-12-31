"""Where the columns of writing begin on a strip of papyrus: next to a blank margin, and one after the other at an even distance.

Papyrus rolls were written in columns of one width with a margin between them. A margin alone could be a worn place or a gap in what
was read, but none of these comes back again and again at the same distance.
"""

import numpy as np
from numba import njit
from scipy.ndimage import gaussian_filter1d, maximum_filter1d

INSIDE, MARGIN = 20.0, 9.0  # millimetres of writing to the right of the place where a column begins and of blank papyrus to its left that are compared
KNOWN = 0.4  # share of each that has to be read
BANDS = 10  # strips of rows that are asked apart from each other, so that a worn place at one height does not count
FAINT = 0.03  # share of ink that a clean margin can show
SMOOTH = 0.6  # millimetres
DISTANCES = np.arange(40.0, 122.0, 2.0)  # millimetres from one column to the next that are tried
SLACK, STIFF = 0.07, 0.15  # by what share the distance may change, and what a step as far off as that costs
WIDER = 0.12  # by what share it may change once it is known
TRIES = 40  # times that the strip is cut and its pieces are put in random order. An even distance has to stand out more than in all of these
PIECES = 15.0, 35.0  # millimetres: too short for a distance between columns to live on in them


def beginnings(ink: np.ndarray, pixel: float) -> np.ndarray:
    """How clearly writing begins at every place along a strip after a blank margin, about -1 to 1, and 0 where too little is read.

    `ink` is the share of ink in every pixel, rows x columns, NaN where nothing was read, and a pixel is `pixel` millimetres wide.
    """
    wide, found = ink.shape[1], []
    inside, margin, at = round(INSIDE / pixel), round(MARGIN / pixel), np.arange(wide)
    for band in np.array_split(ink, BANDS):
        read = np.isfinite(band).mean(0) >= KNOWN
        level = np.where(read, np.nansum(band, 0) / np.maximum(np.isfinite(band).sum(0), 1), 0)
        total, count = np.r_[0, np.cumsum(level)], np.r_[0, np.cumsum(read)]
        mean, known = [], np.ones(wide, bool)
        for a, b in ((at, np.minimum(at + inside, wide)), (np.maximum(at - margin, 0), at)):
            many = count[b] - count[a]
            mean.append((total[b] - total[a]) / np.maximum(many, 1))
            known &= many >= KNOWN * (inside if len(mean) == 1 else margin)
        found.append(np.where(known, (mean[0] - mean[1]) / (mean[0] + mean[1] + FAINT), np.nan))
    some = np.isfinite(found).any(0)
    out = np.zeros(wide)
    out[some] = np.nanmedian(np.array(found)[:, some], 0)
    return gaussian_filter1d(out, SMOOTH / pixel)


@njit(cache=True)
def even_row(clear, least, most):
    """The places that are clearest together among all rows of places whose steps lie between `least` and `most` pixels, from end to end of a strip."""
    best, before = clear.copy(), np.full(len(clear), -1)
    middle, half = (least + most) / 2, max((most - least) / 2, 1)
    for x in range(least, len(clear)):
        top = -np.inf
        for last in range(max(x - most, 0), x - least + 1):
            score = best[last] - STIFF * ((x - last - middle) / half) ** 2
            if score > top:
                top, back = score, last
        if x >= most or top > 0:
            best[x], before[x] = top + clear[x], back
    x = len(clear) - most + np.argmax(best[-most:]) if len(clear) > most else np.argmax(best)
    row = [x]
    while before[row[-1]] >= 0:
        row.append(before[row[-1]])
    return np.array(row[::-1])


def rhythm(clear: np.ndarray, pixel: float) -> tuple[float, float]:
    """The even distance at which clear places follow each other best, in pixels, and by how many standard errors they are clearer than
    the best ones in windows of the same width anywhere."""
    fits = []
    for distance in DISTANCES / pixel:
        least, most = round(distance * (1 - SLACK)), round(distance * (1 + SLACK))
        chance = maximum_filter1d(clear, most - least + 1)
        if len(clear) <= 2 * most or not chance.std():
            fits.append(0.0)
            continue
        row = clear[even_row(clear, least, most)]
        fits.append(float((row.mean() - chance.mean()) / chance.std() * np.sqrt(len(row))))
    return DISTANCES[np.argmax(fits)] / pixel, max(fits)


def by_chance(clear: np.ndarray, pixel: float) -> list[float]:
    """How well an even distance stands out where there is none: on the same strip, cut into pieces that are put in random order."""
    random, out = np.random.default_rng(0), []
    for _ in range(TRIES):
        ends = np.cumsum(random.uniform(*PIECES, int(len(clear) * pixel / PIECES[0]) + 1) / pixel).astype(int)
        pieces = np.split(clear, ends[ends < len(clear)])
        out.append(rhythm(np.concatenate([pieces[k] for k in random.permutation(len(pieces))]), pixel)[1])
    return out


def find_columns(ink: np.ndarray, pixel: float) -> np.ndarray:
    """The pixels at which the columns of a strip begin, none where no even distance stands out."""
    clear = beginnings(ink, pixel)
    distance, better = rhythm(clear, pixel)
    if better <= max(by_chance(clear, pixel)):
        return np.zeros(0, int)
    return even_row(clear, round(distance * (1 - WIDER)), round(distance * (1 + WIDER)))
