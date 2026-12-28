"""A cut through the counted roll as a picture: the CT scan at one height, and on it every turn in its colour.

It shows at one look where the count follows the sheets and where it does not. The colours come back every ten turns, and
every tenth turn carries its number.
"""

import numpy as np
import scipy.ndimage as ndi
from numba import njit

from .lines import UNIT
from .volume import View

COLOURS = ("ff956d", "eca938", "bac044", "70d081", "00d5c2", "00ccf7", "77baff", "baa5ff", "e994e6", "ff8dad")  # of equal lightness
WIDEST = 1600  # voxels along the longer side, for which the level of the scan is chosen
LARGER = 2  # pixels of the picture in one of these voxels
MARGIN = 1500 / UNIT  # units of the scan that are shown round the roll
DARK = 0.55  # brightness that is left to the scan, so that the turns stand out from it
LINE = 2.4  # pixels; the width of a turn
FAINT = 0.4  # how strongly it is drawn where the map shows nothing and the sheet was filled in
APART = 60.0  # units; points of a turn that lie farther from each other are not joined
MANY = 0.9  # share of the largest number of turns that a ray must meet for the numbers to stand along it
DOT = 4  # pixels in a dot of the letters
LETTERS = {  # rows of dots from the top down
    "0": "111 101 101 101 111", "1": "010 110 010 010 111", "2": "111 001 111 100 111", "3": "111 001 111 001 111",
    "4": "101 101 111 001 001", "5": "111 100 111 001 111", "6": "111 100 111 101 111", "7": "111 001 001 001 001",
    "8": "111 101 111 101 111", "9": "111 101 111 001 111", "m": "00000 11110 10101 10101 10101", " ": "0 0 0 0 0",
}  # fmt: skip


@njit(cache=True)
def _trace(y, x, strength, colour, half, apart, cover, which):
    """Draws a line through points in their order: every pixel keeps how strongly the strongest line covers it, and the colour of that."""
    for j in range(len(y) - 1):
        dy, dx = y[j + 1] - y[j], x[j + 1] - x[j]
        long = np.hypot(dy, dx)
        if not long < apart:  # which also holds where one of the two is missing
            continue
        strong = min(strength[j], strength[j + 1])
        for r in range(max(int(min(y[j], y[j + 1]) - half), 0), min(int(max(y[j], y[j + 1]) + half) + 2, cover.shape[0])):
            for c in range(max(int(min(x[j], x[j + 1]) - half), 0), min(int(max(x[j], x[j + 1]) + half) + 2, cover.shape[1])):
                along = min(max(((r - y[j]) * dy + (c - x[j]) * dx) / max(long * long, 1e-9), 0.0), 1.0)
                off = np.hypot(r - y[j] - along * dy, c - x[j] - along * dx)
                here = strong * min(max(half + 0.5 - off, 0.0), 1.0)
                if here > cover[r, c]:
                    cover[r, c], which[r, c] = here, colour


def _write(picture: np.ndarray, text: str, y: float, x: float):
    """Writes in white on a dark plate, whose middle lies at (y, x) or as near to it as the picture allows."""
    letters = [np.array([[dot == "1" for dot in line] for line in LETTERS[k].split()]) for k in text]
    dots = np.pad(np.concatenate([np.pad(k, ((1, 1), (1, 0))) for k in letters], 1), ((0, 0), (0, 1)))
    plate = np.kron(dots, np.ones((DOT, DOT), bool))[: picture.shape[0], : picture.shape[1], None]
    top, left = (int(np.clip(at - n / 2, 0, whole - n)) for at, n, whole in zip((y, x), plate.shape, picture.shape))
    under = picture[top : top + plate.shape[0], left : left + plate.shape[1]]
    under[:] = np.where(plate, 255, under * 0.2)


def _ruler(points: np.ndarray) -> int:
    """The ray along which the turns lie farthest apart, of those that meet nearly all of them."""
    there, ray = np.isfinite(points[..., 0]), np.arange(points.shape[1])
    first, last, many = there.argmax(0), len(there) - 1 - there[::-1].argmax(0), there.sum(0)
    far = np.hypot(*(points[last, ray] - points[first, ray]).T)
    return int(np.where(many >= MANY * many.max(), np.nan_to_num(far), -1).argmax())


def draw_cut(scan: View, points: np.ndarray, filled: np.ndarray) -> np.ndarray:
    """The picture, rows x columns x RGB in 8 bits, of the scan with every turn on it.

    `points` holds the turns at one height, turns x rays x xyz in units and NaN where there is none, with the ray after the last
    one as the last. `filled` marks those that were filled in rather than seen.
    """
    z, points = np.nanmin(points[..., 2]), points[..., 1::-1]
    low, high = np.nanmin(points, (0, 1)) - MARGIN, np.nanmax(points, (0, 1)) + MARGIN
    while max(high - low) > WIDEST * scan.size and (coarser := scan.coarser()):
        scan = coarser
    whole = np.array(scan.shape)
    low, high = np.clip([low / scan.size - scan.half, high / scan.size - scan.half + 1], 0, whole[1:]).astype(int)
    plane = int(np.clip(round(z / scan.size - scan.half), 0, whole[0] - 1))
    grey = scan.read(((0, 0), *zip(low.tolist(), high.tolist())), planes=[plane])[0].astype(np.float32)
    dark, light = np.percentile(grey[grey > 0], (5, 99.7)) if (grey > 0).any() else (0, 1)
    grey = ndi.zoom(np.clip((grey - dark) / max(light - dark, 1e-9), 0, 1), LARGER, order=1, mode="nearest", grid_mode=True)

    y, x = np.moveaxis((points / scan.size - scan.half - low + 0.5) * LARGER - 0.5, -1, 0)
    cover, which = np.zeros(grey.shape, np.float32), np.zeros(grey.shape, np.uint8)
    for t, strength in enumerate(np.where(filled, FAINT, 1.0)):
        _trace(y[t], x[t], strength, t % len(COLOURS), LINE / 2, APART / scan.size * LARGER, cover, which)
    colours = np.array([list(bytes.fromhex(c)) for c in COLOURS], np.float32)
    picture = (1 - cover[..., None]) * (255 * DARK * grey[..., None]) + cover[..., None] * colours[which]

    ray = _ruler(points)
    for t in range(len(COLOURS), len(points), len(COLOURS)):
        if np.isfinite(y[t, ray]):
            _write(picture, str(t), y[t, ray], x[t, ray])
    long, foot = round(10_000 / UNIT / scan.size * LARGER), len(picture) - 4 * DOT
    if long < picture.shape[1] - 8 * DOT:
        picture[foot - DOT : foot, 4 * DOT : 4 * DOT + long] = 255
        _write(picture, "10 mm", foot - 6 * DOT, 4 * DOT + long / 2)
    return np.rint(picture).astype(np.uint8)
