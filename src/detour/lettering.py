"""Letters for pictures, drawn with a round pen, so that no font has to be there, and what a picture says at its foot.

A letter is a few lines between the points of a grid. Capitals stand in its rows 0 to 6, and the tails of small letters reach down to row 8.
"""

import numpy as np

HIGH = 7  # rows of the grid that a capital takes up, with the width of the pen
DEEP = 9  # and a letter with its tail
APART = 2  # columns from the right end of a letter to the left end of the next one
BLANK = 3  # columns that a space adds
FOOT = 0.018  # share of a picture's width, or of four times its height if that is less, that is the height of the capitals at its foot
LEAST, MOST = 16, 80  # pixels that it is at least and at most
INK = (24, 16, 10)
SHAPES = {  # every line by the points that it joins, each by its column and its row
    "0": "10 30 41 45 36 16 05 01 10", "1": "02 20 26", "2": "01 10 30 41 42 06 46", "3": "01 10 30 41 42 33 44 45 36 16 05|13 33",
    "4": "36 30 04 44", "5": "40 00 02 32 43 45 36 16 05", "6": "41 30 10 01 05 16 36 45 43 32 12 03", "7": "00 40 16",
    "8": "10 30 41 42 33 13 02 01 10|33 44 45 36 16 05 04 13", "9": "05 16 36 45 41 30 10 01 03 14 34 43",
    "A": "06 20 46|14 34", "B": "00 30 41 42 33 03|33 44 45 36 06 00", "C": "41 30 10 01 05 16 36 45", "D": "00 30 41 45 36 06 00",
    "E": "40 00 06 46|03 33", "F": "40 00 06|03 33", "G": "41 30 10 01 05 16 36 45 43 23", "H": "00 06|40 46|03 43", "I": "00 06",
    "J": "40 45 36 16 05", "K": "00 06|40 03 46", "L": "00 06 46", "M": "06 00 24 40 46", "N": "06 00 46 40",
    "O": "10 30 41 45 36 16 05 01 10", "P": "06 00 30 41 42 33 03", "Q": "10 30 41 45 36 16 05 01 10|24 46", "R": "06 00 30 41 42 33 03|23 46",
    "S": "41 30 10 01 02 13 33 44 45 36 16 05", "T": "00 40|20 26", "U": "00 05 16 36 45 40", "V": "00 26 40", "W": "00 16 22 36 40",
    "X": "00 46|40 06", "Y": "00 23 40|23 26", "Z": "00 40 06 46",
    "a": "42 46|43 32 12 03 05 16 36 45", "b": "00 06|03 12 32 43 45 36 16 05", "c": "43 32 12 03 05 16 36 45", "d": "40 46|43 32 12 03 05 16 36 45",
    "e": "04 44 43 32 12 03 05 16 36 45", "f": "30 20 11 16|02 32", "g": "42 47 38 18 07|43 32 12 03 05 16 36 45", "h": "00 06|03 12 32 43 46",
    "i": "02 06|00", "j": "22 27 18 08|20", "k": "00 06|32 04 36", "l": "00 05 16", "m": "02 06|03 12 23 26|23 32 43 46", "n": "02 06|03 12 32 43 46",
    "o": "12 32 43 45 36 16 05 03 12", "p": "02 08|03 12 32 43 45 36 16 05", "q": "42 48|43 32 12 03 05 16 36 45", "r": "02 06|03 12 32",
    "s": "43 32 12 03 14 34 45 36 16 05", "t": "10 15 26 36|02 32", "u": "02 05 16 36 45|42 46", "v": "02 26 42", "w": "02 16 23 36 42",
    "x": "02 46|42 06", "y": "02 26|42 18 08", "z": "02 42 06 46",
    ".": "06", ",": "16 07", ":": "03|06", "-": "03 33", "_": "07 47", "+": "03 43|21 25", "/": "07 40", "(": "10 01 05 16", ")": "00 11 15 06",
    "?": "01 10 30 41 42 24|26",
}  # fmt: skip


def letters(text: str, high: int) -> np.ndarray:
    """A line of text as a picture: how much of every pixel the pen covers, 0 to 1. A capital is `high` pixels high. A letter that is not
    known here becomes a question mark."""
    lines, x = [], 0
    for letter in text:
        if letter == " ":
            x += BLANK
            continue
        shape = [[(x + int(point[0]), int(point[1])) for point in line.split()] for line in SHAPES.get(letter, SHAPES["?"]).split("|")]
        lines += [(line[max(k - 1, 0)], point) for line in shape for k, point in enumerate(line) if k or len(line) == 1]
        x = max(point[0] for line in shape for point in line) + APART
    pixel = HIGH / high  # rows and columns of the grid
    out = np.zeros((round(DEEP / pixel), round(max(x - APART + 1, 0) / pixel)), np.float32)
    rows, columns = ((np.arange(n) + 0.5) * pixel - 0.5 for n in out.shape)
    for (left, top), (right, bottom) in lines:
        near = [np.flatnonzero((at > min(ends) - 1) & (at < max(ends) + 1)) for at, ends in ((rows, (top, bottom)), (columns, (left, right)))]
        y, x = rows[near[0], None] - top, columns[near[1]] - left
        wide, deep = right - left, bottom - top
        along = np.clip((x * wide + y * deep) / max(wide**2 + deep**2, 1), 0, 1)
        off = np.hypot(x - along * wide, y - along * deep)
        part = np.ix_(*near)
        out[part] = np.maximum(out[part], np.clip((0.5 - off) / pixel + 0.5, 0, 1))
    return out


def with_foot(picture: np.ndarray, words: str, um: float) -> np.ndarray:
    """A picture (rows x columns x RGB) on white paper, with a bar 1 cm long under it and what it shows. `um` is the size of a pixel in micrometres."""
    high = round(float(np.clip(min(picture.shape[1], 4 * picture.shape[0]) * FOOT, LEAST, MOST)))
    long, size, says = round(10_000 / um), letters("1 cm", high), letters(words, high)
    at = np.cumsum([0, long + high, size.shape[1] + 2 * high])
    black = np.zeros((3 * high, max(picture.shape[1], at[2] + says.shape[1] + high)), np.float32)
    thick = max(high // 5, 2)
    black[high + (high - thick) // 2 :][:thick, :long] = 1
    for begin, text in zip(at[1:], (size, says)):
        black[high : high + text.shape[0], begin : begin + text.shape[1]] = text
    foot = np.rint(255 - black[..., None] * (255 - np.array(INK))).astype(np.uint8)
    beside = np.full((picture.shape[0], foot.shape[1] - picture.shape[1], 3), 255, np.uint8)
    return np.concatenate([np.concatenate([picture, beside], 1), foot])
