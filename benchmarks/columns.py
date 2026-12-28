"""Does the writing agree with the count? Tests the turns of a scroll by the columns of writing on them.

    python benchmarks/columns.py strip book

`strip` is what `detour-roll` wrote, and `book` what `detour-book` made of it. The columns were written at an even distance, and the
count knows nothing of them. Where it has lost a turn, or has counted one twice, the columns on one side are out of step with those on
the other, and an even row of columns fits better if it may break there. The script says how much better, for the turns as they were
counted. Then it takes out one turn after the other, and puts one after the other in twice, and says how often the writing shows it.
"""

import argparse
import csv
import os
import sys

import numpy as np
from numba import njit

from detour.columns import SLACK, STIFF, beginnings, find_columns, rhythm
from detour.strip import FINE, MANY, Reading, Strip, numbered_turns
from detour.where import finished

TRIES = 40  # random orders of the turns
OFF = 8.0  # millimetres by which a turn has to be longer or shorter than the columns are apart, for its loss to put them clearly out of step
BREAK = 0.45  # by what share of the distance two columns may be nearer or further than they should, where the row breaks
ENDS = 4  # columns that have to stand on either side of a break: a shorter end finds a better place by chance


@njit(cache=True)
def row_ends(clear, least, most):
    """The score of the best even row of columns that ends at every place."""
    best, middle, half = clear.copy(), (least + most) / 2, max((most - least) / 2, 1)
    for x in range(least, len(clear)):
        top = 0.0
        for last in range(max(x - most, 0), x - least + 1):
            top = max(top, best[last] - STIFF * ((x - last - middle) / half) ** 2)
        best[x] += top
    return best


@njit(cache=True)
def gains(clear, borders, least, most):
    """How much better an even row of columns fits if it may break at each of some borders."""
    left, right = row_ends(clear, least, most), row_ends(clear[::-1], least, most)[::-1]
    whole, middle, out = left[-most:].max(), (least + most) / 2, np.zeros(len(borders))
    near, far = int(middle * (1 - BREAK)), int(middle * (1 + BREAK))
    for k, border in enumerate(borders):
        top = -np.inf
        for a in range(max(border - far, 0), border + 1):
            for b in range(max(border, a + near), min(a + far, len(clear) - 1) + 1):
                top = max(top, left[a] + right[b])
        out[k] = top - whole
    return out


def test(parts: list[np.ndarray], pixel: float) -> dict:
    """What the writing says of the turns, given in reading order: the share of ink in their pixels, `pixel` millimetres wide."""
    wide = np.array([part.shape[1] for part in parts])

    def strip(order):
        return np.concatenate([parts[k] for k in order], 1)

    def best_break(order):
        """At which border a break helps most, and how much."""
        borders = np.cumsum(wide[order])[:-1]
        found = gains(beginnings(strip(order), pixel), borders, *(round(distance * (1 + way * SLACK)) for way in (-1, 1)))
        found[(borders < ENDS * distance) | (borders > wide[order].sum() - ENDS * distance)] = -np.inf
        return int(np.argmax(found)), float(found.max())

    counted = np.arange(len(parts))
    begins = find_columns(strip(counted), pixel)
    if not len(begins):
        raise ValueError("No columns stand out on this strip.")
    distance = float(np.median(np.diff(begins)))
    random = np.random.default_rng(1)
    out = {"columns": len(begins), "distance_mm": distance * pixel, "clearly": rhythm(beginnings(strip(counted), pixel), pixel)[1]}
    out["random"] = [rhythm(beginnings(strip(random.permutation(counted)), pixel), pixel)[1] for _ in range(TRIES)]
    _, out["as_counted"] = best_break(counted)
    borders, out["turns"] = np.cumsum(wide)[:-1], []
    for k in counted[1:-1]:
        if borders[k - 1] < ENDS * distance or borders[k] > wide.sum() - ENDS * distance:
            continue
        shown = []
        for order, border in ((np.delete(counted, k), k - 1), (np.insert(counted, k, k), k)):
            at, gain = best_break(order)
            shown.append(gain > out["as_counted"] and abs(at - border) <= 1)
        out["turns"].append((int(k), abs(wide[k] - distance) * pixel >= OFF, *shown))
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("roll", help="folder that detour-roll wrote")
    p.add_argument("book", help="folder that detour-book wrote")
    args = p.parse_args(argv)
    _, scan = finished(args.roll, "spiral-inputs.json")
    folder = os.path.join(args.book, "turns")
    turns = [turn for turn in numbered_turns(args.roll) if os.path.exists(os.path.join(folder, f"{os.path.basename(turn.path)}.tif"))]
    with open(os.path.join(args.book, "readings.csv"), newline="") as f:
        readings = [Reading(row["surface"], row["picture"], row["published"] == "True") for row in csv.DictReader(f)]
    strip = Strip(turns, folder, readings, turns[0].step / FINE * scan["scroll"]["voxel_size_um"] / 1000)
    found = test(np.split(strip.ink, np.round(strip.starts[1:-1] / MANY).astype(int), 1), strip.pixel * MANY)
    print(f"{found['columns']} columns, one every {found['distance_mm'] / 10:.1f} cm, clear by {found['clearly']:.1f} standard errors")
    print(f"the same turns in random order, {TRIES} times: {np.median(found['random']):.1f} typically, {max(found['random']):.1f} at most")
    print(f"as counted, a break in the row makes it fit better by {found['as_counted']:.2f} at most")
    for far, says in ((True, f"at least {OFF:.0f} mm longer or shorter than the columns are apart"), (False, "nearly as long as the columns are apart")):
        some = [row[2:] for row in found["turns"] if row[1] == far]
        lost, twice = (sum(shown) for shown in zip(*some)) if some else (0, 0)
        print(f"{len(some)} turns {says}: the writing shows {lost} of them when they are left out, and {twice} when they are counted twice")
    return 0


if __name__ == "__main__":
    sys.exit(main())
