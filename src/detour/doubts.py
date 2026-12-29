"""What a finished count says against itself, where nobody knows the answer.

The sheet has one inner edge, which runs along the whole height of the roll, so the innermost turn has the same number at every
height. A sheet keeps its number on its way up. And the papyrus of a turn looks alike at all heights (`heights.py`). A mistake
that goes through all heights alike breaks none of these rules.
"""

from concurrent.futures import ThreadPoolExecutor
from statistics import median_low

import numpy as np
from scipy.spatial import cKDTree

from .rays import RAYS, Rays
from .sheets import as_radius

WOUND = 0.3  # share of a slab's rays that a turn must meet to be its innermost or its outermost one
RAGGED = 4  # turns by which the innermost ones of two slabs may differ, as the inner edge of a scroll is hardly ever a clean line
ASKED = 8  # rays of which one is followed from row to row
NEAR = 12.0  # units, 0.11 mm: how far from a point its sheet is looked for in the next row
TORN = 0.5  # share of the followed points: where fewer keep their number, the rows are torn apart
APART = 16  # rows, 1.2 mm: torn places that lie closer together than this are named as one
NAMED = 5  # areas with other numbers than at the other heights that are described, the largest ones


def end_turns(stored) -> tuple[int | None, int | None]:
    """The innermost and the outermost turn of a slab (turns x rows x rays), None if it holds none."""
    wound = np.flatnonzero((stored > 0).mean((1, 2)) >= WOUND)
    return (int(wound[0]), int(wound[-1])) if len(wound) else (None, None)


def adrift(report: list[dict]) -> list[str]:
    """What to say of the slabs whose innermost turn has another number than in the others.

    Such a slab was numbered wrong as a whole, even if all its sheets are followed well.
    """
    held = [about for about in report if about["innermost_turn"] is not None]
    usual, said = median_low([about["innermost_turn"] for about in held]) if held else 0, []
    for about in held:
        (low, high), first = about["z"], about["innermost_turn"]
        if abs(first - usual) > RAGGED:
            said.append(
                f"From z {low:.0f} to {high:.0f} the innermost turn is {first}, at other heights {usual}. A scroll has only one inner "
                f"end, so the turns there are probably numbered {abs(first - usual)} too {'low' if first < usual else 'high'}."
            )
    return said


def kept_numbers(stored, heights, rays: Rays, workers: int = 1) -> np.ndarray:
    """For every row but the last, the share of its points whose nearest point in the next row has the same turn. NaN where none is near.

    Nearest in space, of any turn: rays bend from row to row, so a sheet need not lie equally far along the same ray in both.
    Points that were filled in are not followed, but they may be met.
    """

    def points(row, some, only_seen):
        radius = as_radius(stored[:, row][:, some], only_seen)
        turn, ray = np.nonzero(np.isfinite(radius))
        return turn, rays.place(np.full(len(turn), heights[row]), some[ray], radius[turn, ray])

    def share(row):
        turn, here = points(row, np.arange(ASKED // 2, RAYS, ASKED), True)
        above, there = points(row + 1, np.arange(RAYS), False)
        if not (len(turn) and len(above)):
            return np.nan
        away, nearest = cKDTree(there).query(here, distance_upper_bound=NEAR)
        met = np.isfinite(away)
        return np.mean(above[nearest[met]] == turn[met]) if met.any() else np.nan

    with ThreadPoolExecutor(workers) as pool:
        return np.array(list(pool.map(share, range(len(heights) - 1))), float)


def torn_apart(kept, heights) -> list[list[float]]:
    """The lowest and the greatest height of every place where most sheets don't keep their number from row to row."""
    rows = np.flatnonzero(np.asarray(kept) < TORN)
    places = np.split(rows, np.flatnonzero(np.diff(rows) > APART) + 1) if len(rows) else []
    return [[float(heights[at[0]]), float(heights[at[-1] + 1])] for at in places]


def torn_in_words(places: list) -> list[str]:
    """What to say of these places."""
    return [
        f"Between z {low:.0f} and {high:.0f} most sheets don't keep their number from one row of points to the next. "
        "So a turn may have another number on either side of this place."
        for low, high in places
    ]


def odds_in_words(areas: list) -> list[str]:
    """What to say of the areas whose papyrus looks like that of another turn at the other heights, see `heights.at_odds`."""
    said = []
    for about in areas[:NAMED]:
        (low, high), (first, last), short = about["z"], about["turns"], about["short"]
        said.append(
            f"From z {low:.0f} to {high:.0f}, turns {first} to {last} look like turns {first + short} to {last + short} at other heights. "
            f"So they are probably numbered {abs(short)} too {'low' if short > 0 else 'high'}."
        )
    if len(areas) > NAMED:
        said.append(f"{len(areas) - NAMED} smaller areas like these are listed in roll.json, under at_odds.")
    return said
