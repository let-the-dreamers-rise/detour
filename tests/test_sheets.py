import numpy as np
import pytest

from detour.lines import RAYS, Lines
from detour.sheets import (
    Course,
    clean_sheets,
    cut_jumps,
    piece_shares,
    sheet_lines,
    widen,
)

TURNS, PITCH = 7, 12.0
HEIGHTS = np.arange(0, 192, 8)
ANGLE = np.arange(RAYS) * 2 * np.pi / RAYS


def turn_radius(t, angle=ANGLE, z=HEIGHTS[:, None]):
    """Turn t of a roll that winds inwards as the angle grows: at the end of the last ray it goes on as turn t - 1 at ray 0."""
    return 80 + PITCH * (t - angle / (2 * np.pi)) + 3 * np.sin(2 * angle) + 0.05 * z


def as_lines(sheets, turns=None, ahead=None):
    """Lines, their turn numbers and where they should go on, from a stack of sheets that give a line wherever they are not NaN.

    `ahead` holds two more stacks: where the sheets should lie on the next ray and on the next row, if not as far out as here.
    """
    turns = np.arange(len(sheets)) if turns is None else np.asarray(turns)
    s = np.stack(sheets).reshape(len(sheets), -1)
    order = np.argsort(s, 0, kind="stable")
    k = np.isfinite(np.take_along_axis(s, order, 0)).T

    def flat(v):
        return np.take_along_axis(np.reshape(v, s.shape), order, 0).T[k]

    lines = Lines(k.sum(1).reshape(len(HEIGHTS), RAYS).astype(np.uint8), flat(s).astype(np.float32), HEIGHTS.astype(float))
    return lines, turns[order].T[k], np.stack([flat(v) for v in ((s, s) if ahead is None else ahead)]).astype(np.float32)


@pytest.fixture()
def roll():
    return [turn_radius(t) for t in range(TURNS)]


def pieces(sheet, seam=-1):
    return piece_shares(np.moveaxis(sheet, 1, 0), seam)


def test_a_whole_roll_comes_back_as_one_sheet(roll):
    sheet, seen = clean_sheets(*as_lines(roll))
    assert np.nanmax(np.abs(sheet - np.stack(roll))) < 1e-4
    assert np.isfinite(sheet).mean() > 0.999 and np.array_equal(seen, np.isfinite(sheet))
    assert len(pieces(sheet)) == 1


def test_pieces_are_measured_across_holes_and_the_ends_of_turns(roll):
    sheet = np.stack(roll)
    sheet[3, :, 700] = np.nan  # cuts the strip in two: turns 6 to 3 before it, turns 3 to 0 behind it
    sheet[5, 8:16, 200:300] = np.nan  # a hole that the papyrus runs round
    first = np.concatenate([sheet[3, :, :700].ravel(), sheet[4:].ravel()])
    share = np.nansum(first) / np.nansum(sheet)
    assert pieces(sheet) == pytest.approx([share, 1 - share], rel=1e-4)


def test_small_holes_are_filled_and_large_ones_stay(roll):
    small, large = roll[3].copy(), roll[5].copy()
    small[10:14, 700:760] = np.nan  # 4 rows high
    small[:, 1000:1008] = np.nan  # 8 rays wide
    large[4:20, 300:400] = np.nan
    roll[3], roll[5] = small, large
    sheet, seen = clean_sheets(*as_lines(roll))
    for i, j in [(slice(10, 14), slice(700, 760)), (slice(None), slice(1000, 1008))]:
        assert np.abs(sheet[3, i, j] - turn_radius(3)[i, j]).max() < 0.2 and not seen[3, i, j].any()
    assert np.isnan(sheet[5, 4:20, 300:400]).all()
    assert np.isfinite(sheet[5, :, 290:300]).all() and np.isfinite(sheet[5, :4]).all()


def test_a_hole_over_the_end_of_a_turn_is_filled_from_the_turn_it_goes_on_as(roll):
    roll[4], roll[3] = roll[4].copy(), roll[3].copy()
    roll[4][:, -4:], roll[3][:, :4] = np.nan, np.nan
    sheet, seen = clean_sheets(*as_lines(roll))
    assert np.abs(sheet[4, :, -4:] - turn_radius(4)[:, -4:]).max() < 0.2 and not seen[4, :, -4:].any()
    assert np.abs(sheet[3, :, :4] - turn_radius(3)[:, :4]).max() < 0.2


def test_a_sheet_that_changes_layers_is_cut_there(roll):
    """From ray 800 on all numbers are one too high, as after a missed sheet."""
    wrong = [np.where(np.arange(RAYS) < 800, turn_radius(t), turn_radius(t - 1)) for t in range(TURNS)]
    sheet, _ = clean_sheets(*as_lines(wrong))
    assert np.isnan(sheet[1:, :, 799:801]).all()
    assert np.isfinite(sheet[1:, :, 780:795]).all() and np.isfinite(sheet[1:, :, 805:820]).all()
    found = pieces(sheet)
    assert len(found) >= TURNS and found[0] < 1.6 / TURNS  # no piece is longer than the longest turn


def uneven_roll():
    """The roll on rays that are not equally long from sheet to sheet, and where its sheets lie on the next ray and on the next row.

    Up to 12 units further out from one ray to the next, and as much further in 12 rays later.
    """
    t = np.arange(TURNS + 1)[:, None, None]
    sheets = np.stack([turn_radius(q) for q in range(TURNS + 1)]) + 46 * (1 - np.cos(ANGLE * RAYS / 24)) * (0.5 + t / 14) * (1 + HEIGHTS[:, None] / 400)
    after = np.concatenate([sheets[1:, :, 1:], sheets[:-1, :, :1]], 2)
    above = np.concatenate([sheets[1:, 1:], sheets[1:, -1:]], 1)
    return sheets[1:], (after, above)


def test_a_sheet_is_kept_where_it_lies_further_out_on_the_next_ray():
    sheets, ahead = uneven_roll()
    assert np.nanmax(np.abs(ahead[0] - sheets)) > 11
    whole = sheets.copy()
    sheets[3, 10:14, 700:760], sheets[4, :, 1000:1008] = np.nan, np.nan  # small holes
    lines, turn, way = as_lines(sheets, ahead=ahead)
    sheet, seen = clean_sheets(lines, turn, way)
    assert np.isfinite(sheet).mean() > 0.999 and np.array_equal(seen, np.isfinite(sheets) & np.isfinite(sheet))
    assert np.nanmax(np.abs(sheet - whole)) < 1.5  # in the holes the turns beside them show the way, about a tenth of a gap off
    assert np.nanmax(np.abs(sheet - whole)[seen]) < 1e-3
    assert len(pieces(sheet)) == 1
    lost, _ = clean_sheets(lines, turn, np.stack([lines.radius] * 2))
    assert np.isfinite(lost).mean() < 0.8  # as if all rays were equally long


def test_a_sheet_that_changes_layers_is_cut_also_between_uneven_rays():
    sheets, (after, above) = uneven_roll()
    wrong = [np.concatenate([v[1:, :, :800], v[:-1, :, 800:]], 2) for v in (sheets, after, above)]
    wrong[1][:, :, 799] = after[1:, :, 799]
    sheet, _ = clean_sheets(*as_lines(wrong[0], ahead=wrong[1:]))
    assert np.isnan(sheet[:, :, 799:801]).all()
    assert np.isfinite(sheet[:, :, 780:795]).all() and np.isfinite(sheet[:, :, 805:820]).all()


def test_sheets_are_cut_between_two_parts_that_do_not_fit(roll):
    """As at the border of two slabs: from row 12 on turns 4 to 6 are one turn too far in."""
    sheet = np.stack(roll).astype(np.float32)
    sheet[4:, 12:] = np.stack(roll)[3:6, 12:]
    sheet[3, 12:] = np.nan
    lines, turn = sheet_lines(sheet, HEIGHTS.astype(float))
    assert np.array_equal(np.sort(lines.radius), np.sort(sheet[np.isfinite(sheet)])) and turn.max() == TURNS - 1
    cut_jumps(sheet, Course.of(lines, turn, np.stack([lines.radius] * 2), TURNS, -1))
    assert np.isnan(sheet[4:, 11:13]).all() and np.isfinite(sheet[:3]).all() and np.isfinite(sheet[4:, :11]).all() and np.isfinite(sheet[4:, 13:]).all()


def test_of_a_split_sheet_the_ply_on_the_writing_side_is_kept(roll):
    outer = np.full_like(roll[2], np.nan)
    outer[:, 500:900] = roll[2][:, 500:900] + 4
    sheet, _ = clean_sheets(*as_lines([*roll, outer], [*range(TURNS), 2]))
    assert np.nanmax(np.abs(sheet - np.stack(roll))) < 1e-4


def test_a_lone_wrong_line_is_left_out(roll):
    roll[3] = roll[3].copy()
    roll[3][12, 640:643] += 9
    sheet, seen = clean_sheets(*as_lines(roll))
    assert np.abs(sheet[3, 12, 640:643] - turn_radius(3)[12, 640:643]).max() < 0.2 and not seen[3, 12, 640:643].any()


def test_the_other_winding_direction(roll):
    mirrored = [r[:, ::-1] for r in roll]
    sheet, _ = clean_sheets(*as_lines(mirrored), seam=1)
    assert np.isfinite(sheet).mean() > 0.999
    assert len(pieces(sheet, 1)) == 1
    wrong, _ = clean_sheets(*as_lines(mirrored), seam=-1)
    assert len(pieces(wrong, -1)) == TURNS
    wide = widen(np.stack(mirrored), 5, 1)
    assert np.abs(np.diff(wide[2:-1], axis=-1)).max() < 0.1  # the papyrus goes on smoothly on both sides
    assert np.abs(np.diff(widen(np.stack(roll), 5, -1)[2:-1], axis=-1)).max() < 0.1


def test_lines_without_a_turn_are_not_used(roll):
    lines, turn, ahead = as_lines(roll)
    sheet, _ = clean_sheets(lines, np.where(turn == 2, -1, turn), ahead)
    assert np.isnan(sheet[2]).all() and np.isfinite(sheet[3]).mean() > 0.99
