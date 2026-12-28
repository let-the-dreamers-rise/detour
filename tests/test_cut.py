"""Tests of the picture of a cut through the counted roll."""

import numpy as np
import pytest

from detour import cut
from detour.lines import UNIT
from detour.volume import View

ANGLES = np.linspace(0, 2 * np.pi, 361)  # the last one is the first one again


class Slice:
    """A stand-in for a scan on disk, whose levels are cut out of functions of the place in units."""

    def __init__(self, brightness, wide, levels=1):
        self.brightness, self.wide, self.levels, self.asked = brightness, wide, levels, []

    def meta(self, level):
        if level >= self.levels:
            raise FileNotFoundError
        return {"shape": [50, self.wide >> level, self.wide >> level]}

    def read(self, level, box, only, planes):
        self.asked.append((level, planes))
        y, x = (np.arange(a, b) for a, b in box[1:])
        return self.brightness(level, planes[0], y[:, None], x)[None]


def rings(turns, first=100.0, pitch=20.0, middle=(400.0, 300.0), z=10.0):
    """Circles as turns, x, y and z in units."""
    r = first + pitch * np.arange(turns)[:, None]
    return np.dstack([middle[0] + r * np.cos(ANGLES), middle[1] + r * np.sin(ANGLES), np.full((turns, len(ANGLES)), z)])


def nothing(level, z, y, x):
    return np.zeros(np.broadcast_shapes(y.shape, x.shape), "u1")


def drawn(points, filled=None, brightness=nothing, wide=700, levels=1, size=1.0):
    scan = Slice(brightness, wide, levels)
    return cut.draw_cut(View(scan, 0, size), points, np.zeros(points.shape[:2], bool) if filled is None else filled), scan


def corner(points, size=1.0):
    """Where the picture begins, x and y in units."""
    return np.maximum(np.nanmin(points[..., :2], (0, 1)) - cut.MARGIN, 0) // size * size


def colour_at(picture, place, begin, size=1.0):
    """The strongest colour of the picture within a pixel of a place that is given in units, x and y."""
    column, row = np.rint(((place - begin) / size + 0.5) * cut.LARGER - 0.5).astype(int)
    near = picture[row - 1 : row + 2, column - 1 : column + 2].reshape(-1, 3).astype(int)
    return near[near.sum(1).argmax()]


@pytest.mark.parametrize("size", [1.0, 2.0])
def test_every_turn_lies_in_its_place_and_colour(size):
    points = rings(13, 50 * size, 20 * size, (400 * size, 350 * size))
    picture, _ = drawn(points, size=size)
    begin = corner(points, size)
    for t in range(13):
        for ray in (60, 150, 240, 330):  # none of them where the numbers stand
            assert np.abs(colour_at(picture, points[t, ray, :2], begin, size) - list(bytes.fromhex(cut.COLOURS[t % 10]))).max() <= 2
    between = (points[:-1] + points[1:])[:, 60, :2] / 2
    assert max(colour_at(picture, p, begin, size).max() for p in between) == 0


def test_filled_in_sheets_are_fainter_and_gaps_stay_open():
    points = rings(1)
    filled = np.zeros((1, 361), bool)
    filled[0, :90] = True
    points[0, 100:130] = np.nan
    points[0, 200:] = rings(1, first=170)[0, 200:]
    picture, _ = drawn(points, filled)
    begin, full = corner(points), np.array(list(bytes.fromhex(cut.COLOURS[0])))
    assert colour_at(picture, points[0, 45, :2], begin) == pytest.approx(cut.FAINT * full, abs=2)
    assert colour_at(picture, points[0, 150, :2], begin) == pytest.approx(full, abs=2)
    assert not colour_at(picture, rings(1)[0, 115, :2], begin).any()  # nothing was found there
    assert not colour_at(picture, (points[0, 199, :2] + points[0, 200, :2]) / 2, begin).any()  # and there the turn leaps


def test_the_scan_lies_under_the_turns_at_the_right_height():
    def brightness(level, z, y, x):
        """Bright right of x = 420 on the seventh plane only."""
        return np.where((x > 420) & (z == 7), 200, 50).astype("u1") + 0 * y.astype("u1")

    points = rings(2, z=7.3)
    picture, scan = drawn(points, brightness=brightness)
    begin = corner(points)
    assert scan.asked == [(0, [7])]
    left, right = (colour_at(picture, np.array(p), begin) for p in ([360.0, 300.0], [460.0, 300.0]))
    assert (left == 0).all() and right == pytest.approx(255 * cut.DARK, abs=1)
    edge = [colour_at(picture, np.array([x, 300.0]), begin)[0] for x in np.arange(415.0, 426.0)]
    assert np.argmax(np.diff(edge)) in (4, 5)


def test_a_wide_roll_is_drawn_from_a_coarser_level():
    points = rings(3, first=1500, pitch=100, middle=(1800, 1800))
    picture, scan = drawn(points, wide=3700, levels=4)
    assert [level for level, _ in scan.asked] == [2]  # 3,700 units are more than 1,600 voxels of level 0 and 1
    assert max(picture.shape[:2]) <= cut.LARGER * cut.WIDEST
    view = View(scan, 0).coarser().coarser()
    place = (points[1, 60, :2] / view.size - view.half + 0.5) * cut.LARGER - 0.5  # the picture begins at the edge of the scan
    column, row = np.rint(place).astype(int)
    assert picture[row, column] == pytest.approx(list(bytes.fromhex(cut.COLOURS[1])), abs=2)


def test_every_tenth_turn_carries_its_number(monkeypatch):
    said = []
    monkeypatch.setattr(cut, "_write", lambda picture, text, y, x: said.append((text, y, x)))
    points = rings(32, pitch=30)
    points[20:, :180] = np.nan  # the outer turns are found on the other side only
    points[:, 270, 0] += 200  # where the turns lie farthest from each other
    points[:20, 270, 0] -= 200
    drawn(points, wide=2300)
    assert [text for text, *_ in said] == ["10", "20", "30", "10 mm"]
    begin = corner(points)
    for t, (_, y, x) in zip((10, 20, 30), said):
        assert ((points[t, 270, :2] - begin + 0.5) * cut.LARGER - 0.5) == pytest.approx([x, y])


def test_letters_can_be_read_and_stay_inside_the_picture():
    picture = np.full((60, 100, 3), 100.0)
    cut._write(picture, "17", 0, 95)
    high, wide = 7 * cut.DOT, 9 * cut.DOT
    plate = picture[:high, -wide:, 0]
    assert (picture[high:] == 100).all() and (picture[:, :-wide] == 100).all()
    dots = plate[cut.DOT // 2 :: cut.DOT, cut.DOT // 2 :: cut.DOT] == 255
    assert ["".join(".#"[int(k)] for k in row) for row in dots] == [
        ".........",
        "..#..###.",
        ".##....#.",
        "..#....#.",
        "..#....#.",
        ".###...#.",
        ".........",
    ]
    assert (plate[plate < 255] == 20).all()


def test_the_bar_is_ten_millimetres_long():
    points = rings(2, first=900, middle=(1000, 1000))
    picture, _ = drawn(points, wide=2000)
    row = picture[-5 * cut.DOT + 2, :, 0]
    assert (row == 255).sum() == round(10_000 / UNIT * cut.LARGER)
    small, _ = drawn(rings(2))  # there is no room for it
    assert (small[-5 * cut.DOT + 2, : 8 * cut.DOT, 0] == 0).all()


def test_a_scan_without_any_papyrus_in_the_cut_stays_black():
    picture, _ = drawn(rings(1))
    assert picture.dtype == np.uint8 and (picture.max(2) == 0).mean() > 0.9
