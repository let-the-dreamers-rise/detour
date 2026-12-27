import json
import os

import numcodecs
import numpy as np
import pytest

from detour import Prediction
from detour.axis import Axis
from detour.lines import RAYS, Lines, Ring, across_border, add_up, courses, find_lines
from detour.turns import number
from detour.volume import View

SHAPE, CENTRE, TURNS, PITCH = (64, 384, 384), (190.0, 194.0), 8, 14.0
AXIS = Axis([0.0], [CENTRE[0]], [CENTRE[1]], "test")
HEIGHTS = np.arange(0, 64, 2)


def turn_radius(t, angle, z=0.0):
    """Turn t of a roll that winds inwards as the angle grows: at the end of the last ray it goes on as turn t - 1 at ray 0."""
    return 62 + PITCH * (t - angle / (2 * np.pi)) + 2 * np.sin(3 * angle) + 0.02 * z


@pytest.fixture(scope="module")
def roll_map(tmp_path_factory):
    """A surface prediction of the roll, 4 voxels thick, with a hole in turn 4 and a second skin beside turn 5."""
    folder = str(tmp_path_factory.mktemp("roll"))
    z, y, x = np.meshgrid(*[np.arange(n) for n in SHAPE], indexing="ij", sparse=True)
    r, a = np.hypot(x - CENTRE[0], y - CENTRE[1]), np.arctan2(y - CENTRE[1], x - CENTRE[0]) % (2 * np.pi)
    vol = np.zeros(SHAPE, "u1")
    for t in range(-1, TURNS + 1):
        near = np.abs(r - turn_radius(t, a, z)) < 2
        if t == 4:
            near &= ~((np.abs(a - 2.0) < 0.25) & (np.abs(z - 30) < 14))
        vol |= near.astype("u1")
        if t == 5:
            vol |= ((np.abs(r - turn_radius(t, a, z) - 6) < 1.5) & (np.abs(a - 4.0) < 0.3) & (np.abs(z - 36) < 14)).astype("u1")
    vol[:, (r < 70)[0]] = 0
    codec = numcodecs.Blosc(cname="zstd", clevel=1)
    os.makedirs(f"{folder}/0")
    meta = {"zarr_format": 2, "shape": SHAPE, "chunks": [64] * 3, "dtype": "|u1", "order": "C", "filters": None}
    with open(f"{folder}/0/.zarray", "w") as h:
        json.dump(meta | {"compressor": codec.get_config(), "fill_value": 0, "dimension_separator": "."}, h)
    for i in np.ndindex(1, 6, 6):
        with open(f"{folder}/0/" + ".".join(map(str, i)), "wb") as h:
            h.write(codec.encode(np.ascontiguousarray(255 * vol[tuple(slice(c * 64, (c + 1) * 64) for c in i)])))
    return Prediction(folder)


@pytest.fixture(scope="module")
def lines(roll_map):
    return find_lines(View(roll_map, 0), AXIS, HEIGHTS, r0=72, r1=160, workers=1)


def test_planes_are_read_as_in_a_whole_box(roll_map):
    planes = np.array([0, 3, 30, 31, 63, 70])  # the last one lies outside
    box = ((0, 64), (-5, 300), (100, 390))
    whole = roll_map.read(0, ((0, 71), *box[1:]))
    assert whole.any() and np.array_equal(roll_map.read(0, box, planes=planes), whole[planes])


def true_turn(lines):
    """The turn every line belongs to and how far it lies from it."""
    cell = np.repeat(np.arange(lines.count.size), lines.count.ravel())
    angle, z = cell % RAYS * 2 * np.pi / RAYS, lines.heights[cell // RAYS]
    d = np.abs([lines.radius - turn_radius(t, angle, z) for t in range(-1, TURNS + 1)])
    return d.argmin(0) - 1, d.min(0)


def test_every_line_lies_in_the_middle_of_a_predicted_sheet(lines):
    off = true_turn(lines)[1]
    inside = (lines.radius > 75) & (lines.radius < 157)  # a sheet that crosses the first or last radius is cut there
    assert np.mean(off[inside] < 0.8) > 0.99  # the rest is the second skin beside turn 5
    angle = np.arange(RAYS) * 2 * np.pi / RAYS
    r = np.array([turn_radius(t, angle, lines.heights[:, None]) for t in range(-1, TURNS + 1)])
    wanted = ((r > 78) & (r < 154)).sum(0)
    cell = np.repeat(np.arange(lines.count.size), lines.count.ravel())
    found = np.bincount(cell[(lines.radius > 78) & (lines.radius < 154)], minlength=lines.count.size).reshape(wanted.shape)
    clear = ((np.abs(r - 78) > 1) & (np.abs(r - 154) > 1)).all(0)
    extra = np.where(clear, found - wanted, 0)

    def near(a, z, wide, high):
        return (np.abs(angle - a) < wide)[None] & (np.abs(lines.heights - z) < high)[:, None]

    assert (extra[~near(2.0, 30, 0.26, 15) & ~near(4.0, 36, 0.31, 15)] == 0).all()
    assert (extra[near(2.0, 30, 0.2, 12) & clear] == -1).all()  # the hole in turn 4
    assert (extra[near(4.0, 36, 0.28, 12) & clear] == 1).all()  # the second skin beside turn 5


def test_a_map_of_another_scan_is_read_through_its_transform(roll_map, lines):
    moved = Axis([0.0], [CENTRE[0] * 2 + 7], [CENTRE[1] * 2], "test")
    half = find_lines(View(roll_map, 0), moved, HEIGHTS * 2, r0=144, r1=320, step=1.0, workers=1, warp=lambda p: (p - [0, 0, 7]) / 2)
    assert np.array_equal(half.count, lines.count)
    assert np.abs(half.radius / 2 - lines.radius).max() < 1e-3


def test_a_map_with_voxels_of_another_size_gives_the_same_lines(roll_map, lines):
    size = 2.5
    axis = Axis([0.0], [CENTRE[0] * size], [CENTRE[1] * size], "test")
    big = find_lines(View(roll_map, 0, size), axis, HEIGHTS * size, r0=72 * size, r1=160 * size, step=0.5 * size, workers=1)
    assert np.array_equal(big.count, lines.count)
    assert np.abs(big.radius / size - lines.radius).max() < 1e-3


def test_a_coarse_level_is_read_where_it_lies(roll_map, lines):
    """The first voxel of level 2 covers voxels 0 to 3 of level 0, so its middle lies at 1.5 of them, not at 0."""

    class Finer:
        def meta(self, level):
            return roll_map.meta(0)

        def read(self, level, box, only=None, planes=None):
            return roll_map.read(0, box, only, planes)

    def fine(v):
        return 4 * np.asarray(v, float) + 1.5

    axis = Axis([0.0], [fine(CENTRE[0])], [fine(CENTRE[1])], "test")
    far = find_lines(View.of(Finer(), 2, 2, 1.0), axis, fine(HEIGHTS), r0=288, r1=640, step=2.0, workers=1)
    assert np.array_equal(far.count, lines.count)
    assert np.abs(far.radius / 4 - lines.radius).max() < 1e-3


def test_workers_do_not_change_the_lines(roll_map, lines):
    again = find_lines(View(roll_map, 0), AXIS, HEIGHTS, r0=72, r1=160, workers=2)
    assert np.array_equal(again.count, lines.count) and np.array_equal(again.radius, lines.radius)


def test_courses_follow_a_bent_warp():
    warp = lambda p: p + np.c_[p[:, 1] * 0.01, 1e-5 * p[:, 2] ** 2, 0 * p[:, 0]]
    c = courses(AXIS, [10.0, 50.0], np.arange(0, RAYS, 100), 4.0, warp=warp)
    r, a = 777.0, np.arange(0, RAYS, 100) * 2 * np.pi / RAYS
    p = np.c_[np.full(len(a), 50.0), CENTRE[1] + r * np.sin(a), CENTRE[0] + r * np.cos(a)]
    assert np.abs(c[1] @ [1, r, r * r] - warp(p) / 4).max() < 1e-6


def solve(ring, seam=-1):
    """Turns of all patches: following lines are one turn apart unless that breaks links."""
    p, q = ring.order()
    a, b, n = add_up(ring.patch[p], ring.patch[q], np.ones(len(p)))
    la, lb, lw = ring.links
    sa, sb, sw = ring.seam
    d = np.r_[np.ones(len(a)), np.zeros(len(la)), np.full(len(sa), seam)].astype(int)
    up, down = np.r_[0.6 * n, 5 * lw, 5 * sw], np.r_[0.4 * n, 5 * lw, 5 * sw]
    return number(ring.patches, np.r_[a, la, sa], np.r_[b, lb, sb], d, up, down)


def test_a_hole_and_a_second_skin_do_not_shift_the_turns(lines):
    ring = Ring.of(lines)
    turn, off = true_turn(lines)
    k = (ring.patch >= 0) & (off < 1.5)
    assert k.mean() > 0.94
    shift = solve(ring)[ring.patch[k]] - turn[k]
    assert np.mean(shift == np.median(shift)) > 0.999


def test_patches_hold_one_line_of_a_ray_and_one_turn(lines):
    ring = Ring.of(lines)
    turn, off = true_turn(lines)
    cell = np.repeat(np.arange(lines.count.size), lines.count.ravel())
    k = ring.patch >= 0
    held = np.c_[ring.patch[k], cell[k]]
    assert len(np.unique(held, axis=0)) == len(held)
    k &= off < 1.5
    low, high = np.full(ring.patches, 99), np.full(ring.patches, -99)
    np.minimum.at(low, ring.patch[k], turn[k])
    np.maximum.at(high, ring.patch[k], turn[k])
    assert (high[low < 99] == low[low < 99]).all()
    size = np.bincount(ring.patch[ring.patch >= 0])
    assert size.max() == 32 * 32  # full patches grow twice, from 8 by 8 to 32 by 32


def test_two_rings_go_on_as_each_other_over_their_border(lines):
    start, half = lines.start, 16
    cut = start[half * RAYS]
    low = Ring.of(Lines(lines.count[:half], lines.radius[:cut], lines.heights[:half]))
    high = Ring.of(Lines(lines.count[half:], lines.radius[cut:], lines.heights[half:]))
    turn, off = true_turn(lines)
    a, b, w = across_border(low, high)

    def of(ring, turn, off):
        t = np.full(ring.patches, -99)
        k = (ring.patch >= 0) & (off < 1.5)
        t[ring.patch[k]] = turn[k]
        return t

    ta, tb = of(low, turn[:cut], off[:cut])[a], of(high, turn[cut:], off[cut:])[b]
    k = (ta > -99) & (tb > -99)
    assert w.sum() > 0.9 * lines.count[half].sum()
    assert np.sum(w[k] * (ta[k] == tb[k])) > 0.999 * np.sum(w[k])
