import json
import os

import numcodecs
import numpy as np
import pytest

from detour import Prediction
from detour.axis import Axis
from detour.lines import RAYS, Lines, Ring, _learn, across_border, add_up, find_lines
from detour.rays import KNOT, UP, Rays, straight_rays
from detour.turns import Wishes
from detour.volume import View

SHAPE, CENTRE, TURNS, PITCH = (64, 384, 384), (190.0, 194.0), 8, 14.0
AXIS = Axis([0.0], [CENTRE[0]], [CENTRE[1]], "test")
HEIGHTS = np.arange(0, 64, 2)
STRAIGHT = straight_rays(AXIS, 0, 64, 160)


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
    return find_lines(View(roll_map, 0), STRAIGHT, HEIGHTS, r0=72, r1=160, workers=1)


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


def alike(far, lines, size):
    """Whether two readings of the map give the same lines, but for one step on the few rays with points just between two voxels."""
    same = far.count == lines.count
    a, b = (v.radius[np.repeat(same.ravel(), v.count.ravel())] for v in (far, lines))
    off = np.abs(a / size - b)
    return same.mean() > 0.999 and np.mean(off > 1e-3) < 0.005 and off.max() <= 0.5 + 1e-3


def test_a_map_with_voxels_of_another_size_gives_the_same_lines(roll_map, lines):
    size = 2.5
    axis = Axis([0.0], [CENTRE[0] * size], [CENTRE[1] * size], "test")
    rays = straight_rays(axis, 0, 64 * size, 160 * size)
    big = find_lines(View(roll_map, 0, size), rays, HEIGHTS * size, r0=72 * size, r1=160 * size, step=0.5 * size, workers=1)
    assert alike(big, lines, size)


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
    far = find_lines(View.of(Finer(), 2, 2, 1.0), straight_rays(axis, 0, 256, 640), fine(HEIGHTS), r0=288, r1=640, step=2.0, workers=1)
    assert alike(far, lines, 4)


def test_a_sheet_that_a_ray_begins_in_is_left_out(roll_map, lines):
    """Only a part of it is seen, so its middle would be wrong."""
    start = np.float64(lines.radius[lines.start[RAYS // 8] + 2])  # the middle of a sheet on this ray
    later = find_lines(View(roll_map, 0), STRAIGHT, HEIGHTS[:1], r0=start, r1=160, workers=1)
    a, b = later.start[RAYS // 8 : RAYS // 8 + 2]
    assert np.allclose(later.radius[a:b], lines.radius[lines.start[RAYS // 8] + 3 : lines.start[RAYS // 8 + 1]], atol=0.5)


def test_workers_do_not_change_the_lines(roll_map, lines):
    again = find_lines(View(roll_map, 0), STRAIGHT, HEIGHTS, r0=72, r1=160, workers=2)
    assert np.array_equal(again.count, lines.count) and np.array_equal(again.radius, lines.radius)


def test_a_roll_too_wide_for_the_memory_is_read_sector_by_sector(roll_map, lines, monkeypatch):
    """Then only what lies on the borders of the sectors is downloaded again, and not the whole roll for every few heights."""
    calls, folder = [], roll_map.path

    def urlopen(url, timeout):
        calls.append(url)
        return open(url.replace("https://store", folder), "rb")

    monkeypatch.setattr("detour.volume.urllib.request.urlopen", urlopen)
    room = sum(os.path.getsize(f"{folder}/0/{name}") for name in os.listdir(f"{folder}/0")) // 3
    far = find_lines(View(Prediction("https://store", keep=room), 0), STRAIGHT, HEIGHTS, r0=72, r1=160, workers=1)
    parts = [url for url in calls if not url.endswith(".zarray")]
    assert len(parts) < 2 * len(set(parts))
    assert np.array_equal(far.count, lines.count) and np.array_equal(far.radius, lines.radius)


def solve(ring, seam=-1):
    """Turns of all patches: following lines are one turn apart unless that breaks links."""
    p, q = ring.order()
    a, b, n = add_up(ring.patch[p], ring.patch[q], np.ones(len(p)))
    la, lb, lw = ring.links
    sa, sb, sw = ring.seam
    d = np.r_[np.ones(len(a)), np.zeros(len(la)), np.full(len(sa), seam)].astype(int)
    up, down = np.r_[0.6 * n, 5 * lw, 5 * sw], np.r_[0.4 * n, 5 * lw, 5 * sw]
    wishes = Wishes()
    wishes.add(np.r_[a, la, sa], np.r_[b, lb, sb], d, up, down)
    return wishes.number(ring.patches)


def test_a_hole_and_a_second_skin_do_not_shift_the_turns(lines):
    ring = Ring.of(lines, STRAIGHT)
    turn, off = true_turn(lines)
    k = (ring.patch >= 0) & (off < 1.5)
    assert k.mean() > 0.94
    shift = solve(ring)[ring.patch[k]] - turn[k]
    assert np.mean(shift == np.median(shift)) > 0.999


def test_patches_hold_one_line_of_a_ray_and_one_turn(lines):
    ring = Ring.of(lines, STRAIGHT)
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
    low = Ring.of(Lines(lines.count[:half], lines.radius[:cut], lines.heights[:half]), STRAIGHT)
    high = Ring.of(Lines(lines.count[half:], lines.radius[cut:], lines.heights[half:]), STRAIGHT)
    turn, off = true_turn(lines)
    a, b, w = across_border(low, high, STRAIGHT)

    def of(ring, turn, off):
        t = np.full(ring.patches, -99)
        k = (ring.patch >= 0) & (off < 1.5)
        t[ring.patch[k]] = turn[k]
        return t

    ta, tb = of(low, turn[:cut], off[:cut])[a], of(high, turn[cut:], off[cut:])[b]
    k = (ta > -99) & (tb > -99)
    assert w.sum() > 0.9 * lines.count[half].sum()
    assert np.sum(w[k] * (ta[k] == tb[k])) > 0.999 * np.sum(w[k])


def uneven_rays():
    """Rays straight out from the axis, each of which begins at another place: the same sheet lies up to 12 units further along the next ray, and
    up to 9 further on the next row. Real rays do this where they run round a fold side by side."""
    angle = np.arange(RAYS) * 2 * np.pi / RAYS
    begin = np.array([600 + 350 * np.sin(8 * angle), 600 + 350 * np.sin(8 * angle) + 150 * np.cos(5 * angle)])
    out = np.arange(0, 1600, KNOT) - begin[..., None]
    way = np.stack([CENTRE[1] + out * np.sin(angle)[:, None], CENTRE[0] + out * np.cos(angle)[:, None]], -1)
    return Rays(np.array([0.0, UP]), way.astype(np.float32)), begin


def uneven_lines(z):
    """What these rays meet of the roll at some heights, and the turn of every line."""
    _, begin = uneven_rays()
    turns = np.arange(TURNS + 1)
    r = turn_radius(turns, np.arange(RAYS)[:, None] * 2 * np.pi / RAYS, z[:, None, None])
    r = r + (begin[0] + (begin[1] - begin[0]) * z[:, None] / UP)[..., None]
    return Lines(np.full((len(z), RAYS), len(turns), np.uint8), r.ravel().astype(np.float32), z), np.tile(turns, len(z) * RAYS)


def mixed(ring, turn):
    """Share of the lines whose patch holds mostly lines of another turn."""
    a, _, n = add_up(ring.patch, turn, np.ones(len(turn)))
    return 1 - np.maximum.reduceat(n, np.flatnonzero(np.r_[True, a[1:] != a[:-1]])).sum() / n.sum()


def test_a_sheet_is_followed_to_rays_on_which_it_lies_further_out():
    """More than half of what lies between two sheets further out, so that the nearest line on the next ray is one of the next sheet."""
    lines, turn = uneven_lines(np.arange(0, 128.0, 8))
    ring = Ring.of(lines, uneven_rays()[0])
    assert mixed(ring, turn) == 0
    of = np.zeros(ring.patches, int)
    of[ring.patch] = turn
    for (a, b, w), further in ((ring.links, 0), (ring.seam, -1)):
        assert w[of[b] - of[a] == further].sum() > 0.9999 * w.sum() > 100
    assert ring.patches < 2 * len(turn) / 16**2  # most patches could be joined
    blind = Ring.of(lines, straight_rays(AXIS, 0, 128, 1600))  # as if every sheet lay as far along the next ray
    assert mixed(blind, turn) > 0.1


def test_a_border_is_crossed_where_the_sheets_lie_further_out():
    lines, turn = uneven_lines(np.arange(0, 128.0, 8))
    rays, cut, half = uneven_rays()[0], lines.start[8 * RAYS], 8
    parts = (Lines(lines.count[:half], lines.radius[:cut], lines.heights[:half]), Lines(lines.count[half:], lines.radius[cut:], lines.heights[half:]))
    rings = [Ring.of(v, rays) for v in parts]
    of = [np.zeros(r.patches, int) for r in rings]
    of[0][rings[0].patch], of[1][rings[1].patch] = turn[:cut], turn[cut:]
    a, b, w = across_border(*rings, rays)
    assert w[of[0][a] == of[1][b]].sum() > 0.9999 * w.sum() > 0.95 * lines.count[half].sum()


def test_links_show_where_sheets_that_run_aslant_to_the_rays_go_on():
    """The rays let expect every sheet as far out on the next ray, but there it lies up to 5 units further."""
    angle, z, turns = np.arange(RAYS) * 2 * np.pi / RAYS, np.arange(0, 256.0, 8), np.arange(40)
    apart = np.cumsum(np.random.default_rng(3).uniform(9, 19, len(turns)))
    r = (600 + 382 * np.sin(3 * angle)[None, :, None] + 0.4 * z[:, None, None] + apart).astype(np.float32)
    start = np.arange(len(z) * RAYS + 1) * len(turns)
    beside, above = np.array([r.ravel()] * 2)
    _learn(r.ravel(), beside, above, start, len(z), RAYS)
    off = beside.reshape(r.shape)[:, :-1] - r[:, 1:]
    assert np.abs(r[:, :-1] - r[:, 1:]).max() > 4.9 and np.percentile(np.abs(off), 99) < 0.5
    assert np.percentile(np.abs(above.reshape(r.shape)[:-1] - r[1:]), 99) < 0.5  # 3.2 units on every row


def test_no_lines_are_followed_to_nothing():
    count = np.zeros((4, RAYS), np.uint8)
    count[1, 5] = 1
    ring = Ring.of(Lines(count, np.array([100.0], np.float32), np.arange(4) * 8.0), STRAIGHT)
    assert len(ring.links[0]) == len(ring.seam[0]) == 0 and (ring.patch == -1).all()
    assert len(across_border(ring, ring, STRAIGHT)[0]) == 0
