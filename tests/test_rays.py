"""Rays that meet the sheets squarely in a roll that was pressed flat and bent."""

import numpy as np
import pytest
from small_roll import CORE, PITCH, TURNS, UM, radius, round_the_core, write_scroll

from detour.lines import RAYS, UNIT, find_lines
from detour.rays import KNOT, START, UP, Rays, draw_rays, straight_rays
from detour.slabs import open_scroll, reach

HEIGHTS = np.arange(200.0, 500.0, 40.0)


@pytest.fixture(scope="module")
def pressed(tmp_path_factory):
    """The scroll, and the rays drawn in it."""
    names = write_scroll(str(tmp_path_factory.mktemp("pressed")), "out", pressed=True)
    scroll = open_scroll(names[0], names[2], names[4])
    return scroll, draw_rays(scroll.map, scroll.axis, HEIGHTS[0], HEIGHTS[-1], reach(scroll, HEIGHTS))


def squareness(rays, heights):
    """Cosine of the angle between every ray and the way straight out through the sheets, at points a step apart, and the points' distances from the core."""
    r = np.arange(START, rays.length - 2, 2.0)
    points = rays.place(heights[:, None, None], np.arange(RAYS)[None, :, None], r) / (UM / UNIT)
    out, _ = round_the_core(points[..., 1], points[..., 0], heights[:, None, None] / (UM / UNIT), pressed=True)
    middle = (out[..., 1:] + out[..., :-1]) / 2
    return np.diff(out) / 2.0, middle


def test_rays_meet_the_sheets_squarely(pressed):
    scroll, rays = pressed
    straight = straight_rays(scroll.axis, HEIGHTS[0], HEIGHTS[-1], rays.length)
    low = []
    for r in (rays, straight):
        square, out = squareness(r, HEIGHTS)
        inside = (out > CORE + PITCH) & (out < CORE + PITCH * TURNS)
        low.append(np.percentile(square[inside], 2))
    assert low[0] > 0.95 and low[1] < 0.75


def test_every_ray_meets_every_turn_once(pressed):
    """From the second turn on: the rays begin where a little papyrus lies further in, so that some of them may pass the first."""
    scroll, rays = pressed
    lines = find_lines(scroll.map, rays, HEIGHTS)
    at = np.repeat(np.arange(lines.count.size), lines.count.ravel())
    z = HEIGHTS[at // RAYS]
    y, x = rays.place(z, at % RAYS, lines.radius).T / (UM / UNIT)
    out, angle = round_the_core(x, y, z / (UM / UNIT), pressed=True)
    turn = (out - radius(0, angle, "out")) / PITCH
    whole = np.round(turn).astype(int)
    met = np.zeros((lines.count.size, TURNS + 1), int)
    np.add.at(met, (at, whole), 1)
    seam = np.isin(np.arange(len(met)), at[(angle < 0.01) | (angle > 0.99)])  # where a turn ends and the next begins
    assert seam.mean() < 0.1 and np.abs(turn - whole)[~seam[at]].max() * PITCH < 3.5  # a map's voxel is 2 units wide
    assert np.mean((met[~seam, 1:TURNS] == 1).all(1)) > 0.999 and met[~seam, 0].max() == 1 and met[~seam, TURNS].max() == 0


def test_rays_go_round_once_in_even_steps(pressed):
    """None is left out, and the way round starts where the angle does."""
    _, rays = pressed
    points = rays.place(HEIGHTS[3], np.arange(RAYS), CORE + PITCH * TURNS) / (UM / UNIT)
    _, angle = round_the_core(points[:, 1], points[:, 0], HEIGHTS[3] / (UM / UNIT), pressed=True)
    steps = np.linalg.norm(np.roll(points, -1, 0) - points, axis=1)
    assert steps.max() < 4 * steps.mean() and steps.min() > steps.mean() / 4
    turned = (np.diff(angle) + 0.5) % 1 - 0.5
    assert turned.min() > -0.001 and turned.sum() == pytest.approx(1, abs=0.01)  # it stands still along the straight sides of the core
    assert abs((angle[0] + 0.5) % 1 - 0.5) < 0.05


def test_rays_begin_on_one_smooth_line(pressed):
    """Otherwise the distances along two rays side by side tell nothing of where a sheet goes on."""
    _, rays = pressed
    begin = rays.place(rays.heights[1], np.arange(RAYS), START)
    steps = np.linalg.norm(np.roll(begin, -1, 0) - begin, axis=1)
    assert np.abs(np.diff(steps)).max() < steps.max() / 5  # they lie further apart along the hollow side


def test_a_ray_moves_little_from_height_to_height(pressed):
    _, rays = pressed
    assert np.diff(rays.heights) == pytest.approx(UP)
    k = slice(int(START / KNOT), int((CORE + PITCH * TURNS) / KNOT))
    assert np.linalg.norm(np.diff(rays.way[:, :, k], axis=0), axis=-1).max() < UP / 8


def test_the_rays_show_where_a_sheet_crosses_the_next_one():
    """Rays that run round a corner side by side: the outer ones have a longer way from sheet to sheet."""
    out = 400 + 10 * np.arange(20) + 40 * np.arange(2)[:, None]  # distance of every ray from the corner, in two cross-sections
    turned = np.arange(0, 700, KNOT) / out[..., None]
    rays = Rays(np.array([0.0, UP]), (out[..., None, None] * np.stack([np.sin(turned), np.cos(turned)], -1)).astype(np.float32))
    heights, r = np.arange(0, UP, 8), np.arange(40.0, 620, 20)
    start = np.arange(len(heights) * 20 + 1) * len(r)
    beside, above = rays.ahead(heights, start, np.tile(r, len(start) - 1).astype(np.float32)).reshape(2, len(heights), 20, -1)
    now = out[0] + 40 * heights[:, None] / UP
    assert np.allclose(beside[:, :-1], r * (now[:, 1:] / now[:, :-1])[..., None], atol=0.25)  # up to 15 units further
    assert np.allclose(above[:-1], r + r * (40 * 8 / UP / out[0])[:, None], atol=0.25)  # up to 4 units


def test_places_between_the_points_of_a_ray_are_interpolated():
    way = np.zeros((2, 2, 4, 2), np.float32)
    way[0, 1] = [[0, 0], [0, 32], [0, 64], [32, 64]]  # with a corner
    way[1] = way[0] + 10
    rays = Rays(np.array([100.0, 228.0]), way)
    found = rays.place(np.array([[100.0], [164.0], [228.0]]), 1, np.array([16.0, 80.0, np.nan, 96.0]))
    assert np.allclose(found[0, [0, 1, 3]], [[0, 16], [16, 64], [32, 64]])
    assert np.allclose(found[1, [0, 1, 3]] - found[0, [0, 1, 3]], 5) and np.allclose(found[2, [0, 1, 3]] - found[0, [0, 1, 3]], 10)
    assert np.isnan(found[:, 2]).all()
    assert np.array_equal(rays.at([50.0])[0], way[0]) and np.array_equal(rays.at([300.0], slice(1, 2))[0], way[1, 1:])
