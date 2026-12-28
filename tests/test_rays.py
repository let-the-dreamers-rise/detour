"""Rays that meet the sheets squarely in a roll that was pressed flat and bent."""

import numpy as np
import pytest
from small_roll import CORE, PITCH, TURNS, UM, radius, round_the_core, write_scroll

from detour.axis import Axis
from detour.lines import RAYS, UNIT, find_lines
from detour.rays import (
    KNOT,
    SIDE,
    START,
    UP,
    Rays,
    Section,
    draw_rays,
    straight_rays,
)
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
    """All but one in a thousand: where a voxel of the map sticks out, a ray may touch a sheet twice within its thickness."""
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
    assert np.mean((met[~seam, :TURNS] == 1).all(1)) > 0.999 and met[~seam, TURNS].max() == 0


def test_no_ray_runs_back_in_a_fold():
    """A roll folded into a V, of which only the way of the sheets is given. Between its arms, rays at even distances turn round.

    With the balance alone, 4% of all steps lead back and 15% cross the sheets at less than 53 degrees. The arms are thinner
    than a cell in the middle, so a few rays cannot help it.
    """
    size, cells, arm, thick, half = 16.0, 190, 700.0, 500.0, np.radians(25)

    def out(y, x):  # distance from the core, a slit in the form of a V
        along = [np.clip(s * y * np.sin(half) + x * np.cos(half), 0, arm) for s in (-1, 1)]
        return np.min([np.hypot(y - s * t * np.sin(half), x - t * np.cos(half)) for s, t in zip((-1, 1), along)], axis=0)

    corner = -cells / 2 * size
    y, x = np.mgrid[:cells, :cells] * size + size / 2 + corner
    ny, nx = out(y + 4, x) - out(y - 4, x), out(y, x + 4) - out(y, x - 4)
    steep, roll = np.maximum(np.hypot(ny, nx), 1e-9), out(y, x) < thick
    section = Section(corner, corner, size, -nx / steep, ny / steep, roll * np.minimum(steep / 8, 1), roll * size / PITCH)
    far = arm + thick
    heat = section.heat(0, 30, far)
    level, within = section.sheets_within(heat)
    start = np.interp(0.05, within, level)
    way, _ = section.rays(section.round(heat, start, 0, 30, far), heat, start, 0, 30, far, 90)
    away = out(way[..., 0], way[..., 1])
    square = np.diff(away, axis=1)[(away[:, 1:] < thick - 40) & (away[:, :-1] > 40)] / KNOT
    assert np.mean(square < 0) < 0.015 and np.mean(square < 0.8) < 0.13
    assert within[-1] == pytest.approx(thick / PITCH, rel=0.1)


def test_no_ray_is_caught_where_a_few_turn_round():
    """A small whirl near the core of an even field. A ray that was followed round and round it was missing all the way out."""
    size, cells = 16.0, 120
    corner, far = -cells / 2 * size, (cells / 2 - 3) * size
    y, x = np.mgrid[: cells + 1, : cells + 1] * size + corner
    section = Section(corner, corner, size, *np.zeros((3, cells, cells)), np.full((cells, cells), 0.5))
    whirl = 0.06 * np.exp(-((y - 240) ** 2 + (x - 48) ** 2) / (2 * 32**2))
    way, _ = section.rays((section.angle(0, 0) + whirl) % 1, np.minimum(np.hypot(y, x) / far, 1), 0.1, 0, 0, far, 28)
    away = np.hypot(way[..., 0], way[..., 1])[:, int(START / KNOT) :]
    assert np.diff(away, axis=1).min() > -2 and away[:, -1].min() > 0.8 * np.median(away[:, -1])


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


def test_rays_follow_an_axis_that_runs_to_the_side():
    """More cross-sections are drawn there, and only there."""
    z = np.array([0.0, 1000, 1100, 1104, 1500, 2000])
    x, y = np.array([0.0, 100, 1300, 1300, 1300, 1300]), np.array([0.0, 0, 0, 90, 90, 90])
    axis = Axis(z, x, y, "1,200 units to the side within 100 of height")
    rays = straight_rays(axis, 0.0, 2000.0, 500.0)
    heights = rays.heights
    step, regular = np.diff(heights), UP * np.arange(17)
    assert set(regular) <= set(heights) and heights[-1] == 2048 and (heights % 8 == 0).all()
    close, aside = step < UP, np.hypot(*np.diff(axis.at(heights), axis=0).T)
    assert heights[:-1][close].min() == 896 and heights[1:][close].max() == 1152
    assert aside.max() <= SIDE and 2 * aside[close].max() > SIDE  # no closer than needed
    at = np.arange(4.0, 2000, 8)
    begin = rays.place(at, np.zeros(len(at), int), np.zeros(len(at)))[:, ::-1]
    assert np.hypot(*(begin - axis.at(at)).T).max() < SIDE / 2


def test_no_cross_sections_are_added_where_the_axis_is_steep():
    axis = Axis(np.array([0.0, 5000]), np.array([0.0, 5000]), np.zeros(2), "as much to the side as upwards")
    assert (np.diff(straight_rays(axis, 40.0, 4000.0, 300.0).heights) == UP).all()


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
