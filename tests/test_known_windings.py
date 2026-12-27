import json
import os

import numpy as np
import pytest
from small_roll import TURNS, axis_at, radius
from test_known_turns import AWAY, HEIGHTS, load, papyrus, write

from detour.axis import load_axis
from detour.rays import RAYS, straight_rays
from detour.windings import write_windings

known_windings = load("known_windings")
EVERY = 40  # rays of which one is used


@pytest.fixture(params=["in", "out"])
def roll(request, tmp_path):
    """The axis of a roll, a hand-verified sheet of it, half as fine and six times round, and where rays from the axis meet all turns."""
    with open(tmp_path / "axis.json", "w") as f:
        json.dump({"control_points": [dict(zip("xyz", (*axis_at(z), z))) for z in (0, 767)]}, f)
    write(tmp_path / "known", papyrus(2.3 + 0.01 * np.arange(600), request.param, AWAY) / 2)
    r = radius(np.arange(TURNS)[:, None, None], np.arange(RAYS)[None, None] / RAYS, request.param) / 2
    return request.param, tmp_path, np.broadcast_to(r, (TURNS, len(HEIGHTS), RAYS)).copy()


def ask(folder, r, capsys, turned=False, near="56"):
    """Writes the turn numbers as `r` has them (turns x heights x rays) and returns what the program says about them."""
    axis = load_axis(str(folder / "axis.json"))
    write_windings(str(folder / "windings"), r, HEIGHTS, straight_rays(axis, HEIGHTS[0], HEIGHTS[-1], 160), 3, 1 / 2, (1, EVERY))
    if turned:
        turn_round(folder / "windings")
    options = ["--axis", str(folder / "axis.json"), "--sheet", str(folder / "known"), "--scale", "2", "--voxel-um", "10", "--near", near]
    assert known_windings.main([str(folder / "windings"), *options]) == 0
    said = capsys.readouterr().out
    return json.loads(said[said.index("{") :])


def turn_round(folder):
    """The same rays from their outer end inwards, with numbers that grow the way the ray goes, as the official model writes some of its rays."""
    for name in os.listdir(folder):
        if not os.path.isdir(folder / name):
            continue
        v = {k: np.load(folder / name / f"{k}.npy") for k in ("ray_origin_zyx", "ray_step_zyx", "crossing_offsets", "crossing_t", "crossing_level")}
        first, last = v["crossing_offsets"][:-1], v["crossing_offsets"][1:] - 1
        ray = np.repeat(np.arange(len(first)), last + 1 - first)
        back = first[ray] + last[ray] - np.arange(len(ray))
        v["ray_origin_zyx"] = v["ray_origin_zyx"] + v["crossing_t"][last][:, None] * v["ray_step_zyx"]
        v["crossing_t"] = v["crossing_t"][last][ray] - v["crossing_t"][back]
        v["ray_step_zyx"], v["crossing_level"] = -v["ray_step_zyx"], -v["crossing_level"][back]
        for k, value in v.items():
            np.save(folder / name / f"{k}.npy", value)


@pytest.mark.parametrize("turned", [False, True])
def test_right_numbers_are_right(roll, capsys, turned):
    _, folder, r = roll
    said = ask(folder, r, capsys, turned)
    rays = len(HEIGHTS) * RAYS // EVERY
    assert said["rays"] == rays and said["crossings"] == rays * TURNS
    assert said["on_the_sheet"] == rays * 6  # the known sheet goes round six times
    assert {int(k): v["pairs"] for k, v in said["turns_apart"].items()} == {k: rays * (6 - k) for k in (1, 2, 3, 5)}
    assert all(v["right"] == 1 for v in said["turns_apart"].values())


def test_a_turn_that_was_missed_shows_in_every_pair_across_it(roll, capsys):
    """On half of the rays, turn 5 was not seen, and all turns outside it got the number of the one before."""
    _, folder, r = roll
    wrong = np.arange(RAYS) % (2 * EVERY) == 0
    r[5:, :, wrong] = np.concatenate([r[6:], np.full_like(r[:1], np.nan)])[..., wrong]
    said = ask(folder, r, capsys)
    assert said["on_the_sheet"] == len(HEIGHTS) * RAYS // EVERY * 5.5
    apart = said["turns_apart"]
    assert 1 > apart["2"]["right"] > apart["3"]["right"] > apart["5"]["right"] == 0.5
    assert apart["1"]["right"] == 1  # the two turns beside the missing one are now asked as two apart


def test_only_crossings_on_the_sheet_are_asked(roll, capsys):
    """Crossings that lie halfway to the next turn say nothing about this sheet."""
    _, folder, r = roll
    r[4] += 4.5
    said = ask(folder, r, capsys, near="30")
    assert said["on_the_sheet"] == len(HEIGHTS) * RAYS // EVERY * 5


@pytest.mark.parametrize("low, says", [("900", "no surface"), ("201", "no crossings")])
def test_other_heights_are_refused(roll, capsys, low, says):
    _, folder, r = roll
    ask(folder, r, capsys)
    options = ["--axis", str(folder / "axis.json"), "--sheet", str(folder / "known"), "--scale", "2", "--voxel-um", "10"]
    with pytest.raises(ValueError, match=says):
        known_windings.main([str(folder / "windings"), *options, "--z0", low])
