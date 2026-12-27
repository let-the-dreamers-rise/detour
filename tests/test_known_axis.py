"""The program that measures how far an axis lies off the middle of the turns."""

import json
import re

import numpy as np
import pytest
from small_roll import CORE, PITCH, UM, axis_at, write_scroll
from test_known_turns import load

known_axis = load("known_axis")


def test_an_axis_is_as_many_sheets_off_as_it_was_moved_past(tmp_path, capsys):
    """Moving it inside the hollow core changes nothing; three sheets further out there are three more on one side and three less on the other."""
    names, files = write_scroll(str(tmp_path / "scroll"), "in"), []
    moved = {"right": 0.0, "in_the_core": CORE / 4, "in_the_turns": CORE / 2 + 1.5 * PITCH, "outside": CORE / 2 + 5 * PITCH}
    for name, by in moved.items():
        files.append(str(tmp_path / f"{name}.json"))
        with open(files[-1], "w") as f:
            json.dump({"control_points": [{"x": axis_at(z)[0] + by, "y": axis_at(z)[1], "z": z} for z in (0, 767)]}, f)
    assert known_axis.main([names[0], *files, *names[1:3], "--every", "3"]) == 0
    heights, *lines = capsys.readouterr().out.splitlines()
    assert heights.startswith("5 heights")
    off = [float(re.search(r": (\S+) sheets off", line)[1]) for line in lines]
    assert off[0] <= 0.5 and off[1] <= 0.5 and 2.5 <= off[2] <= 3.5 and np.isinf(off[3])
    apart = [float(re.search(r"; (\S+) mm from", line)[1]) for line in lines[1:]]
    assert apart == pytest.approx([by * UM / 1000 for by in list(moved.values())[1:]], abs=0.01)
