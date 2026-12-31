"""The benchmark that reads off the raw scan how exactly surfaces follow the papyrus."""

import os

import numpy as np
import pytest
import tifffile
from small_roll import SHAPE, axis_at, radius, write_scroll
from test_known_turns import load

from detour.lines import UNIT

main = load("papyrus_edge").main
INNER = -2  # units from the line that the map shows to where the papyrus of the small roll begins


@pytest.fixture(scope="module")
def roll(tmp_path_factory):
    folder = tmp_path_factory.mktemp("scan")
    return folder, write_scroll(str(folder), "out")


def write_turns(folder, off):
    """Turns 2 to 8 of the small roll with a point every 8 units, each `off` units outside its papyrus; `off` is a function of the angle."""
    for turn in range(2, 9):
        a = np.arange(0, 1, 8 / (2 * np.pi * radius(turn, 0.5, "out")))
        z = np.arange(8, SHAPE[0] - 8, 4.0)[:, None] * np.ones(len(a))
        r = (radius(turn, a, "out") + off(a)) / 2
        x, y = axis_at(z)
        os.makedirs(folder / f"t{turn:03d}")
        for name, values in zip("xyz", (x + r * np.cos(2 * np.pi * a), y + r * np.sin(2 * np.pi * a), z)):
            tifffile.imwrite(folder / f"t{turn:03d}" / f"{name}.tif", values.astype(np.float32))
    return str(folder)


def judged(capsys, roll, *sets, heights=(0, SHAPE[0]), more=()):
    """What the script prints for each of the surfaces: the share of patches, the distance and the spread, and how many patches count."""
    main([*sets, *roll[1][1:], "--heights", *map(str, heights), *more])
    lines = capsys.readouterr().out.splitlines()
    rows = {line.split()[0]: line.split() for line in lines[2:]}
    return {name: (float(row[1][:-1]), float(row[2]), float(row[4])) for name, row in rows.items()}, int(lines[0].split()[0].replace(",", ""))


def test_tells_exact_surfaces_from_wavy_ones(roll, tmp_path, capsys):
    exact = write_turns(tmp_path / "exact", lambda a: 0 * a)
    deeper = write_turns(tmp_path / "deeper", lambda a: 0 * a + 2)
    wavy = write_turns(tmp_path / "wavy", lambda a: 1.5 * np.sin(6 * np.pi * a))
    rows, many = judged(capsys, roll, f"exact={exact}", f"deeper={deeper}", f"wavy={wavy}")
    assert many > 300
    assert rows["exact"][1] == pytest.approx(INNER * UNIT, abs=0.25 * UNIT) and rows["exact"][2] < 0.2 * UNIT
    assert rows["deeper"][1] == pytest.approx((INNER - 2) * UNIT, abs=0.25 * UNIT) and rows["deeper"][2] < 0.2 * UNIT  # its depth is no fault
    assert rows["wavy"][2] == pytest.approx(1.05 * 1.5 * UNIT, rel=0.15)  # the quartiles of a wave lie at 0.71 of its height
    assert min(row[0] for row in rows.values()) > 95


def test_reads_only_places_between_the_heights(roll, tmp_path, capsys):
    exact = write_turns(tmp_path / "exact", lambda a: 0 * a)
    for path in (tmp_path / "exact").glob("*/*.tif"):
        upright = tmp_path / "upright" / path.parent.name / path.name  # each of its rows runs from one end of the roll to the other
        upright.parent.mkdir(parents=True, exist_ok=True)
        tifffile.imwrite(upright, tifffile.imread(path).T)
    whole, many = judged(capsys, roll, f"upright={tmp_path / 'upright'}", f"exact={exact}")
    part, fewer = judged(capsys, roll, f"upright={tmp_path / 'upright'}", f"exact={exact}", heights=(192, 384))
    assert 0 < fewer < 0.4 * many and whole["exact"][0] > 95 and part["exact"][0] > 95


def test_does_not_depend_on_whose_places_are_read(roll, tmp_path, capsys):
    wavy = write_turns(tmp_path / "wavy", lambda a: 1.5 * np.sin(6 * np.pi * a))
    exact = write_turns(tmp_path / "exact", lambda a: 0 * a)
    rows, _ = judged(capsys, roll, f"wavy={wavy}", f"exact={exact}")
    assert rows["exact"][2] < 0.2 * UNIT and rows["wavy"][2] == pytest.approx(1.05 * 1.5 * UNIT, rel=0.15)


def test_reads_a_share_of_the_blocks_and_surfaces_of_a_coarser_level(roll, tmp_path, capsys):
    exact = write_turns(tmp_path / "exact", lambda a: 0 * a)
    for path in (tmp_path / "exact").glob("*/*.tif"):
        half = tmp_path / "half" / path.parent.name / path.name
        half.parent.mkdir(parents=True, exist_ok=True)
        tifffile.imwrite(half, (tifffile.imread(path) - 0.5) / 2)
    whole, many = judged(capsys, roll, f"exact={exact}", f"half={tmp_path / 'half'}@2")
    part, fewer = judged(capsys, roll, f"exact={exact}", more=("--share", "0.4"))
    assert whole["half"] == pytest.approx(whole["exact"], abs=0.1) and 0 < fewer < 0.7 * many
    assert part["exact"][2] < 0.2 * UNIT


def test_takes_a_list_of_folders(roll, tmp_path, capsys):
    exact = write_turns(tmp_path / "exact", lambda a: 0 * a)
    (tmp_path / "some.txt").write_text(f"{exact}/t003\n{exact}/t005\n\n")
    some, many = judged(capsys, roll, f"some={tmp_path / 'some.txt'}", f"exact={exact}")
    _, fewer = judged(capsys, roll, f"one={exact}/t003", f"exact={exact}")
    assert some["some"] == some["exact"] and 0 < fewer < 0.6 * many  # turn 3 is the shorter one


def test_refuses_surfaces_that_lie_on_no_common_sheet(roll, tmp_path):
    exact, between = write_turns(tmp_path / "exact", lambda a: 0 * a), write_turns(tmp_path / "between", lambda a: 0 * a + 8)
    with pytest.raises(ValueError, match="Too few patches"):
        main([f"exact={exact}", f"between={between}", *roll[1][1:], "--heights", "0", str(SHAPE[0])])
