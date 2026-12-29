"""The benchmark that asks whether the writing goes on below the published layers of a scroll."""

import csv
import importlib.util
import os
import sys

import numpy as np
import pytest
import tifffile

BENCHMARKS = os.path.join(os.path.dirname(__file__), "..", "benchmarks")
spec = importlib.util.spec_from_file_location("below", os.path.join(BENCHMARKS, "below.py"))
below = importlib.util.module_from_spec(spec)
sys.modules["below"] = below
spec.loader.exec_module(below)

EDGE = 28.0  # millimetres down the sheet at which the published layers end here
LONG = 56.0  # and at which the sheet ends


@pytest.fixture(autouse=True)
def fewer_orders(monkeypatch):
    monkeypatch.setattr(below, "ORDERS", 500)


def page(off=lambda column: 0.0, seed=0, columns=12):
    """Strips of columns whose lines stand 4.4 to 5 mm apart. Below the edge the lines of a column are `off` by so many lines."""
    random = np.random.default_rng(seed)
    down = np.arange(round(LONG / below.GRID)) * below.GRID
    reader = np.where(down <= EDGE, below.PUBLISHED, below.OWN)
    place, ink, bounds = [], [], []
    for column in range(columns):
        apart, first = random.uniform(4.4, 5.0), random.uniform(0, 5)
        bounds.append((column + 1, columns - column, columns - column - 1))
        for strip in range(4):
            phase = (down - first) / apart + np.where(reader == below.OWN, off(column), 0)
            line = np.clip(np.cos(2 * np.pi * phase), 0, None) + random.normal(0, 0.4, len(down))
            place.append(columns - column - (strip + 0.5) / 4)
            ink.append(np.clip(0.1 + 0.3 * line, 0, 1))
    many, none = len(place), np.zeros(1)
    return below.Measured(
        np.array(place), np.full(many, EDGE), np.zeros(many), np.array(ink), np.tile(reader, (many, 1)), none, none, np.zeros((1, 2)), none[0], np.array(bounds, float)
    )


def test_an_even_row_of_lines_is_a_wave_of_one():
    down = np.arange(1000) * below.GRID
    reader = np.full(1000, below.OWN)
    found = below.wave(np.cos(2 * np.pi * (down - 1.2) / 4.6), reader, below.OWN, down, 5, 28)
    best = np.abs(found).argmax()
    assert below.PERIODS[best] == pytest.approx(4.6, abs=0.03)
    assert abs(found[best]) == pytest.approx(1, abs=0.1)
    assert -np.angle(found[best]) / (2 * np.pi) * 4.6 == pytest.approx(1.2, abs=0.15)
    reader[:500] = below.PUBLISHED
    assert below.wave(np.ones(1000), reader, below.OWN, down, 5, 28) is None


def test_lines_that_go_on_stand_where_the_ones_above_say():
    found = below.lines(page(), 0, 12)
    assert (len(found["columns"]), found["strips"]) == (12, 48)
    assert np.abs(found["off"]).max() < 0.15
    assert found["fit"] > max(0.8, found["chance"].max())


def test_lines_that_are_off_are_seen():
    half = below.lines(page(off=lambda column: 0.5), 0, 12)
    assert half["fit"] < -0.8 and np.abs(half["off"]).min() > 0.35
    anywhere = below.lines(page(off=lambda column: np.random.default_rng(column).uniform()), 0, 12)
    assert np.mean(anywhere["chance"] >= anywhere["fit"]) > 0.02


def strip(goes_on, seed=0, length=1500.0):
    """The ink along a strip above the edge and below it: columns of 55 to 71 mm with margins of 15 mm between them."""
    random = np.random.default_rng(seed)

    def columns():
        ink, at = np.zeros(int(length)), -random.uniform(0, 78)
        while at < length:
            wide = random.uniform(55, 71)
            ink[max(int(at), 0) : max(int(at + wide), 0)] = 1
            at += wide + 15
        return ink

    above = columns()
    under = above if goes_on else columns()
    along = np.arange(1, length - 1, 2.5)
    ink = [0.05 + 0.2 * part[along.astype(int)] * random.uniform(0.5, 1.5, len(along)) for part in (above, under, under)]
    none = np.zeros(1)
    empty = np.zeros((1, 10))
    return below.Measured(none, none, none, empty, empty, along, ink[0], np.stack(ink[1:], 1), np.array(length), np.zeros((1, 3)))


def test_margins_that_go_on_lie_under_the_ones_above():
    found = below.margins(strip(True), 0)
    assert found["length"] == pytest.approx(1500, abs=10)
    assert found["fit"] > max(0.6, found["moved"].max())
    assert len(found["best"]) > 10 and np.mean(np.abs(found["best"]) <= below.NEAR) > 0.8


def test_other_margins_do_not():
    shares = []
    for seed in range(5):
        found = below.margins(strip(False, seed), 0)
        shares.append(np.mean(found["moved"] >= found["fit"]))
    assert min(shares) > 0.002 and np.median(shares) > 0.05


def test_measured_from_a_strip_and_its_book(tmp_path):
    """One turn of 5 x 4 cm, published down to 2 cm and read by us for 12.5 mm more. Its last quarter was not read at all."""
    rows, columns, step = 400, 536, 0.1  # points, and millimetres between them
    turn = tmp_path / "strip" / "turns" / "t007"
    turn.mkdir(parents=True)
    y, x = np.mgrid[:rows, :columns] * step * 1000 / below.UM
    points = np.stack([x + 5, np.full_like(x, 9.0), y + 5], -1).astype(np.float32)
    points[:, 30:33] = -1  # a crack
    for k, axis in enumerate("xyz"):
        tifffile.imwrite(turn / f"{axis}.tif", points[..., k])
    ink = np.zeros((4 * rows, 4 * columns), np.uint8)
    ink[(np.arange(4 * rows) * step / 4 % 4.6) < 2.3] = 200
    reading = np.full(ink.shape, 2, np.uint16)
    reading[800:1300] = 3
    reading[1300:] = 1
    reading[:, 1600:] = 1
    pages = tmp_path / "book" / "turns"
    pages.mkdir(parents=True)
    tifffile.imwrite(pages / "t007.tif", ink)
    tifffile.imwrite(pages / "t007-reading.tif", reading)
    with open(tmp_path / "book" / "readings.csv", "w", newline="") as f:
        csv.writer(f).writerows([("number", "surface", "published"), (2, "w001", True), (3, "t007", False)])
    with open(tmp_path / "book" / "columns.csv", "w", newline="") as f:
        csv.writer(f).writerows([("column", "from_turn", "to_turn"), (1, 7.99, 7.3)])

    m = below.measure(str(tmp_path / "strip"), str(tmp_path / "book"), [7], below.UM)
    np.testing.assert_allclose(m.place, [7.875, 7.625, 7.375], atol=0.01)  # the turn's left end is its outer one
    np.testing.assert_allclose(m.edge, 20, atol=0.06)
    assert m.length == pytest.approx((columns - 1) * step, abs=0.05)
    down = m.first[:, None] + np.arange(m.ink.shape[1]) * below.GRID
    assert set(m.reader[(down > 0.1) & (down < 19.8)]) == {below.PUBLISHED}
    assert set(m.reader[(down > 20.2) & (down < 32.3)]) == {below.OWN}
    assert set(m.reader[(down > 32.7) & (down < 39.7)]) == {below.NOBODY}
    assert set(m.reader[down > 40.1]) == {below.OFF}
    assert m.ink[(down > 5) & (down < 6)] == pytest.approx(200 / 255, abs=0.0006)
    assert len(m.along) == 12
    assert m.above == pytest.approx(200 / 255 * 10.8 / 20, abs=0.02)  # four lines of 2.3 mm and 1.6 mm of the fifth
    assert np.isfinite(m.below[:, 0]).all() and np.isnan(m.below[:, 1]).all()


def test_the_file_repeats_what_was_measured(tmp_path, capsys):
    whole = page()
    whole.ink = np.round(whole.ink, 3)
    below.write(str(tmp_path / "kept.npz"), whole)
    np.testing.assert_array_equal(below.held_in(str(tmp_path / "kept.npz")).ink, whole.ink)
    assert below.main([str(tmp_path / "kept.npz"), "--save", str(tmp_path / "again.npz")]) == 0
    first = capsys.readouterr().out
    assert below.main([str(tmp_path / "again.npz")]) == 0
    assert capsys.readouterr().out == first
    assert "lines: 12 columns, 48 strips. In 12 the ink is less than a quarter of a line from its place" in first


def test_the_numbers_of_the_docs(monkeypatch):
    monkeypatch.setattr(below, "ORDERS", 5000)
    kept = below.held_in(os.path.join(BENCHMARKS, "pherc0139_below.npz"))
    near, further = below.margins(kept, 0), below.margins(kept, 1)
    assert (round(near["fit"], 2), round(near["moved"].max(), 2), len(near["moved"])) == (0.52, 0.42, 1328)
    assert (round(further["fit"], 2), round(further["moved"].max(), 2)) == (0.32, 0.32)
    assert further["fit"] > further["moved"].max()
    lines = below.lines(kept, 0, 12)
    assert (len(lines["columns"]), int((np.abs(lines["off"]) < 0.25).sum())) == (34, 22)
    assert np.mean(lines["chance"] >= lines["fit"]) == pytest.approx(0.14, abs=0.02)
