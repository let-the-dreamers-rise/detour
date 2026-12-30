"""The benchmark that asks whether the strokes on a surface stand in rows."""

import importlib.util
import os
import sys

import numpy as np
import pytest
import tifffile
from scipy import ndimage

BENCHMARKS = os.path.join(os.path.dirname(__file__), "..", "benchmarks")
spec = importlib.util.spec_from_file_location("rows", os.path.join(BENCHMARKS, "rows.py"))
rows = importlib.util.module_from_spec(spec)
sys.modules["rows"] = rows
spec.loader.exec_module(rows)

UM = 40.0  # micrometres of a pixel of the pictures here, so that they stay small
HIGH, WIDE = 1500, 1600  # pixels: 6 x 6.4 cm


@pytest.fixture(autouse=True)
def fewer_tries(monkeypatch):
    monkeypatch.setattr(rows, "DRAWS", 2000)
    monkeypatch.setattr(rows, "STEP", 3)


def strokes(seed, line=None, low=0.0):
    """A picture with strokes in lines, or anywhere, and none within `low` millimetres of its lower edge."""
    random = np.random.default_rng(seed)
    ink = np.zeros((HIGH, WIDE))
    for _ in range(700):
        y, x = random.uniform(0, HIGH), random.integers(0, WIDE - 25)
        if line:
            y = (y * UM / 1000 // line) * line / UM * 1000 + random.normal(0, 8)
        if 0 <= y < HIGH - 40 - low / UM * 1000:
            tall, wide = random.permutation([35, 8]) if random.random() < 0.7 else (20, 20)
            ink[int(y) : int(y) + tall, x : x + wide] = 1
    ink = ndimage.gaussian_filter(ink, 2) * 240
    return np.maximum(ink, 5).astype(np.uint8)  # everything was read


def measured(tmp_path, picture):
    tifffile.imwrite(tmp_path / "page.tif", picture)
    return rows.measured(str(tmp_path / "page.tif"), UM)


def test_lines_of_strokes_are_rows(tmp_path):
    found = rows.Rows([measured(tmp_path, strokes(1, line=4.6))])
    assert found.score() > found.by_chance().max()
    assert abs(found.next_line() - 4.6) < 0.25


def test_strokes_anywhere_are_none(tmp_path):
    shares = []
    for seed in range(5):
        found = rows.Rows([measured(tmp_path, strokes(seed))])
        shares.append(np.mean(found.by_chance() >= found.score()))
    assert min(shares) > 0.005 and np.median(shares) > 0.1


def test_the_moves_of_all_pieces_give_what_moving_them_gives(tmp_path, monkeypatch):
    monkeypatch.setattr(rows, "DRAWS", 6)
    picture = strokes(2, line=4.6)
    picture[300:700, 260:520] = 0  # a hole in the second piece
    found = rows.Rows([measured(tmp_path, picture), measured(tmp_path, strokes(3))])
    quick, random = found.by_chance(seed=5), np.random.default_rng(5)
    moves = [random.integers(np.isfinite(piece).sum(), size=6) for piece in found.pieces]
    still, slow = found.pieces, []
    for k in range(6):
        pieces = []
        for piece, move in zip(still, moves):
            moved, at = piece.copy(), np.isfinite(piece)
            moved[at] = np.roll(piece[at], move[k])
            pieces.append(np.nan_to_num(moved))
        slow.append(found.weight @ (found._total(pieces) / found.many))
    np.testing.assert_allclose(quick, slow, atol=1e-9)


def test_the_margin_below_the_last_line(tmp_path):
    low, above = rows.margin([measured(tmp_path, strokes(4, line=4.6, low=21))])
    assert low == 0 and above > 0.05
    low, above = rows.margin([measured(tmp_path, strokes(4, line=4.6))])
    assert low > 0.6 * above


def test_dark_edges_are_no_ink(tmp_path):
    picture = np.full((HIGH, WIDE), 5, np.uint8)
    picture[:, :50] = picture[:, -50:] = picture[-50:] = 250  # 2 mm along the edges
    picture[600:900, 700:900] = 0  # a hole
    picture[570:600, 700:900] = 250
    assert rows.margin([measured(tmp_path, picture)]) == (0, 0)


def test_it_says_what_it_measured_and_keeps_it(tmp_path, capsys):
    for name, seed in (("t001", 1), ("t002", 6)):
        tifffile.imwrite(tmp_path / f"{name}.tif", strokes(seed, line=4.6))
    pictures, kept = [str(tmp_path / f"{name}.tif") for name in ("t001", "t002")], str(tmp_path / "kept.npz")
    assert rows.main([*pictures, "--um", str(UM), "--save", f"both={kept}"]) == 0
    first = capsys.readouterr().out
    assert rows.main([pictures[0], "--um", str(UM), "--save", f"one={kept}"]) == 0
    one = capsys.readouterr().out
    assert rows.main([kept]) == 0
    again = capsys.readouterr().out
    assert again == first.replace("these pictures:", "both:") + one.replace("these pictures:", "one:")
    assert "never as high in 2,000 tries" in first and "4.6 mm further" in first


def test_the_published_numbers_come_out_again():
    groups = list(rows.groups_of([os.path.join(BENCHMARKS, "pherc0139_rows.npz")], None).items())
    said = {}
    for name, pictures in groups:
        found = rows.Rows(list(pictures.values()))
        said[name] = (len(pictures), round(found.score(), 2), round(found.next_line(), 1), *np.round(rows.margin(list(pictures.values())), 3))
    assert said == {
        "the bottom of PHerc. 0139": (29, 0.39, 4.7, 0.08, 0.159),
        "those of them that were read after this test was fixed": (24, 0.4, 4.7, 0.093, 0.167),
        "the crushed middle, 18 turns that were read after this test was fixed": (18, 0.38, 4.7, 0.101, 0.148),
        "turns with plain writing, cut off in the middle of it": (4, 0.57, 4.5, 0.247, 0.224),
        "blotches without writing": (3, 0.34, 5.3, 0.351, pytest.approx(np.nan, nan_ok=True)),
    }
