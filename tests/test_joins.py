"""The benchmark that finds where a roll was glued together from sheets."""

import importlib.util
import os
import sys

import numpy as np
import pytest

BENCHMARKS = os.path.join(os.path.dirname(__file__), "..", "benchmarks")
spec = importlib.util.spec_from_file_location("joins", os.path.join(BENCHMARKS, "joins.py"))
joins = importlib.util.module_from_spec(spec)
sys.modules["joins"] = joins
spec.loader.exec_module(joins)

TURNS, HEIGHTS = 50, 8
EDGES = np.r_[0, np.cumsum(np.repeat(np.linspace(20, 90, TURNS) / joins.PLACES, joins.PLACES))]  # a strip of 2.75 m
MIDDLE = (EDGES[1:] + EDGES[:-1]) / 2
GLUED = 400 + 170.0 * np.arange(12) + np.tile([0, 3, -2, 4], 3)  # where its sheets overlap, in millimetres


@pytest.fixture(autouse=True)
def fewer_tries(monkeypatch):
    for name, many in (("TRIES", 300), ("DRAWS", 5000), ("ANGLES", 1000)):
        monkeypatch.setattr(joins, name, many)


def papyrus(seed, glued=GLUED, more=2.0):
    """A part of a scroll with a little more papyrus where its sheets overlap."""
    amount = np.random.default_rng(seed).standard_normal((HEIGHTS, len(MIDDLE)))
    amount[:, (np.abs(MIDDLE[:, None] - glued) < 6).any(1)] += more
    return joins.Papyrus(amount, EDGES)


def test_it_finds_the_joins_and_nothing_else():
    part = papyrus(1)
    found = joins.find_joins(part)
    assert len(found["joins"]) == len(GLUED)
    assert np.abs(part.at[found["joins"]] - GLUED).max() < 5
    assert abs(found["common"] - 170) < 4 and found["pairs"] >= 11 and found["pairs"] > found["chance"].max()


def test_a_place_at_a_few_heights_only_is_no_join():
    part = papyrus(1)
    one = np.abs(part.at - GLUED[4]) < 6
    amount = part.amount.copy()
    amount[:4, one] -= 2.0  # half of the heights lose it
    amount[4:, one] += 2.0  # and the others make up for that, so it still stands out in the mean
    found = joins.find_joins(joins.Papyrus(amount, EDGES))
    assert len(found["joins"]) == len(GLUED) - 1 and np.abs(part.at[found["joins"]] - GLUED[4]).min() > 100


def test_papyrus_without_joins_has_no_even_row():
    amount = np.random.default_rng(3).standard_normal((HEIGHTS, len(MIDDLE)))
    scattered = joins.scattered(np.random.default_rng(4), 14, 300, 2700)
    amount[:, (np.abs(MIDDLE[:, None] - scattered) < 6).any(1)] += 2.0
    found = joins.find_joins(joins.Papyrus(amount, EDGES))
    assert np.mean(found["chance"] >= found["pairs"]) > 0.02


def test_two_parts_of_one_roll_have_them_at_the_same_places():
    places = joins.find_joins(papyrus(1))["joins"]
    real, draws = joins.at_the_same_places(papyrus(2), places)
    assert real.min() > 1 and draws.max() < real.mean() / 2 and abs(draws.mean()) < 0.3
    worth, way, draws = joins.at_the_same_angles(papyrus(2), places)
    assert not way.any() and worth > draws.max()
    other, draws = joins.at_the_same_places(papyrus(2, GLUED + 60), places)
    assert np.mean(draws >= other.mean()) > 0.05


def test_it_says_by_how_many_turns_a_count_is_off():
    first, second = papyrus(1), papyrus(2)
    places, turn = joins.find_joins(first)["joins"], joins.PLACES
    cut = (places[5] + places[6]) // 2
    off = np.full_like(second.amount, np.nan)
    off[:, 2 * turn : cut + 2 * turn] = second.amount[:, :cut]  # two turns too many inside
    off[:, cut + 2 * turn : -turn] = second.amount[:, cut + 3 * turn :]  # and one too few further out
    worth, way, draws = joins.at_the_same_angles(joins.Papyrus(off, EDGES), places)
    assert worth > draws.max()
    assert list(way[:5]) == [2] * 5 and list(way[-4:]) == [-1] * 4


def test_the_published_numbers_come_out_again(capsys):
    assert joins.main([os.path.join(BENCHMARKS, "pherc0139_papyrus.npz")]) == 0
    said = capsys.readouterr().out
    assert "top: 46 places stand out" in said and "18 pairs of them lie 169 mm apart" in said and "19 joins" in said
    assert "16 of the 18 gaps between them are 169.1 mm long, with a spread of 4.5 mm" in said
    assert "all below it: at the same 19 places the papyrus stands out by 1.03 spreads" in said and "it fits by 19.7" in said
    assert "before the repair: at the same 19 places the papyrus stands out by 0.10 spreads" in said and "it fits by 15.8" in said
