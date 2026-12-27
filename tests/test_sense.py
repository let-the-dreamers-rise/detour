"""Which way the papyrus winds, on spirals made of pieces and on what the team's catalog may say."""

import gzip
import json

import numpy as np
import pytest

from detour import sense as module
from detour.sense import (
    CLEAR,
    FLAGS,
    SEEN,
    _outside_itself,
    _root,
    _sheets,
    catalog_flags,
    catalog_sense,
    once_round,
    runs_down,
    sense,
)

TURNS, PARTS = 6, 12  # the spiral has so many turns and is cut into so many pieces a turn


def spiral(seam, without=(), slips=()):
    """Arguments of `once_round` for a spiral whose turn t goes on as turn t + `seam` where it comes round.

    In the sectors `without`, no sheet can be followed on to the next. `slips` are links from a piece to another one that do not
    belong together: sector, turn, sector, turn and what it costs to part them.
    """
    piece = np.arange(TURNS * PARTS).reshape(TURNS, PARTS)
    on = [(piece[t, k], piece[t, k + 1], 60.0) for t in range(TURNS) for k in range(PARTS - 1) if k not in without]
    on += [(piece[t, k], piece[u, m], w) for k, t, m, u, w in slips if m >= k]
    over = [(piece[t, -1], piece[t + seam, 0], 60.0) for t in range(TURNS) if 0 <= t + seam < TURNS and PARTS - 1 not in without]
    links, seams = (tuple(np.array(v, float if i == 2 else int) for i, v in enumerate(zip(*rows))) if rows else (np.zeros(0, int),) * 3 for rows in (on, over))
    inner, outer = piece[:-1].ravel(), piece[1:].ravel()
    costs = np.abs(np.arange(5)[:, None] - 1) * np.full(len(inner), 30.0)
    return piece.size, links, seams, inner, outer, costs, np.full(len(inner), 12.0)


@pytest.mark.parametrize("seam", [1, -1])
def test_a_sheet_that_comes_round_lies_on_itself(seam):
    back, on, every = once_round(*spiral(seam))
    assert every == (TURNS - 1) * PARTS * 30
    assert (back, on)[seam > 0] == every and (back, on)[seam < 0] == 0
    assert sense(back, on, every) == (seam, 1.0)


@pytest.mark.parametrize("seam", [1, -1])
def test_a_slip_to_the_next_sheet_is_not_followed(seam):
    """Links between neighbouring turns, dearer to part than the right ones. They cost less than the two sheets that lie on each other there."""
    slips = [(k, t, k + 1, t + 1, 61.0) for t in range(TURNS - 1) for k in (2, 7)]
    given = spiral(seam, slips=[(k, t, k, t + 1, 41.0) for t in range(TURNS - 1) for k in range(PARTS)])
    assert sense(*once_round(*given)) == (seam, 1.0)
    back, on, every = once_round(*spiral(seam, slips=slips))
    assert back + on < every  # once a slip is followed, what it leads to is not taken for the same sheet once round


@pytest.mark.parametrize("without", [(3,), (PARTS - 1,), (0, 5, 9)])
def test_a_roll_that_is_broken_from_the_core_to_the_outside_tells_nothing(without):
    back, on, every = once_round(*spiral(1, without))
    assert back == on == 0 < every
    assert sense(back, on, every) == (0, 0.0)


def test_little_or_contradictory_evidence_is_not_clear():
    assert sense(0, 0, 0) == (0, 0.0)
    assert sense(0, 0.9 * SEEN * 1e6, 1e6)[0] == 0
    assert sense(0, 1.1 * SEEN * 1e6, 1e6) == (1, 1.0)
    assert sense((CLEAR - 0.01) * 1e5, (1.01 - CLEAR) * 1e5, 1e6)[0] == 0
    assert sense((CLEAR + 0.01) * 1e5, (0.99 - CLEAR) * 1e5, 1e6)[0] == -1


def by_hand(pieces, a, b, gone, same):
    """What `_sheets` does, the slow way: every sheet is a list of its pieces with their ways round, and all bars are looked at before two are joined."""
    sheet = [{k: 0} for k in range(pieces)]
    barred = []
    for p, q, g, one in zip(a, b, gone, same):
        if not one:
            barred.append((p, q))
        elif sheet[p] is not sheet[q]:
            moved = {k: v + sheet[p][p] + g - sheet[q][q] for k, v in sheet[q].items()}
            both = sheet[p] | moved
            if not any(both[c] == both[d] for c, d in barred if (c in sheet[p] and d in moved) or (d in sheet[p] and c in moved)):
                for k in both:
                    sheet[k] = both
    return sheet


def test_joining_agrees_with_a_slow_reference():
    rng = np.random.default_rng(0)
    refused = 0
    for _ in range(200):
        pieces, many = 14, int(rng.integers(10, 60))
        a = rng.integers(0, pieces, many)
        b = (a + rng.integers(1, pieces, many)) % pieces
        same = rng.random(many) < 0.6
        gone = np.where(same, rng.integers(-1, 2, many), 0)
        above, further = _sheets(pieces, a, b, gone, same)
        slow = by_hand(pieces, a.tolist(), b.tolist(), gone.tolist(), same.tolist())
        for k in rng.permutation(pieces):
            (root, x), other = _root(above, further, k), slow[k]
            for m, y in other.items():
                assert _root(above, further, m) == (root, x + y - other[k])
        assert len(np.unique([_root(above, further, k)[0] for k in range(pieces)])) == len({id(s) for s in slow})
        refused += sum(slow[p] is not slow[q] for p, q, one in zip(a, b, same) if one)
        ends = a.astype(np.int64), b.astype(np.int64), np.ones(many)
        way = [slow[q][q] - slow[p][p] if slow[p] is slow[q] else 0 for p, q in zip(a, b)]
        assert _outside_itself(above, further, *ends) == (way.count(-1), way.count(1))
    assert refused > 100


RULE = [(True, True, 1), (False, False, 1), (True, False, -1), (False, True, -1)]
SCAN = "https://bucket.s3.amazonaws.com/PHerc0001/volumes/20260101000000-9.362um-1m-80keV-masked.zarr"


def catalog(**properties):
    return {"samples": {"PHerc0001": {"volumes": {"20260101000000": {"properties": properties}}}}}


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("scan", [SCAN, SCAN + "/", SCAN.replace("https://bucket.s3.amazonaws.com", "s3://bucket")])
@pytest.mark.parametrize("top, left, winds", RULE)
def test_the_catalog_of_the_bucket_is_asked(monkeypatch, packed, scan, top, left, winds):
    asked, raw = [], json.dumps(catalog(z_direction_is_top_to_bottom=top, left_handed_coordinates=left)).encode()
    monkeypatch.setattr(module, "download", lambda address: asked.append(address) or (gzip.compress(raw) if packed else raw))
    flags = catalog_flags(scan)
    assert asked == ["https://bucket.s3.amazonaws.com/metadata.json"]
    assert flags == dict(zip(FLAGS, (top, left))) and catalog_sense(flags) == winds


@pytest.mark.parametrize(
    "raw",
    [
        None,
        b"",
        b"\x1f\x8bbroken",
        b"<html>",
        b"[]",
        b"{}",
        json.dumps(catalog()).encode(),
        json.dumps(catalog(z_direction_is_top_to_bottom=None, left_handed_coordinates=None)).encode(),
        json.dumps({"samples": {"PHerc0002": {}}}).encode(),
        json.dumps({"samples": {"PHerc0001": {"volumes": {"20260101000000": {"properties": None}}}}}).encode(),
        gzip.compress(b"{}" * 50)[:-12],
    ],
)
def test_a_catalog_that_does_not_know_the_scan_settles_nothing(monkeypatch, raw):
    monkeypatch.setattr(module, "download", lambda address: raw)
    assert catalog_flags(SCAN) == {} and catalog_sense({}) == 0


@pytest.mark.parametrize("known", [*FLAGS])
def test_what_the_catalog_leaves_open_is_left_out(monkeypatch, known):
    monkeypatch.setattr(module, "download", lambda address: json.dumps(catalog(**dict.fromkeys(FLAGS) | {known: False})).encode())
    assert catalog_flags(SCAN) == {known: False} and catalog_sense({known: False}) == 0


@pytest.mark.parametrize("top, left, winds", RULE)
def test_the_direction_tells_which_end_of_the_scroll_is_up(top, left, winds):
    assert runs_down(winds, left) is top


def test_a_scan_on_this_computer_or_elsewhere_has_no_catalog(monkeypatch):
    monkeypatch.setattr(module, "download", lambda address: pytest.fail(f"asked for {address}"))
    for scan in ("/data/PHerc0001/volumes/20260101000000-9.362um-1m-80keV-masked.zarr", "https://example.org/scan.zarr", SCAN.replace("volumes", "scans")):
        assert catalog_flags(scan) == {}
