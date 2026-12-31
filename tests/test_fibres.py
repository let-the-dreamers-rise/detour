"""Papyrus fibres that tie patches together, on the small artificial scroll with a made-up map of its fibres."""

import json
import os
import shutil

import numcodecs
import numpy as np
import pytest
from small_roll import (
    PITCH,
    SHAPE,
    TURNS,
    axis_at,
    radius,
    round_the_core,
    write_level,
    write_scroll,
)

from detour import catalog, fibres, roll, slabs
from detour.catalog import OPEN_DATA, fibre_map
from detour.fibres import Fibres, tied
from detour.lines import RAYS, UNIT, Ring, find_lines
from detour.rays import KNOT, Finder, straight_rays
from detour.slabs import open_scroll, slab_heights

WIDE = 2  # voxels of the scan along one of the map of fibres
APART = 4  # planes from one fibre to the next, so that a patch holds four of them, one above the other
PIECES = 12  # of fibre in one turn, with a gap behind each
SLIP = 0.42, 0.47  # share of a turn between which a fibre that slips passes over to the next sheet


def write_fibres(folder, winds, slips=False):
    """Writes a map of fibres that run level along every sheet, and returns the address of the file that describes it.

    With `slips`, one fibre of every four slips onto the next sheet once in every turn.
    """
    shape, codec = tuple(n // WIDE for n in SHAPE), numcodecs.Blosc(cname="zstd", clevel=1)
    presence, nx, ny = (np.zeros(shape, "u1") for _ in range(3))
    y, x = np.mgrid[: shape[1], : shape[2]] * WIDE + (WIDE - 1) / 2
    rng = np.random.default_rng(7)
    for number, k in enumerate(range(2, shape[0] - 2, APART)):
        r, a = round_the_core(x, y, k * WIDE)
        around = 1 - a if winds == "in" else a
        along = (r - radius(0, a, winds)) / PITCH
        if slips and number % 4 == 0:
            along = along - np.clip((around - SLIP[0]) / (SLIP[1] - SLIP[0]), 0, 1)
        turn = np.round(along)
        ridge = np.clip(1.5 - np.abs(along - turn) * PITCH / (WIDE * 2), 0, 1) * (turn >= 0) * (turn < TURNS)
        ridge = ridge * ((around * PIECES + rng.uniform()) % 1 > 0.1)
        for plane, much in ((k - 1, 100), (k, 255), (k + 1, 100)):
            presence[plane] = np.maximum(presence[plane], much * ridge)
            cx, cy = axis_at(plane * WIDE)
            far = np.hypot(x - cx, y - cy) + 1e-9
            nx[plane], ny[plane] = np.round(127.5 - 127.5 * (y - cy) / far), np.round(127.5 + 127.5 * (x - cx) / far)
    groups = {}
    for name, volume in (("presence", presence), ("nx", nx), ("ny", ny)):
        write_level(f"{folder}/{name}.ome.zarr", volume, 64, codec)
        groups[name] = {"zarr": f"{name}.ome.zarr/0", "scaledown": 1, "channels": [name]}
    with open(f"{folder}/fibres.lasagna.json", "w") as f:
        json.dump({"version": 1, "groups": groups}, f)
    return f"{folder}/fibres.lasagna.json"


@pytest.fixture(scope="module", params=["in", "out"])
def rolled(request, tmp_path_factory):
    """Which way the roll winds, its scroll, rays and patches, and maps of its fibres, one of them with fibres that slip."""
    winds, folder = request.param, tmp_path_factory.mktemp(request.param)
    names = write_scroll(str(folder), winds)
    scroll = open_scroll(names[0], names[2], names[4])
    heights = slab_heights(scroll, 100, 612)[0]
    rays = straight_rays(scroll.axis, heights[0], heights[-1], 400.0)
    ring = Ring.of(find_lines(scroll.map, rays, heights, r1=rays.length - KNOT, workers=2), rays)
    maps = {}
    for slips in (False, True):
        (folder / f"fibres{slips:d}").mkdir()
        maps[slips] = Fibres.open(write_fibres(str(folder / f"fibres{slips:d}"), winds, slips), scroll.scan.volume, scroll.pace)
    return winds, rays, ring, maps


def right_ones(winds, ring, ties):
    """Which of these ties join two patches of one sheet, by the radius of the lines in them."""
    a = np.repeat(np.tile(np.arange(RAYS) / RAYS, len(ring.lines.heights)), ring.lines.count.ravel())
    turn, held = np.zeros(ring.patches, int), ring.patch >= 0
    turn[ring.patch[held]] = np.round((ring.lines.radius - radius(0, a, winds)) / PITCH)[held]
    one, other, passed, _ = ties
    return turn[other] - turn[one] == (-1 if winds == "in" else 1) * passed


def test_points_are_found_on_the_rays_that_they_were_placed_on(rolled):
    _, rays, _, _ = rolled
    rng = np.random.default_rng(1)
    first = np.arange(0, 2001, 50)
    begin, r = rng.uniform(0, RAYS, 40), rng.uniform(40, 330, 40)
    ray = (begin[:, None] + np.linspace(0, 1, 50) * rng.uniform(-90, 90, 40)[:, None]).ravel()  # some of the paths pass ray 0
    far, z = np.repeat(r, 50) + 3 * np.sin(np.arange(2000) / 9), np.repeat(rng.uniform(110, 600, 40), 50)
    low = np.floor(ray)
    ends = [rays.place(z, (low + k).astype(int) % RAYS, far) for k in (0, 1)]
    points = np.c_[z, ends[0] + (ray - low)[:, None] * (ends[1] - ends[0])]
    found, distance = Finder(rays, 100, 612).find(points, first)
    turns = np.round((found - ray) / RAYS)
    assert np.abs(found - ray - turns * RAYS).max() < 0.05
    assert np.abs(distance - far).max() < 0.05
    assert np.ptp(turns.reshape(40, 50), axis=1).max() == 0  # nor does one jump where it passes ray 0


def test_fibres_tie_the_patches_of_one_sheet(rolled):
    winds, rays, ring, maps = rolled
    ties = tied(maps[False], rays, ring, workers=2)
    one, other, passed, weight = ties
    assert right_ones(winds, ring, ties).all()
    assert {-1, 0, 1} == set(passed.tolist())
    assert (one < other).all() and len(set(zip(one.tolist(), other.tolist()))) == len(one)
    assert weight.min() >= fibres.LEAST
    held = ring.patch[ring.patch >= 0]
    assert np.isin(held, np.r_[one, other]).mean() > 0.99


def test_fibres_that_slip_onto_the_next_sheet_are_outvoted(rolled, monkeypatch):
    winds, rays, ring, maps = rolled
    ties = tied(maps[True], rays, ring, workers=2)
    assert right_ones(winds, ring, ties).all()
    monkeypatch.setattr(fibres, "MOST", 0.0)
    monkeypatch.setattr(fibres, "LEAST", 0.0)
    monkeypatch.setattr(fibres, "_strongest", lambda a, spot, weight: (np.ones(len(a), bool), np.ones(len(a))))
    everything = tied(maps[True], rays, ring, workers=2)
    right = right_ones(winds, ring, everything)
    assert 0.002 < np.average(~right, weights=everything[3]) < 0.1
    assert len(ties[0]) > 0.8 * right.sum()


def test_the_ties_are_the_same_however_the_cross_section_is_cut(rolled, monkeypatch):
    _, rays, ring, maps = rolled
    whole = tied(maps[False], rays, ring, workers=1)
    monkeypatch.setattr(fibres, "TILE", 64)
    parts = tied(maps[False], rays, ring, workers=3)
    names = [set(zip(*(v.tolist() for v in ties[:3]))) for ties in (whole, parts)]
    assert len(names[0] & names[1]) > 0.97 * max(map(len, names))
    assert parts[3].sum() == pytest.approx(whole[3].sum(), rel=0.005)


def test_wrong_maps_are_named(rolled, tmp_path):
    _, _, _, maps = rolled
    folder = os.path.dirname(maps[False].presence.volume.path)
    scan = type("Scan", (), {"shape": SHAPE})
    with pytest.raises(FileNotFoundError):
        Fibres.open(f"{folder}/none.lasagna.json", scan, UNIT / 18.724)
    with open(tmp_path / "density.lasagna.json", "w") as f:
        json.dump({"groups": {"grad_mag": {}, "nx": {}, "ny": {}}}, f)
    with pytest.raises(ValueError, match="names no presence"):
        Fibres.open(str(tmp_path / "density.lasagna.json"), scan, UNIT / 18.724)
    scan.shape = (SHAPE[0], SHAPE[1] + 40, SHAPE[2])
    with pytest.raises(ValueError, match="different boxes"):
        Fibres.open(f"{folder}/fibres.lasagna.json", scan, UNIT / 18.724)


def test_the_catalog_names_the_oldest_map_that_is_there(monkeypatch):
    scan, asked = "20260101000000", []

    def listed(*folders):
        data = [{"type": "lasagna", "origins": [{"path": f"PHerc0001/representations/predictions/{folder}/"}]} for folder in folders]
        return json.dumps({"samples": {"PHerc0001": {"volumes": {scan: {"data": data}}}}}).encode()

    def serve(catalogue, held):
        def download(address):
            asked.append(address)
            if address.endswith("/metadata.json"):
                return catalogue
            folder = address.split("&prefix=")[1]
            return "".join(f"<Contents><Key>{folder}{name}</Key></Contents>" for name in held.get(folder.split("/")[-2], ())).encode()

        monkeypatch.setattr(catalog, "download", download)

    where, address = "PHerc0001/representations/predictions/fibers", f"{OPEN_DATA}/PHerc0001/volumes/{scan}-9.362um-1m-80keV-masked.zarr"
    held = {"a-1": ["inference.json"], "a-2": ["inference.json", "two.lasagna.json"], "a-3": ["three.lasagna.json"]}
    serve(listed("lasagna/a-0", "fibers/a-3", "fibers/a-2", "fibers/a-1"), held)
    assert fibre_map(address) == f"{OPEN_DATA}/{where}/a-2/two.lasagna.json"
    serve(listed("lasagna/a-0", "fibers/a-1"), held)
    assert fibre_map(address) is None
    serve(listed("lasagna/a-0"), held)
    assert fibre_map(address) is None
    serve(None, held)
    assert fibre_map(address) is None
    assert not any("lasagna/a-0" in one for one in asked)


@pytest.mark.parametrize("winds", ["in", "out"])
def test_fibres_hold_the_count_between_two_cracks(winds, tmp_path, monkeypatch, capsys):
    """Two cracks run down the roll, and between them the readings say that two sheets are two turns apart. Only fibres reach over the cracks."""
    monkeypatch.setattr(slabs, "PART", 32)
    names = write_scroll(str(tmp_path), winds)
    args = [*names, "--z0", "50", "--z1", "306", "--winds", winds, "--workers", "2"]
    assert roll.main([*args, "-o", f"{tmp_path}/right"]) == 0
    with np.load(f"{tmp_path}/right/work/slab_00.npz") as f, np.load(f"{tmp_path}/right/work/alone_00.npz") as g:
        slab, right = dict(f), g["turn"].astype(int)
    between = (slab["col"] >= 448) & (slab["col"] < 864)
    slab["link2"] = np.where(between[slab["link0"]] != between[slab["link1"]], 0, slab["link2"])
    here = between[slab["inner"]] & (right[slab["inner"]] == 5)
    slab["up"][:, here], slab["down"][:, here] = 0, 0
    slab["up"][2, here], slab["down"][2, here] = 3, 3
    lines = np.bincount(slab["patch"][slab["patch"] >= 0], minlength=len(right))
    share = {}
    for name, more in (("without", []), ("with", ["--fibre-map", write_fibres(str(tmp_path), winds, slips=True)])):
        shutil.copytree(f"{tmp_path}/right/work", f"{tmp_path}/{name}/work", ignore=shutil.ignore_patterns("inputs*", "alone*", "laid*", "sheets*", "slab*"))
        np.savez(f"{tmp_path}/{name}/work/slab_00.npz", **slab)
        assert roll.main([*args, "-o", f"{tmp_path}/{name}", *more]) == 0
        with np.load(f"{tmp_path}/{name}/work/alone_00.npz") as f:
            share[name] = lines[f["turn"] == right].sum() / lines.sum()
        with open(f"{tmp_path}/{name}/roll.json") as f:
            about = json.load(f)
    assert share["without"] < 0.9
    assert share["with"] > 0.995
    assert os.path.samefile(about["map of fibres"], f"{tmp_path}/fibres.lasagna.json")
    assert about["slabs"][0]["fibres_parted"] < 0.01
    capsys.readouterr()
    monkeypatch.setattr(roll, "tied", None)  # a run that goes on does not follow the fibres again
    assert roll.main([*args, "-o", f"{tmp_path}/with", *more]) == 0
    assert roll.main([*args, "-o", f"{tmp_path}/without", *more]) == 1
    assert "another map of fibres" in capsys.readouterr().err


def test_a_scan_without_a_map_of_fibres_is_named(tmp_path, monkeypatch, capsys):
    names = write_scroll(str(tmp_path), "in")
    monkeypatch.setattr(roll, "fibre_map", lambda scan: None)
    assert roll.main([*names, "--fibres", "-o", f"{tmp_path}/out"]) == 1
    assert "no map of papyrus fibres for this scan" in capsys.readouterr().err
