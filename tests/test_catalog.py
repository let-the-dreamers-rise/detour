"""What the team's catalog says of a scan, on small catalogs of the same form."""

import gzip
import json

import pytest

from detour import catalog
from detour.catalog import (
    FLAGS,
    OPEN_DATA,
    map_and_scan,
    published,
    published_ink,
    scan_address,
    scroll_files,
    winding_flags,
)

BUCKET = "https://bucket.s3.amazonaws.com"
SCAN = f"{BUCKET}/PHerc0001/volumes/20260101000000-9.362um-1m-80keV-masked.zarr"


def serve(monkeypatch, raw):
    """Has the bucket hold this catalog; returns the list of what is asked for."""
    asked = []
    monkeypatch.setattr(catalog, "download", lambda address: asked.append(address) or raw)
    return asked


def scroll(segments=(), **properties):
    held = {"volumes": {"20260101000000": {"properties": properties}}, "segments": {str(k): {"data": data} for k, data in enumerate(segments)}}
    return json.dumps({"samples": {"PHerc0001": held}}).encode()


def data(path, kind="tifxyz-transformed", properties=None, **parameters):
    return {"type": kind, "properties": properties, "parameters": parameters, "origins": [{"path": f"PHerc0001/segments/{path}"}]}


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("scan", [SCAN, SCAN + "/", SCAN.replace(BUCKET, "s3://bucket")])
@pytest.mark.parametrize("flags", [(True, False), (False, False)])
def test_the_catalog_of_the_bucket_is_asked(monkeypatch, packed, scan, flags):
    raw = scroll(**dict(zip(FLAGS, flags)))
    asked = serve(monkeypatch, gzip.compress(raw) if packed else raw)
    assert winding_flags(scan) == dict(zip(FLAGS, flags))
    assert asked == [f"{BUCKET}/metadata.json"]


@pytest.mark.parametrize(
    "raw",
    [
        None,
        b"",
        b"\x1f\x8bbroken",
        b"<html>",
        b"[]",
        b"{}",
        scroll(),
        scroll(**dict.fromkeys(FLAGS)),
        json.dumps({"samples": {"PHerc0002": {}}}).encode(),
        json.dumps({"samples": {"PHerc0001": {"volumes": {"20260101000000": {"properties": None}}}}}).encode(),
        gzip.compress(b"{}" * 50)[:-12],
    ],
)
def test_a_catalog_that_does_not_know_the_scan_says_nothing(monkeypatch, raw):
    serve(monkeypatch, raw)
    assert winding_flags(SCAN) == {} and published(SCAN) == []


@pytest.mark.parametrize("known", [*FLAGS])
def test_what_the_catalog_leaves_open_is_left_out(monkeypatch, known):
    serve(monkeypatch, scroll(**dict.fromkeys(FLAGS) | {known: False}))
    assert winding_flags(SCAN) == {known: False}


def test_a_scan_on_this_computer_or_elsewhere_has_no_catalog(monkeypatch):
    asked = serve(monkeypatch, scroll())
    for scan in ("/data/PHerc0001/volumes/20260101000000-9.362um-1m-80keV-masked.zarr", "https://example.org/scan.zarr", SCAN.replace("volumes", "scans")):
        assert winding_flags(scan) == {} and published(scan) == []
    assert not asked


def test_every_segment_is_taken_once_in_the_voxels_of_the_scan(monkeypatch):
    old = {"superseded_by": {"path": "a newer one"}}
    segments = [
        [
            data("1-w001/mesh/intermediate/tifxyz_original/", "tifxyz"),
            data("1-w001/mesh/1-on-20260101000000-9.362um.tifxyz/", properties=old),
            data("1-w001/mesh/1-on-20260101000000-9.362um-t2.tifxyz/"),
            data("1-w001/mesh/1-on-20260202000000-2.4um.tifxyz/"),
        ],
        [data("2-w002/mesh/2-on-20260202000000-2.4um.tifxyz/")],
        [data("3-w003/ink-detection/3-on-20260101000000-9.362um.tif", "ink-detection"), data("3-w003/mesh/3-on-20260101000000-9.362um.tifxyz")],
    ]
    serve(monkeypatch, scroll(segments))
    at = f"{BUCKET}/PHerc0001/segments"
    assert published(SCAN) == [f"{at}/1-w001/mesh/1-on-20260101000000-9.362um-t2.tifxyz", f"{at}/3-w003/mesh/3-on-20260101000000-9.362um.tifxyz"]


def test_the_newest_picture_of_every_surface_is_taken_in_the_size_that_is_asked_for(monkeypatch):
    here, other = "20260101000000", "20260202000000"

    def ink(name, model, volume=here, small=True, um="2.4", **parameters):
        size = {"downscale": 8, "format": "jpg"} if small else {}
        return data(f"{name}-{um}um-ink.{'jpg' if small else 'tif'}", f"ink-detection{'-downsampled' * small}", model_id=model, target_volume=volume, **size | parameters)

    def surface(k):
        return f"{k}/mesh/{k}-on-{here}-9.362um.tifxyz"

    segments = [
        [data(surface(1)), ink("1/new", "20260301"), ink("1/new", "20260301", small=False), ink("1/old", "20260201"), ink("1/other", "20260401", other)],
        [data(surface(2)), ink("2/other", "20260301", other), ink("2/fine", "20260301", small=False, um="1.1", render_level="1")],
        [data(surface(3))],
        [data(surface(4)), ink("4/coarse", "20260301", um="9.362"), data("4/all-2.4um-ink.zarr", "ink-detection-zarr"), data("4/ink.jpg", "ink-detection")],
        [ink("5/new", "20260301"), data(f"5/mesh/5-on-{other}-2.4um.tifxyz")],
    ]
    serve(monkeypatch, scroll(segments))
    at = f"{BUCKET}/PHerc0001/segments"
    small = {f"{at}/{surface(1)}": f"{at}/1/new-2.4um-ink.jpg", f"{at}/{surface(2)}": f"{at}/2/fine-1.1um-ink.tif"}
    assert published_ink(SCAN, 20) == small
    assert published_ink(SCAN, 2.4)[f"{at}/{surface(1)}"] == f"{at}/1/new-2.4um-ink.tif"
    assert published_ink(SCAN, 80)[f"{at}/{surface(4)}"] == f"{at}/4/coarse-9.362um-ink.jpg"
    assert published_ink(SCAN, 1) == {} and published_ink("/data/scan.zarr", 20) == {}


def volume(um, scan, *maps):
    """A scan as the catalog lists it, with files of other kinds beside its own and the surface maps made from it."""
    kinds = [("ome-zarr-vcd3d", f"{scan}-new-form.zarr"), ("ome-zarr", f"{scan}.zarr/"), *(("surface-prediction-zarr", f"{m}/") for m in maps)]
    return {"properties": {"pixel_size_um": um}, "data": [{"type": kind, "origins": [{"path": path}]} for kind, path in kinds]}


@pytest.fixture
def scrolls(monkeypatch):
    held = {
        "PHerc0139": {"coarse": volume(9.4, "0139/coarse", "0139/2026-m7", "0139/2025-m7"), "fine": volume(2.4, "0139/fine")},
        "PHerc0014": {"coarse": volume(9.4, "0014/coarse", "0014/a-m7"), "fine": volume(2.4, "0014/fine", "0014/b-m7")},
        "PHercParis4": {"old": volume(1.1, "P4/old", "P4/m7"), "20260101000000": volume(2.4, "P4/new", "P4/a-recto-2um-b", "P4/z-m7")},
        "PHerc0500": {"fine": volume(2.4, "0500/fine"), "bare": {}, "sizeless": volume(None, "0500/a", "0500/b-m7")},
        "PHerc0501": {"volumes": None},
    }
    catalog_file = {"samples": {name: {"volumes": volumes} for name, volumes in held.items()} | {"PHerc0501": {"volumes": None}}}
    serve(monkeypatch, json.dumps(catalog_file).encode())


@pytest.mark.parametrize(
    "name, surface_map, scan",
    [
        ("PHerc0139", "0139/2026-m7", "0139/coarse"),  # the newest map, and no scan that has none
        ("PHerc. 139", "0139/2026-m7", "0139/coarse"),
        ("0014", "0014/b-m7", "0014/fine"),  # the finest scan
        ("PHerc. Paris 4", "P4/a-recto-2um-b", "P4/new"),  # a map of the finest kind before a finer scan
    ],
)
def test_a_scroll_is_found_by_its_name_with_its_best_map(scrolls, name, surface_map, scan):
    assert scroll_files(name) == map_and_scan(name, None) == (f"{OPEN_DATA}/{surface_map}", f"{OPEN_DATA}/{scan}.zarr")


def test_a_name_that_the_catalog_does_not_have_is_answered_with_those_it_has(scrolls, monkeypatch):
    for name in ("PHerc0500", "PHerc0501", "PHerc1", ""):
        with pytest.raises(ValueError, match=r"no surface map of a scroll .*: PHerc0014, PHerc0139, PHercParis4\."):
            scroll_files(name)
    serve(monkeypatch, None)
    with pytest.raises(ValueError, match="could not be read.*--scan"):
        scroll_files("PHerc0139")


def test_files_are_taken_as_they_are_given_and_a_map_needs_its_scan(monkeypatch):
    asked = serve(monkeypatch, None)
    assert map_and_scan("a map", "its scan") == ("a map", "its scan")
    for alone in ("maps/a.zarr", "https://example.org/a.zarr", "maps\\a.zarr"):
        with pytest.raises(ValueError, match="--scan"):
            map_and_scan(alone, None)
    assert not asked


def test_a_scan_is_found_by_its_id(scrolls):
    assert scan_address("20260101000000") == f"{OPEN_DATA}/P4/new.zarr"
    assert scan_address("20270101000000") is None
