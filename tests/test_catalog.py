"""What the team's catalog says of a scan, on small catalogs of the same form."""

import gzip
import json

import pytest

from detour import catalog
from detour.catalog import FLAGS, published, published_ink, winding_flags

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
