"""What the scroll team's catalog says of a scan. It is the file metadata.json at the top of the bucket that holds the open data."""

import gzip
import json
import re
import zlib

from .volume import download, web_address

FLAGS = ("z_direction_is_top_to_bottom", "left_handed_coordinates")
INK = ("ink-detection", "ink-detection-downsampled")


def _scroll(scan: str) -> tuple[str, str, dict]:
    """The address of the bucket that a scan lies in, the scan's id and what the catalog there holds of its scroll, which may be nothing.

    A scan is …/<scroll>/volumes/<id>-….zarr in that bucket.
    """
    found = re.fullmatch(r"(https?://[^/]+)/([^/]+)/volumes/(\d{14})[^/]*", (web_address(scan) or "").rstrip("/"))
    raw = download(f"{found[1]}/metadata.json") if found else None
    if raw is None:
        return "", "", {}
    try:
        catalog = json.loads(gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw)
        return found[1], found[3], catalog["samples"][found[2]]
    except (EOFError, KeyError, OSError, TypeError, ValueError, zlib.error):
        return "", "", {}


def winding_flags(scan: str) -> dict:
    """The two properties of a scan that settle which way its papyrus winds, without those that the catalog leaves open."""
    _, name, scroll = _scroll(scan)
    try:
        about = scroll["volumes"][name]["properties"]
        return {flag: about[flag] for flag in FLAGS if isinstance(about.get(flag), bool)}
    except (AttributeError, KeyError, TypeError):
        return {}


def _surfaces(scan: str) -> tuple[str, dict[str, list]]:
    """The scan's id and all published surfaces of its scroll in the voxels of this scan, one for every segment, by their addresses.

    With each comes everything that the catalog lists for the segment, as addresses and what it says of them. Where the team has
    aligned two scans better by now, a segment has an older copy too, which is marked as replaced.
    """
    bucket, name, scroll = _scroll(scan)
    found = {}
    for segment in scroll.get("segments", {}).values():
        held = [(f"{bucket}/{origin['path'].rstrip('/')}", data) for data in segment["data"] for origin in data["origins"]]
        copies = [at for at, data in held if data["type"].startswith("tifxyz") and "superseded_by" not in (data["properties"] or {})]
        for copy in [at for at in copies if re.search(rf"-on-{name}-[^/]*\.tifxyz$", at)][-1:]:
            found[copy] = held
    return name, found


def published(scan: str) -> list[str]:
    """The addresses of all published surfaces of a scroll in the voxels of this scan, one for every segment."""
    return list(_surfaces(scan)[1])


def published_ink(scan: str, wide: float) -> dict[str, str]:
    """The addresses of those surfaces on which the team has published a picture of the ink, with that of the picture.

    A segment can have several, from several scans, by several models and in two sizes. All of them lie on the grid of its surface.
    The one by the newest model is taken, one from this scan if there is any, and the smaller size if its pixels are at most `wide`
    micrometres wide.
    """
    name, found = _surfaces(scan)
    best = {}
    for surface, held in found.items():
        pictures = []
        for at, data in held:
            size, about = re.search(r"-(\d+(?:\.\d+)?)um-", at), data.get("parameters") or {}
            if data["type"] in INK and size:
                pixel = float(size[1]) * 2 ** int(about.get("render_level") or 0) * int(about.get("downscale") or 1)
                pictures.append((pixel <= wide, about.get("target_volume") == name, str(about.get("model_id")), pixel, at))
        if pictures and max(pictures)[0]:
            best[surface] = max(pictures)[-1]
    return best
