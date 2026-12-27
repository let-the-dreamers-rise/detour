"""What the scroll team's catalog says of a scan. It is the file metadata.json at the top of the bucket that holds the open data."""

import gzip
import json
import re
import zlib

from .volume import download, web_address

FLAGS = ("z_direction_is_top_to_bottom", "left_handed_coordinates")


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


def published(scan: str) -> list[str]:
    """The addresses of all published surfaces of a scroll in the voxels of this scan, one for every segment.

    Where the team has aligned two scans better by now, a segment has an older copy too, which is marked as replaced.
    """
    bucket, name, scroll = _scroll(scan)
    copies = []
    for segment in scroll.get("segments", {}).values():
        held = [data for data in segment["data"] if data["type"].startswith("tifxyz") and "superseded_by" not in (data["properties"] or {})]
        paths = [origin["path"].rstrip("/") for data in held for origin in data["origins"]]
        copies.append([path for path in paths if re.search(rf"-on-{name}-[^/]*\.tifxyz$", path)][-1:])
    return [f"{bucket}/{path}" for found in copies for path in found]
