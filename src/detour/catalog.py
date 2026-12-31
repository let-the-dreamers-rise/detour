"""What the scroll team's catalog says: which files there are of a scroll, and what is known of a scan.

It is the file metadata.json at the top of the bucket that holds the open data.
"""

import gzip
import json
import re
import zlib

import numpy as np

from .volume import download, web_address

OPEN_DATA = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com"
FLAGS = ("z_direction_is_top_to_bottom", "left_handed_coordinates")
INK = ("ink-detection", "ink-detection-downsampled")


def _samples(bucket: str) -> dict[str, dict]:
    """What the catalog of a bucket holds of every scroll, by the names of the scrolls. That may be nothing."""
    raw = download(f"{bucket}/metadata.json")
    try:
        return dict(json.loads(gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw)["samples"]) if raw else {}
    except (EOFError, KeyError, OSError, TypeError, ValueError, zlib.error):
        return {}


def _scroll(scan: str) -> tuple[str, str, dict]:
    """The address of the bucket that a scan lies in, the scan's id and what the catalog there holds of its scroll, which may be nothing.

    A scan is …/<scroll>/volumes/<id>-….zarr in that bucket.
    """
    found = re.fullmatch(r"(https?://[^/]+)/([^/]+)/volumes/(\d{14})[^/]*", (web_address(scan) or "").rstrip("/"))
    scrolls = _samples(found[1]) if found else {}
    return (found[1], found[3], scrolls[found[2]]) if found and found[2] in scrolls else ("", "", {})


def _files(scan: dict, kind: str) -> list[str]:
    """The addresses of what the catalog lists for a scan of the open data and calls `kind`."""
    listed = [data for data in scan.get("data") or [] if data.get("type") == kind]
    return [f"{OPEN_DATA}/{origin['path'].rstrip('/')}" for data in listed for origin in data.get("origins") or []]


def scroll_name(scan: str) -> str | None:
    """The name of the scroll of which this is a scan, as people write it: PHerc. 0139 for …/PHerc0139/volumes/…, PHerc. Paris 4 for PHercParis4.
    None where the address does not say it."""
    found = re.search(r"([^/]+)/volumes/", scan)
    return re.sub(r"(?<=[a-z])(?=\d)", " ", re.sub(r"^PHerc\.?\s*", "PHerc. ", found[1])) if found else None


def short_name(name: str) -> str:
    """What every spelling of a scroll's name has in common: PHerc0139, PHerc. 139 and 0139 are one scroll."""
    return re.sub(r"[^a-z0-9]", "", name.lower()).removeprefix("pherc").lstrip("0")


def scroll_files(name: str) -> tuple[str, str]:
    """The addresses of the surface map and of the CT scan on which the scroll of this name is counted best.

    Of several pairs the one with a map of the kind recto-2um is taken, which draws a single clean line for every sheet, then the
    one with the finest scan, and then the one with the newest map.
    """
    known = {}
    for scroll, about in _samples(OPEN_DATA).items():
        pairs = []
        for scan in (about.get("volumes") or {}).values():
            um, made_from = (scan.get("properties") or {}).get("pixel_size_um"), _files(scan, "ome-zarr")
            if um and made_from:
                pairs += [("recto-2um" in at, -um, at, made_from[0]) for at in _files(scan, "surface-prediction-zarr")]
        if pairs:
            known[scroll] = max(pairs)[2:]
    if not known:
        raise ValueError("The scroll team's catalog could not be read. Give the address of the map, and that of its scan with --scan.")
    for scroll, pair in known.items():
        if short_name(scroll) == short_name(name):
            return pair
    raise ValueError(f"The scroll team's catalog has no surface map of a scroll {name}. It has one of each of these: {', '.join(sorted(known))}.")


def map_and_scan(map_or_name: str, scan: str | None) -> tuple[str, str]:
    """A surface map and its scan, as they are given, or by the name of a scroll where no scan is given."""
    if scan is None and re.search(r"[/\\]", map_or_name):
        raise ValueError("Name the scan that the map was made from with --scan.")
    return scroll_files(map_or_name) if scan is None else (map_or_name, scan)


def fibre_map(scan: str) -> str | None:
    """The address of the map of papyrus fibres that the team has made from this scan, the oldest where there are several.

    None where there is none. The catalog names only the folder, and some folders do not hold the file that describes the map.
    """
    _, name, scroll = _scroll(scan)
    for folder in sorted(at for at in _files(scroll["volumes"][name], "lasagna") if "/fibers/" in at) if scroll else []:
        held = download(f"{OPEN_DATA}/?list-type=2&delimiter=/&prefix={folder.removeprefix(OPEN_DATA + '/')}/") or b""
        if found := re.search(r"<Key>([^<]+\.lasagna\.json)</Key>", held.decode()):
            return f"{OPEN_DATA}/{found[1]}"
    return None


def scan_address(scan_id: str) -> str | None:
    """The address of the scan of the open data with this id, or None where the catalog has no such scan."""
    for about in _samples(OPEN_DATA).values():
        for name, scan in (about.get("volumes") or {}).items():
            if name == scan_id:
                return next(iter(_files(scan, "ome-zarr")), None)
    return None


def map_between(scan: str, other: str) -> np.ndarray | None:
    """The team's map from one scan to another one of the same scroll, over further scans where there is no direct one.

    It is a matrix of 4 x 4 that turns x, y, z and 1 in voxels of the first scan into those of the other. None where there is no map.
    """
    (_, start, scroll), (_, end, same) = _scroll(scan), _scroll(other)
    if not scroll or scroll != same:
        return None
    steps = {}
    for here, about in scroll["volumes"].items():
        for step in about.get("properties", {}).get("transforms") or []:
            there, matrix = step["to_volume_id"], np.vstack([np.array(step["transformation_matrix"], float)[:3], [0, 0, 0, 1]])
            steps.setdefault(here, {})[there] = matrix
            steps.setdefault(there, {})[here] = np.linalg.inv(matrix)
    found = {start: np.eye(4)}
    for at in (ways := [start]):
        for there in steps.get(at, {}).keys() - found.keys():
            found[there] = steps[at][there] @ found[at]
            ways.append(there)
    return found.get(end)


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
