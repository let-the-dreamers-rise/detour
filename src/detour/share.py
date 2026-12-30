"""The `detour-get` and `detour-give` commands: scrolls that are numbered already, to load and to pass on, so that nobody has to number them again.

On its way a numbered scroll is lighter: of most turns only every other row and column goes along, each place rounded to half a voxel, and
`detour-get` puts the points between in again. A turn that this would bend too much, as it does the narrow ones in the core, goes whole.
"""

import argparse
import concurrent.futures as cf
import hashlib
import io
import json
import os
import re
import shutil
import sys
import zipfile

import numpy as np
import tifffile

from .catalog import short_name
from .numbered import read, surface
from .tifxyz import identity, surface_area
from .volume import web_address
from .where import finished

SITE = "https://let-the-dreamers-rise.github.io/detour/data"  # the numbered scrolls that DETOUR itself offers
EVERY = 2  # of so many rows and columns one goes along
ROUND = 0.5  # voxels to which every place is rounded
BENT = 60.0  # micrometres: a turn goes whole where more than one in twenty of the points between would come back further off than this
LARGE = 45e6  # bytes in one file, after which the next one begins. GitHub warns from 50 MB on
SMALL = {"compression": "zlib", "predictor": 3, "compressionargs": {"level": 9}, "rowsperstrip": 64}
BESIDE = ("roll.json", "umbilicus.json", "spiral-inputs.json", "abs_winding.json", "turns.csv")  # what the other commands read, and the table
LEFT_OUT = "winding_inference"  # the fitter's largest input. Whoever wants it runs detour-roll
WHAT_IT_IS = """{name}, a scroll whose turns were numbered by DETOUR (https://github.com/let-the-dreamers-rise/detour)

Every folder in turns/ is one turn of the roll, as a tifxyz surface in the voxels of this scan:
{scan}
Its number is that of the turn, which grows outwards. turns.csv lists them all, with the area of each and how much of it was filled in where
nothing was seen. filled.tif marks these places. umbilicus.json is the axis of the roll.

Of most turns only every other row and column is here, each place rounded to half a voxel. This command loads the same files and puts in the points between:
detour-get {name}

{note}

Made from data of the Vesuvius Challenge (https://scrollprize.org), which may be used under CC BY-NC 4.0. The same holds for these files.
"""


def sent(n: int, every: int = EVERY) -> np.ndarray:
    """Which of `n` rows or columns go along: one of `every`, and the last."""
    return np.unique(np.r_[0:n:every, n - 1])


def filled_in(values, at, n: int) -> np.ndarray:
    """`values` lie at the rows `at` of `n`, at most two apart. Returns all `n`: a row between two others follows the curve through its four neighbours, or the
    line through the two next to it where the others are missing or lie at another distance. Where one of those two is missing it stays NaN."""
    out = np.full((n, *values.shape[1:]), np.nan)
    out[at] = values
    gap = np.flatnonzero(np.diff(at) == 2)
    wide, even = np.pad(values, [(1, 1)] + [(0, 0)] * (values.ndim - 1), constant_values=np.nan), np.pad(np.diff(at) == 2, 1)
    before, left, right, after = (wide[gap + k] for k in range(4))
    before, after = (np.where(even[gap + k].reshape(-1, *[1] * (values.ndim - 1)), beyond, np.nan) for k, beyond in ((0, before), (2, after)))
    curve = (9 * (left + right) - before - after) / 16
    out[at[gap] + 1] = np.where(np.isfinite(curve), curve, (left + right) / 2)
    return out


def whole_again(points, shape, every: int) -> np.ndarray:
    """All points, `shape` rows and columns, of a turn of which one in `every` rows and columns went along."""
    if every == 1:
        return points
    rows = filled_in(points, sent(shape[0], every), shape[0])
    return filled_in(rows.swapaxes(0, 1), sent(shape[1], every), shape[1]).swapaxes(0, 1)


def _picture(values, **how) -> bytes:
    """An image as the bytes of a TIFF file."""
    out = io.BytesIO()
    tifffile.imwrite(out, values, **how)
    return out.getvalue()


def lighter(folder: str, um: float) -> dict[str, bytes]:
    """The files of one turn as they go along. `um` is the size of a voxel in micrometres."""
    meta, points = json.loads(read(folder, "meta.json")), surface(folder)
    filled, points = tifffile.imread(io.BytesIO(read(folder, "filled.tif"))) > 0, np.round(points / ROUND) * ROUND
    shape = points.shape[:2]
    for every in (EVERY, 1):
        some = np.ix_(*(sent(n, every) for n in shape))
        off = np.linalg.norm(whole_again(points[some], shape, every) - points, axis=-1) * um
        off[some] = np.nan
        off = off[np.isfinite(off)]
        if not len(off) or np.percentile(off, 95) <= BENT:
            break
    points, filled = points[some], filled[some]
    there = np.isfinite(points[..., 0])
    stored = np.where(there[..., None], points, -1).astype("f4")
    area = surface_area(points, EVERY // every)  # at every other point of the whole turn, as detour-roll measures it
    meta |= identity(folder, stored) | {"scale": [k / every for k in meta["scale"]], "area_vx2": area, "area_cm2": area * (um * 1e-4) ** 2}
    meta |= {"bbox": [points[there].min(0).tolist(), points[there].max(0).tolist()], "whole": {"every": every, "rows": shape[0], "columns": shape[1]}}
    files = {f"{k}.tif": _picture(stored[..., i], **SMALL) for i, k in enumerate("xyz")}
    files["filled.tif"] = _picture((255 * (filled & there)).astype("u1"), compression="zlib", compressionargs={"level": 9})
    return files | {"meta.json": json.dumps(meta, indent=2).encode()}


def whole_turn(files: dict[str, bytes], folder: str, um: float) -> None:
    """Writes a turn that has come as `files` into `folder`, with all its points, and only once it is complete."""
    meta = json.loads(files["meta.json"])
    how = meta.pop("whole")
    x, y, z, filled = (tifffile.imread(io.BytesIO(files[f"{k}.tif"])) for k in ("x", "y", "z", "filled"))
    points = np.where((z > 0)[..., None], np.stack([x, y, z], -1), np.nan).astype(float)
    points = whole_again(points, (how["rows"], how["columns"]), how["every"])
    marks = whole_again(np.where(z > 0, filled > 0, np.nan), points.shape[:2], how["every"]) > 0  # a point beside one that was filled in counts as filled in
    there = np.isfinite(points[..., 0])
    stored = np.where(there[..., None], points, -1).astype("f4")
    area = surface_area(points, EVERY)
    meta |= identity(folder, stored) | {"scale": [k * how["every"] for k in meta["scale"]], "area_vx2": area, "area_cm2": area * (um * 1e-4) ** 2}
    meta["bbox"] = [points[there].min(0).tolist(), points[there].max(0).tolist()]
    part = f"{folder}.part"
    shutil.rmtree(part, ignore_errors=True)
    os.makedirs(part)
    for k, axis in enumerate("xyz"):
        tifffile.imwrite(os.path.join(part, f"{axis}.tif"), stored[..., k], compression="zlib")
    tifffile.imwrite(os.path.join(part, "filled.tif"), (255 * (marks & there)).astype("u1"), compression="zlib")
    with open(os.path.join(part, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    os.replace(part, folder)


def _without_places(about: dict) -> dict:
    """What a roll's files say, with only the names of files that lie on the computer on which it was numbered."""
    return {k: os.path.basename(v) if isinstance(v, str) and os.path.isabs(v) else v for k, v in about.items()}


def offered(site: str) -> dict[str, dict]:
    """The numbered scrolls at an address or in a folder, by their names."""
    try:
        return json.loads(read(site, "index.json"))
    except FileNotFoundError as e:
        raise ValueError(f"There are no numbered scrolls at {site}: it holds no index.json.") from e


def pack(roll: str, out: str, name: str | None = None, note: str = "", workers: int = 4, say=print) -> dict:
    """Packs a scroll that `detour-roll` has numbered into zip files in `out`, and lists it in index.json there. Returns its entry of that list."""
    about, scan = finished(roll, "roll.json", "spiral-inputs.json")[1:]
    name, um = name or scan["scroll"]["name"], scan["scroll"]["voxel_size_um"]
    if not re.fullmatch(r"[\w.-]+", name):
        raise ValueError(f"A scroll's name may hold letters, digits, and . _ - only, not {name!r}.")
    scan.pop(LEFT_OUT, None)
    about, beside = _without_places(about), {}
    for file in BESIDE:
        beside[file] = read(roll, file)
    beside["roll.json"], beside["spiral-inputs.json"] = (json.dumps(held, indent=2).encode() for held in (about, scan))
    beside["README.txt"] = WHAT_IT_IS.format(name=name, scan=about["scan"], note=note).encode()
    turns = sorted(t for t in os.listdir(os.path.join(roll, "turns")) if re.fullmatch(r"t\d+", t))
    os.makedirs(out, exist_ok=True)
    listed = {"scan": about["scan"], "heights": about["heights"], "turns": len(turns), "area_cm2": about["area_cm2"], "area_cm2_filled": about["area_cm2_filled"]}
    listed |= {"note": note, "files": []}

    def write(held: dict[str, dict[str, bytes]]):
        file = f"{name}_{min(held)}-{max(held)}.zip"
        inside = {f"turns/{turn}/{k}": raw for turn, files in held.items() for k, raw in files.items()} | (beside if not listed["files"] else {})
        with zipfile.ZipFile(os.path.join(out, file), "w", zipfile.ZIP_DEFLATED) as z:
            for path, raw in inside.items():
                inner = zipfile.ZipInfo(f"{name}/{path}")  # with no date, so that the same roll makes the same file
                inner.external_attr = 0o644 << 16
                z.writestr(inner, raw, zipfile.ZIP_DEFLATED)
        with open(os.path.join(out, file), "rb") as f:
            raw = f.read()
        listed["files"].append({"name": file, "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest(), "turns": sorted(held)})
        say(f"{file}: {len(held)} turns, {len(raw) / 1e6:.0f} MB")

    held, size = {}, sum(map(len, beside.values()))
    with cf.ThreadPoolExecutor(workers) as pool:
        for turn, files in zip(turns, pool.map(lambda t: lighter(os.path.join(roll, "turns", t), um), turns)):
            more = sum(map(len, files.values()))
            if held and size + more > LARGE:
                write(held)
                held, size = {}, 0
            held[turn], size = files, size + more
    write(held)
    index = os.path.join(out, "index.json")
    known = offered(out) if os.path.exists(index) else {}
    with open(index, "w") as f:
        json.dump({**known, name: listed}, f, indent=1)
    return listed


def _unpacked(raw: bytes, part: dict) -> tuple[dict[str, dict[str, bytes]], dict[str, bytes]]:
    """The turns in a zip file and what lies beside them. Whatever is not what the list says, or bears a name that no such file has, is refused."""
    if hashlib.sha256(raw).hexdigest() != part["sha256"]:
        raise ValueError(f"{part['name']} is not the file that index.json speaks of. Try again later.")
    turns, beside = {}, {}
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        for path in z.namelist():
            inside = re.fullmatch(r"[^/\\]+/(?:turns/(t\d+)/((?:x|y|z|filled)\.tif|meta\.json)|([\w-]+\.(?:json|csv|txt)))", path)
            if not inside:
                raise ValueError(f"{part['name']} holds {path!r}, which is no part of a numbered scroll.")
            if inside[1]:
                turns.setdefault(inside[1], {})[inside[2]] = z.read(path)
            else:
                beside[inside[3]] = z.read(path)
    return turns, beside


def fetch(name: str, out: str | None = None, site: str = SITE, workers: int = 4, say=print) -> tuple[str, dict]:
    """Writes the numbered scroll of this name from `site` into the folder `out`, or one of the scroll's own name, like the folder of `detour-roll`.
    Returns the folder and what `site` says of the scroll."""
    index = offered(site)
    found = next((k for k in index if short_name(k) == short_name(name)), None)
    if found is None:
        raise ValueError(f"There is no numbered scroll {name} at {site}. There are: {', '.join(sorted(index)) or 'none'}.")
    out = out or found
    about, begun = index[found], os.path.join(out, "loading.json")
    if os.path.isdir(out) and os.listdir(out):  # goes on only with what it has begun itself
        same = os.path.exists(begun) and json.loads(read(out, "loading.json")) == about
        if not same:
            raise ValueError(f"{out} holds something already. Give another folder with -o.")
    os.makedirs(os.path.join(out, "turns"), exist_ok=True)
    with open(begun, "w") as f:
        json.dump(about, f)
    um, beside = None, {}
    with cf.ThreadPoolExecutor(workers) as pool:
        for k, part in enumerate(about["files"]):  # the first one says how large a voxel is
            missing = [t for t in part["turns"] if not os.path.exists(os.path.join(out, "turns", t, "meta.json"))]
            if k and not missing:
                continue
            say(f"loading {part['name']}, {part['bytes'] / 1e6:.0f} MB, file {k + 1} of {len(about['files'])}")
            turns, more = _unpacked(read(site, part["name"]), part)
            beside |= more
            um = um or json.loads(beside["spiral-inputs.json"])["scroll"]["voxel_size_um"]
            for done in [pool.submit(whole_turn, turns[t], os.path.join(out, "turns", t), um) for t in missing]:
                done.result()
    for file, raw in beside.items():
        with open(os.path.join(out, file), "wb") as f:
            f.write(raw)
    os.remove(begun)
    return out, about


def in_words(name: str, about: dict) -> str:
    """What is known of a numbered scroll, in one line and the note that goes with it."""
    low, high = about["heights"]
    said = f"{name}: {about['turns']} turns, {about['area_cm2']:.0f} cm2 of papyrus, {about['area_cm2_filled']:.0f} cm2 of it filled in where the map shows none"
    said += f", z {low:.0f} to {high:.0f} of the scan {about['scan']}"
    return "\n    ".join([said, *filter(None, [about["note"]])])


def weight(about: dict) -> str:
    """How much there is to load of a numbered scroll."""
    return f"{sum(part['bytes'] for part in about['files']) / 1e6:.0f} MB"


def get(argv=None) -> int:
    p = argparse.ArgumentParser(prog="detour-get", description="Load a scroll whose turns are numbered already.")
    p.add_argument("name", nargs="?", help="the scroll, such as PHerc0139. Without it, all that there are are listed")
    p.add_argument("-o", "--out", help="folder to write to, which the other commands then take like one of detour-roll (default: the scroll's name)")
    p.add_argument("--site", default=SITE, help="address or folder of the numbered scrolls (default: those that DETOUR offers)")
    p.add_argument("--workers", type=int, default=os.cpu_count() or 1, help="threads (default: one for every processor)")
    args = p.parse_args(argv)
    try:
        if args.workers < 1:
            raise ValueError("--workers must be at least 1.")
        if args.name is None:
            for name, about in sorted(offered(args.site).items()):
                print(f"{in_words(name, about)}\n    {weight(about)} to load")
            return 0
        if args.out and web_address(args.out):
            raise ValueError("Give a folder on this computer with -o.")
        out, about = fetch(args.name, args.out, args.site, args.workers, lambda text: print(text, file=sys.stderr, flush=True))
    except (ValueError, OSError, KeyError, zipfile.BadZipFile) as e:
        print(f"detour-get: {e}", file=sys.stderr)
        return 1
    print(in_words(out, about))
    return 0


def give(argv=None) -> int:
    p = argparse.ArgumentParser(prog="detour-give", description="Pack a scroll that detour-roll has numbered, so that others can load it with detour-get.")
    p.add_argument("roll", help="folder that detour-roll wrote")
    p.add_argument("-o", "--out", required=True, help="folder for the zip files and for index.json, which lists all numbered scrolls in it. Put it on the web as it is")
    p.add_argument("--name", help="name of the scroll (default: the one in spiral-inputs.json)")
    p.add_argument("--note", default="", help="what everybody who loads it should know, such as how far the numbers can be trusted")
    p.add_argument("--workers", type=int, default=os.cpu_count() or 1, help="threads (default: one for every processor)")
    args = p.parse_args(argv)
    try:
        if args.workers < 1:
            raise ValueError("--workers must be at least 1.")
        about = pack(args.roll, args.out, args.name, args.note, args.workers, lambda text: print(text, file=sys.stderr, flush=True))
    except (ValueError, OSError, KeyError) as e:
        print(f"detour-give: {e}", file=sys.stderr)
        return 1
    print(f"{args.out}: {about['turns']} turns in {len(about['files'])} file{'s' * (len(about['files']) > 1)}, {weight(about)}")
    return 0
