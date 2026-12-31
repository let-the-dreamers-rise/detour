"""The scroll as a page for the browser: the strip of papyrus to walk along, the rolled scroll beside it, and for every letter its place in the scan.

The page needs no server. Its pictures lie in a folder beside it, cut into parts and in three sizes, and its numbers in a script that it loads.
"""

import base64
import html
import json
import os
import re
import zlib
from importlib.resources import files

import imagecodecs
import numpy as np
from scipy import ndimage as ndi

from .layers import Flat, nearest_level, read_surface
from .numbered import surface
from .read import nearby
from .strip import BLACK, FINE, Reading, Strip
from .volume import Prediction, web_address

TILE = 512  # points along the strip in one picture of the finest size, and four times as many in each coarser one
INK, PAPYRUS, READERS = (2, 1 / 2, 1 / 8), (1, 1 / 2, 1 / 8), (1 / 2, 1 / 2, 1 / 8)  # pixels for every point in the three sizes of each picture
INK_QUALITY, PAPYRUS_QUALITY, CUT_QUALITY = 50, 40, 60
UM = 75.0  # micrometres of a pixel at which the papyrus is taken from the scan
PART = 256  # pixels of the papyrus, on each side, that are taken at once
EVEN = 2500.0  # micrometres over which its brightness and contrast are evened out
NODES = 4  # points between two whose place in the scan the page knows: nine of ten letters in between are found to within 25 µm, a fifth of the way to the next sheet
GRAIN = 10.0  # micrometres to which these places are rounded
CELL = 8  # points on each side of a cell of which the page knows who has read it
CUTS = 5.0  # millimetres of the scroll's height from one cut through it to the next
UNREAD, KNOWN, NEW = (150, 148, 144), (236, 220, 188), (176, 204, 230)  # papyrus that no reading covers, read on a published surface, on another only


def smaller(picture: np.ndarray, by: int) -> np.ndarray:
    """The means of squares of `by` x `by` pixels. Those at the right and lower edge are of what there is."""
    rows, columns = (-n % by for n in picture.shape)
    whole = np.pad(picture, ((0, rows), (0, columns)), mode="edge")
    return np.rint(whole.reshape(whole.shape[0] // by, by, -1, by).mean((1, 3))).astype(np.uint8)


def commonest(kind: np.ndarray, by: int) -> np.ndarray:
    """The kind that most pixels of every square of `by` x `by` have."""
    rows, columns = (-n % by for n in kind.shape)
    whole = np.pad(kind, ((0, rows), (0, columns)))
    whole = whole.reshape(whole.shape[0] // by, by, -1, by)
    return np.stack([(whole == k).sum((1, 3)) for k in range(4)]).argmax(0).astype(np.uint8)


def mended(kind: np.ndarray) -> np.ndarray:
    """Closes the finest holes, up to two pixels wide. They are single points that a turn lacks, and would look like dots of ink."""
    there = ndi.binary_closing(np.pad(kind > 0, 2, mode="edge"), np.ones((3, 3)))[2:-2, 2:-2]
    return np.where(there & (kind == 0), ndi.maximum_filter(kind, 3), kind)


class Pictures:
    """Writes the pictures of the page."""

    def __init__(self, folder: str):
        self._folder = folder
        self._paint = np.array([(0, 0, 0, 0), *((*colour, 255) for colour in (UNREAD, KNOWN, NEW))], np.uint8)
        os.makedirs(folder, exist_ok=True)

    def write(self, name: str, number: int, picture: np.ndarray, quality: int | None = None):
        """Writes a picture in shades of grey, or without a quality the kinds of papyrus in their colours."""
        if quality is None:
            raw, ending = imagecodecs.png_encode(np.ascontiguousarray(self._paint[picture]), 9), "png"
        else:
            raw, ending = imagecodecs.webp_encode(np.ascontiguousarray(np.repeat(picture[..., None], 3, 2)), quality, method=5), "webp"
        with open(os.path.join(self._folder, f"{name}-{number:03d}.{ending}"), "wb") as f:
            f.write(raw)

    def cut(self, name: str, wide: int, whole: np.ndarray, quality: int | None = None):
        """Writes a picture of the whole strip in parts that are `wide` pixels wide."""
        for k, left in enumerate(range(0, whole.shape[1], wide)):
            self.write(name, k, whole[:, left : left + wide], quality)


def draw_strip(strip: Strip, pictures: Pictures, sheet: np.ndarray | None):
    """Writes the strip in three sizes, each as a picture of its ink, one of who has read it, and one of the papyrus if there is a `sheet` of it."""
    white = np.rint(255 * (1 - BLACK)).astype(np.uint8)
    ink, kind, end = [], [], strip.starts[-1]
    for k, left in enumerate(range(0, end, TILE * FINE)):
        sure, whose = strip.cut(left, min(left + TILE * FINE, end))
        page = white[sure]
        pictures.write("ink0", k, smaller(page, FINE // INK[0]), INK_QUALITY)
        ink.append(smaller(page, round(FINE / INK[1])))
        kind.append(mended(commonest(strip.kind[whose], round(FINE / READERS[1]))))
        pictures.write("readers0", k, kind[-1])
    halves = [("ink", np.concatenate(ink, 1), INK_QUALITY), ("readers", np.concatenate(kind, 1), None)]
    if sheet is not None:
        pictures.cut("papyrus0", TILE, sheet, PAPYRUS_QUALITY)
        halves.append(("papyrus", smaller(sheet, 2), PAPYRUS_QUALITY))
    for name, half, quality in halves:
        eighth = commonest(half, 4) if quality is None else smaller(half, 4)
        for size, whole in ((1, half), (2, eighth)):
            pictures.cut(f"{name}{size}", round(TILE * 4**size * INK[size]), whole, quality)


def papyrus(strip: Strip, scan: Prediction, level: int) -> np.ndarray:
    """How bright the papyrus is in the scan, with one pixel for the piece between four points of a turn; 0 where there is none."""
    out = np.zeros((strip.high // FINE, strip.starts[-1] // FINE), np.uint8)
    for turn, top, left in zip(strip.turns, strip.tops, strip.starts):
        flat, (rows, columns) = Flat(*read_surface(turn.path), level), (n // FINE for n in turn.shape)
        page = out[top // FINE :, left // FINE :]
        for y in range(0, rows, PART):
            for x in range(0, columns, PART):
                at = [(np.arange(first, min(first + PART, n)) + 0.5) / flat.step for first, n in ((y, rows), (x, columns))]
                part = flat.layers(scan, *at, np.zeros(1))[0]
                page[y : y + part.shape[0], x : x + part.shape[1]] = part
    return out


def shaded(sheet: np.ndarray, um: float) -> np.ndarray:
    """The papyrus as a picture that darkens what it is laid over: its fibres stand out alike everywhere, and where there is none it is white."""
    wide, out = max(round(EVEN / um), 3), np.full(sheet.shape, 255, np.uint8)
    for left in range(0, sheet.shape[1], TILE):
        first = max(left - 2 * wide, 0)
        part = sheet[:, first : left + TILE + 2 * wide].astype(np.float32)
        known = (part > 0).astype(np.float32)
        away = (part - nearby(part, known, wide)) * known
        tone = 0.8 + 0.13 * away / np.sqrt(np.maximum(nearby(away**2, known, wide), 1))
        kept = np.s_[:, left - first : left - first + TILE]
        out[:, left : left + TILE] = np.where(known[kept] > 0, np.rint(255 * np.clip(tone[kept], 0, 1)), 255)
    return out


def places(strip: Strip) -> tuple[np.ndarray, float, float]:
    """Where every `NODES`-th point of the strip lies in the scan: its x and y in voxels, 0 in rows that hold nothing, then the height of the first row
    and the voxels from each row to the next. All points of a row lie at one height."""
    rows, columns = strip.high // FINE + 1, strip.starts[-1] // FINE + 1
    down, along = np.arange(0, rows, NODES), np.arange(0, columns, NODES)
    across, heights = np.full((len(down), len(along), 2), np.nan), np.full(rows, np.nan)
    for turn, top, left in zip(strip.turns, strip.tops, strip.starts):
        points, top, left = surface(turn.path), top // FINE, left // FINE
        some = np.flatnonzero(np.isfinite(points[..., 2]).any(1))
        heights[top + some] = np.nanmedian(points[some, :, 2], 1)
        i, j = (np.flatnonzero((at >= first) & (at < first + n)) for at, first, n in zip((down, along), (top, left), points.shape))
        across[np.ix_(i, j)] = points[np.ix_(down[i] - top, along[j] - left)][..., :2]
    for row in across:
        there = np.flatnonzero(np.isfinite(row[:, 0]))
        if len(there):  # holes are bridged, so that a letter at the edge of one has a place too
            row[:] = np.stack([np.interp(np.arange(len(along)), there, row[there, k]) for k in (0, 1)], 1)
    known = np.flatnonzero(np.isfinite(heights))
    step, first = np.polyfit(known, heights[known], 1)
    return np.nan_to_num(across), float(first), float(step)


def packed(whole: np.ndarray) -> str:
    """Whole numbers from 0 to 65535, rows x columns x 2, as text. They change evenly along a row and hardly from one row to the next, so what is
    packed is how far each lies from where the ones before it lead. All sums run round at 65536, so that nothing can overflow."""
    rest = whole.astype(np.uint16).astype(np.int16)
    for axis in (1, 1, 0):
        rest = np.diff(rest, axis=axis, prepend=np.int16(0))
    folded = ((rest << 1) ^ (rest >> 15)).astype(np.uint16)  # 0, -1, 1, -2, … become 0, 1, 2, 3, …
    return base64.b64encode(zlib.compress(np.stack([folded & 255, folded >> 8]).astype(np.uint8).tobytes(), 9)).decode()


def runs(whose: np.ndarray) -> list[int]:
    """What the cells hold, column by column: each value, and how many times it follows itself."""
    line = whose.T.ravel()
    begin = np.flatnonzero(np.diff(line.astype(int), prepend=-1))
    return np.stack([line[begin], np.diff(begin, append=len(line))], 1).ravel().tolist()


def draw_cuts(scan: Prediction, level: int, heights: np.ndarray, pictures: Pictures) -> list[float]:
    """Writes a cut through the scan at each of the heights, and returns where the edges of all of them lie in it: left, upper, right and lower."""
    size, shape = 2**level, scan.meta(level)["shape"]
    cuts = np.concatenate([scan.read(level, ((z, z + 1), (0, shape[1]), (0, shape[2]))) for z in (heights / size).astype(int)])
    low, high = np.percentile(cuts[cuts > 0], (2, 99.5)) if cuts.any() else (0, 255)
    down, across = (np.flatnonzero(cuts.any(k)) for k in ((0, 2), (0, 1)))
    box = [down[0], down[-1] + 1, across[0], across[-1] + 1] if len(down) else [0, shape[1], 0, shape[2]]
    for k, cut in enumerate(cuts):
        light = np.clip((cut[box[0] : box[1], box[2] : box[3]].astype(np.float32) - low) / max(high - low, 1), 0, 1)
        pictures.write("cut", k, np.rint(255 * light).astype(np.uint8), CUT_QUALITY)
    return [float(edge * size - 0.5) for edge in (box[2], box[0], box[3], box[1])]


def short(reading: str) -> str:
    """A reading's name without the date and number that the scroll team's catalog puts round it: w047 for 20260127000000-w047_2026012713."""
    return re.sub(r"^\d{8,}-(.+?)(_\d+)?$", r"\1", reading)


def write_page(out: str, strip: Strip, pages: list[dict], readings: list[Reading], words: dict, scan: str, um: float, with_papyrus: bool):
    """Writes `index.html` and the folder `browser` beside it.

    `pages` holds the columns of the strip, or its turns if it has none. `words` are the `name` of the scroll, the line that it `says` under it,
    the `notes` about it, whether the pages are `columns`, and at which of them the page `opens`. `with_papyrus` the page shows the papyrus
    itself under the ink, and cuts through the rolled scroll, both from the scan.
    """
    pictures, (across, first, step) = Pictures(os.path.join(out, "browser")), places(strip)
    points, rows, mm = int(strip.starts[-1]) // FINE, strip.high // FINE, strip.pixel * FINE
    about = words | {"scan": web_address(scan), "um": um, "mm": mm, "points": points, "rows": rows, "height": first, "step": step}
    grain = max(round(GRAIN / um), 1)
    about |= {"nodes": NODES, "grain": grain, "shape": list(across.shape[:2]), "across": packed(np.rint(across / grain))}
    about |= {"papyrus": with_papyrus, "tile": TILE, "pixels": {"ink": INK, "papyrus": PAPYRUS, "readers": READERS}, "colours": [UNREAD, KNOWN, NEW]}
    sheet = None
    if with_papyrus:
        volume = Prediction(scan)
        level, many = nearest_level(volume, um, UM), max(round(rows * mm / CUTS), 1)
        sheet = shaded(papyrus(strip, volume, level), mm * 1000)
        heights = first + step * rows * (np.arange(many) + 0.5) / many
        about |= {"cuts": heights.tolist(), "edges": draw_cuts(volume, level, heights, pictures)}
    draw_strip(strip, pictures, sheet)
    wide, middle = 64 * CELL * FINE, np.s_[CELL * FINE // 2 :: CELL * FINE]
    whose = np.concatenate([strip.cut(left, min(left + wide, strip.starts[-1]))[1][middle, middle] for left in range(0, strip.starts[-1], wide)], 1)
    about |= {"cell": CELL, "cells": list(whose.shape), "whose": runs(whose), "readings": [[short(one.name), one.published] for one in readings]}
    about["turns"] = [[turn.number, int(left) // FINE] for turn, left in zip(strip.turns, strip.starts)]
    about["pages"] = [[page["column"], page["left"] / FINE, page["right"] / FINE] for page in pages]
    about["areas"] = [sum(page[f"{key}_cm2"] for page in pages) for key in ("unread", "published", "elsewhere")]
    with open(os.path.join(out, "browser", "strip.js"), "w", encoding="utf-8") as f:
        f.write(f"const SCROLL = {json.dumps(about, ensure_ascii=False, separators=(',', ':'))};\n")
    page = files("detour").joinpath("data", "browser.html").read_text(encoding="utf-8")
    with open(os.path.join(out, "index.html"), "w", encoding="utf-8") as f:
        f.write(page.replace("<title>A scroll</title>", f"<title>{html.escape(words['name'])}, unrolled</title>"))
