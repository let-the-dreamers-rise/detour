"""The `detour-book` command: puts everything that was read of a numbered scroll in its place, and writes the scroll as a book.

A scroll was written in columns side by side along one sheet, so its columns are the pages of a book. On the numbered turns they
follow each other as they were written, and the papyrus that nobody has read yet shows. Every page is laid flat, true to size, and is
written as a surface and as a picture. A page for the browser shows the whole strip in one piece, to walk along.
"""

import argparse
import csv
import json
import os
import sys
import tempfile
import textwrap

import imagecodecs
import numpy as np
from scipy import ndimage as ndi

from . import browser
from .catalog import published_ink, scroll_name
from .columns import find_columns
from .flat import lay_flat, read_at
from .lettering import letters, with_foot
from .numbered import Turns
from .pdf import Box, Pdf, Picture, Words
from .strip import (
    BLACK,
    FINE,
    FIRST,
    MANY,
    SMALL,
    Reading,
    Strip,
    lay,
    numbered_turns,
    own_readings,
    put_together,
)
from .tifxyz import surface_area, write_surface
from .where import finished

COARSE = 4  # rows and columns of the turns of which one is used to see which turns a surface lies on
WIDE = 20.0  # micrometres that a pixel of a published picture may be wide: a stroke of the pen is some 300
PRINTED = 3  # pixels of a page, on each side, in one of the PDF, which so stays under 10 MB for 40 columns
LEAD = 4.0  # millimetres before a column begins at which its page does
REST = 0.25  # share of a column's width
LEAST = 0.02  # share of a column's papyrus that has to be read for it to get a picture and a page in the PDF
NUMBERS = 32  # pixels; the height of the numbers over the banner
LONGEST = 65_000  # pixels that a side of a JPEG may have, a little less than its format allows
ROW = 300.0  # millimetres of the strip in one row of the contents
PAPER = 595.0, 842.0  # points of a page of A4, and what is left free round it
EDGE = 40.0
WHITE, UNREAD, KNOWN, NEW, INK = (255, 255, 255), (206, 204, 200), (236, 220, 188), (190, 220, 242), (24, 16, 10)
SAYS = ("read on a published surface", "read on another surface only", "papyrus that nobody has read")
LETTERS = 100  # in one line under the title
THANKS = "Scan and published ink: Vesuvius Challenge, CC BY-NC 4.0"


def drawn(ink: np.ndarray, kind: np.ndarray) -> np.ndarray:
    """A picture for people: ink in black, on a ground that says by its colour who has read it, if anybody."""
    ground = np.array([WHITE, UNREAD, KNOWN, NEW], np.float32)[:, None]
    black = BLACK[None, :, None] * np.array([0, 0, 1, 1])[:, None, None]
    return np.rint(ground * (1 - black) + np.array(INK) * black).astype(np.uint8)[kind, ink]


def jpeg(picture: np.ndarray, level: int) -> bytes:
    return imagecodecs.jpeg_encode(picture, level)


def smaller(picture: np.ndarray, by: int) -> np.ndarray:
    rows, columns = (n // by for n in picture.shape[:2])
    return np.rint(picture[: by * rows, : by * columns].reshape(rows, by, columns, by, 3).mean((1, 3))).astype(np.uint8)


def legend(y: float) -> list:
    """What the colours mean, in one line."""
    out = []
    for k, (colour, says) in enumerate(zip((KNOWN, NEW, UNREAD), SAYS)):
        x = EDGE + 172 * k
        out += [Box(x, y, 9, 9, colour), Words(says, x + 13, y + 1.5, 8.5)]
    return out


def overview(strip: Strip) -> np.ndarray:
    """The whole strip as one small picture, a pixel for `MANY` x `MANY` of it."""
    ground = sum(share[..., None] * np.array(colour) for share, colour in zip((*strip.shares, 1 - sum(strip.shares)), (UNREAD, KNOWN, NEW, WHITE)))
    black = (np.nan_to_num(strip.ink) * (strip.shares[1] + strip.shares[2]))[..., None]
    return np.rint(ground * (1 - black) + np.array(INK) * black).astype(np.uint8)


def banner(whole: np.ndarray, pages: list[dict], words: str, um: float) -> np.ndarray:
    """The whole strip as one picture for people, with the number of every page above it and a mark where each begins. `whole` is the strip,
    one pixel `um` micrometres wide."""
    band = np.zeros((2 * NUMBERS, whole.shape[1]))
    for page in pages:
        left, right = page["left"] // MANY, min(page["right"] // MANY, whole.shape[1])
        band[-NUMBERS // 2 :, left : left + 2] = 1
        number = letters(str(page["column"]), NUMBERS)[:NUMBERS, : right - left]
        begin = left + (right - left - number.shape[1]) // 2
        band[NUMBERS // 4 :][:NUMBERS, begin : begin + number.shape[1]] = number
    band = np.rint(255 - band[..., None] * (255 - np.array(INK))).astype(np.uint8)
    picture, by = np.concatenate([band, whole]), -(-whole.shape[1] // LONGEST)
    return with_foot(smaller(picture, by), words, um * by)


def write_contents(pdf: Pdf, strip: Strip, whole: np.ndarray, pages: list[dict], title: str, says: list[str]):
    """The first pages of the book: what it holds, and the whole strip in rows with the numbers of the columns above it."""
    long = round(ROW / strip.pixel / MANY)
    long = max(long, -(-whole.shape[1] // max(round(whole.shape[1] / long), 1)))  # less than half a row more is shared out among the rows
    points = (PAPER[0] - 2 * EDGE) / long
    high, y, items = whole.shape[0] * points, PAPER[1] - EDGE - 14, [Words(title, EDGE, PAPER[1] - EDGE - 14, 18, True)]
    for line in (line for text in says for line in textwrap.wrap(text, LETTERS)):
        y -= 15
        items.append(Words(line, EDGE, y, 10))
    for begin in range(0, whole.shape[1], long):
        if y - high - 20 < EDGE + 14:
            pdf.page(*PAPER, *items, *legend(EDGE - 12))
            items, y = [], PAPER[1] - EDGE + 6
        row = whole[:, begin : begin + long]
        y -= high + 20
        items.append(Picture(jpeg(row, 85), row.shape[:2], EDGE, y, row.shape[1] * points, high))
        items += [Words(str(page["column"]), EDGE + (page["left"] / MANY - begin) * points, y + high + 3, 8, page["file"] != "") for page in pages if begin <= page["left"] / MANY < begin + long]
    pdf.page(*PAPER, *items, *legend(EDGE - 12))


def write_page(pdf: Pdf, strip: Strip, page: dict, name: str, kind: str):
    """A page of the book: one column, or one turn if no columns were found."""
    small, shape = page["small"]
    points = min((PAPER[0] - 2 * EDGE) / shape[1], (PAPER[1] - 2 * EDGE - 170) / shape[0])
    wide, high = shape[1] * points, shape[0] * points
    y, centimetre = PAPER[1] - EDGE - 48 - high, 10 / strip.pixel / PRINTED * points
    items = [
        Words(f"{kind.capitalize()} {page['column']}", EDGE, PAPER[1] - EDGE - 14, 18, True),
        Words(f"Turn {page['from_turn']:.2f} to {page['to_turn']:.2f} of {name}, counted from the inside", EDGE, PAPER[1] - EDGE - 32, 10),
        Picture(small, shape, EDGE, y, wide, high),
        Box(EDGE, y - 14, centimetre, 2, INK),
        Words("1 cm", EDGE + centimetre + 5, y - 16, 8.5),
    ]
    y -= 40
    room, rest = int((y - 2 * EDGE) // 13), page["readings"]
    if len(rest) > room:
        rest, more = rest[: room - 1], f"and {len(rest) - room + 1} more, which columns.csv names"
        items.append(Words(more, EDGE + 54, y - 13 * (room - 1), 9))
    for k, (reading, area, published) in enumerate(rest):
        colour, line = KNOWN if published else NEW, y - 13 * k
        items += [Box(EDGE, line - 1.5, 9, 9, colour), Words(f"{area:.1f} cm²", EDGE + 13, line, 9), Words(reading, EDGE + 54, line, 9)]
    pdf.page(*PAPER, *items, *legend(EDGE - 12))


def write_leaf(strip: Strip, left: int, right: int, folder: str, um: float, about: dict) -> tuple[np.ndarray, float]:
    """Writes the papyrus between two places of the strip as a flat surface, with `about` in its meta.json. Returns the picture of it that
    fits the surface, `FINE` pixels from one of its points to the next, and how much of it is true to size."""
    (ink, whose), (points, filled), step = strip.cut(left, right), strip.points(left, right), strip.turns[0].step
    net = lay_flat(points, step)
    where, true = net.where(), round(net.true(), 4)
    points = read_at(points, where)
    write_surface(
        points,
        folder,
        step,
        "detour-book",
        about["target_volume"],
        1.0,
        um,
        surface_area(points, 2),
        packed="zlib",
        filled=read_at(filled, where),
        true_to_size=true,
        **{key: value for key, value in about.items() if key != "target_volume"},
    )
    where = net.where(FINE) * FINE
    there = np.isfinite(where[..., 0])
    places, last = where[there].T, np.array(ink.shape)[:, None] - 1
    page = np.zeros((2, *there.shape), np.uint8)
    page[0][there] = np.rint(ndi.map_coordinates(ink, places, np.float32, 1, mode="nearest"))
    page[1][there] = strip.kind[whose[tuple(np.minimum(np.rint(places).astype(int), last))]]
    return drawn(*page), true


def bound(strip: Strip, readings: list[Reading], out: str, name: str, um: float, about: dict) -> tuple[list[dict], np.ndarray]:
    """Writes the pages one by one, each as a flat surface and as a picture, and returns what each holds and how far apart the columns
    are, in millimetres. `about` goes into the meta.json of every surface."""
    begins, end = find_columns(strip.ink, strip.pixel * MANY) * MANY, int(strip.starts[-1])
    kind = "column" if len(begins) > 1 else "turn"
    if kind == "column":
        apart = np.diff(begins)
        left = np.maximum(begins - LEAD / strip.pixel, 0).astype(int) // FINE * FINE
        left = np.append(0, left[left > REST * np.median(apart)])  # what is left of the column before the first margin is a page of its own, if it is wide enough
        right, numbers = np.append(left[1:], end), range(1, len(left) + 1)
    else:
        apart, left, right, numbers = np.zeros(0), strip.starts[:-1], strip.starts[1:], [turn.number for turn in strip.turns]
    square, pages, digits = (strip.pixel / 10) ** 2, [], max(len(str(max(numbers))), 2)
    os.makedirs(os.path.join(out, "pages"), exist_ok=True)
    for number, a, b in zip(numbers, left.tolist(), right.tolist()):
        many = np.bincount(strip.cut(a, b)[1].ravel(), minlength=len(readings) + FIRST)
        _, nobody, known, new = np.bincount(strip.kind, many, minlength=4)
        page = {"column": number, "from_turn": strip.turn_at(a), "to_turn": strip.turn_at(b - 1e-6), "left": a, "right": b}
        page |= {"width_mm": (b - a) * strip.pixel, "papyrus_cm2": (nobody + known + new) * square, "published_cm2": known * square}
        page |= {"elsewhere_cm2": new * square, "unread_cm2": nobody * square}
        order = np.argsort(-many[FIRST:], kind="stable")
        page["readings"] = [(readings[k].name, many[k + FIRST] * square, readings[k].published) for k in order if many[k + FIRST] * square >= SMALL]
        page |= {"surface": "", "true_to_size": "", "file": ""}
        if nobody + known + new:
            leaf = f"pages/{kind}_{number:0{digits}d}"
            page["surface"] = f"{leaf}.tifxyz"
            own = {key: round(page[key], 3) for key in ("from_turn", "to_turn")}
            picture, page["true_to_size"] = write_leaf(strip, a, b, os.path.join(out, page["surface"]), um, about | {kind: number} | own)
        if known + new >= LEAST * max(nobody + known + new, 1):
            page["file"], small = f"{leaf}.jpg", smaller(picture, PRINTED)
            page["small"] = jpeg(small, 75), small.shape[:2]
            with open(os.path.join(out, page["file"]), "wb") as f:
                f.write(jpeg(with_foot(picture, f"{name}, {kind} {number}", strip.pixel * 1000), 90))
        pages.append(page)
    return pages, apart * strip.pixel


def run(args) -> dict:
    axis, roll, scan = finished(args.roll, "roll.json", "spiral-inputs.json")
    um, volume = scan["scroll"]["voxel_size_um"], scan["volume_uuid"]
    readings = [Reading(at, picture, True) for at, picture in published_ink(roll["scan"], WIDE).items()] if args.published else []
    if args.published and not readings:
        raise ValueError(f"The scroll team's catalog holds no picture of ink for {roll['scan']}.")
    for folder, pictures in args.read or []:
        readings += own_readings(folder, pictures)
    turns, near = numbered_turns(args.roll), args.near / um
    rough = Turns(os.path.join(args.roll, "turns"), axis, 1.0, (0, np.inf), COARSE)
    folder, laid = os.path.join(args.out, "turns"), {turn.number: [] for turn in turns}
    os.makedirs(folder, exist_ok=True)
    pixel = turns[0].step / FINE * um / 1000
    with tempfile.TemporaryDirectory(dir=args.out) as work:
        for number, reading in enumerate(readings):
            for turn, pixels, at in lay(reading, turns, rough, near, volume, um, work):
                laid[turn].append((number, pixels, at))
                reading.turns += (turn,)
            on = f"on turns {', '.join(map(str, sorted(reading.turns)))}" if reading.turns else "on no turn"
            print(f"{number + 1} of {len(readings)}: {reading.name}, {on}", file=sys.stderr, flush=True)
        del rough
        some = [k for k, turn in enumerate(turns) if laid[turn.number]]
        if not some:
            raise ValueError(f"Nothing that was read lies on the turns of {args.roll}.")
        turns = turns[some[0] : some[-1] + 1]
        for turn in turns:
            for reading, pixels in zip(readings, put_together(turn, readings, laid[turn.number], folder)):
                reading.area_cm2 += int(pixels) * (pixel / 10) ** 2
    strip, name = Strip(turns, folder, readings, pixel), scroll_name(roll["scan"]) or f"scan {volume}"
    with open(os.path.join(turns[0].path, "meta.json")) as f:
        about = {"target_volume": json.load(f)["target_volume"], "coordinates": {"volume_uuid": volume, "scale_factor": 1.0}}
    pages, apart = bound(strip, readings, args.out, name, um, about)
    kind, whole = "column" if len(apart) else "turn", overview(strip)
    with open(os.path.join(args.out, "banner.jpg"), "wb") as f:
        f.write(jpeg(banner(whole, pages, f"{name}, {len(pages)} {kind}s", pixel * MANY * 1000), 90))
    total = {key: sum(page[key] for page in pages) for key in ("papyrus_cm2", "published_cm2", "elsewhere_cm2", "unread_cm2")}
    long = strip.starts[-1] * pixel / 10
    says = [f"{long:.0f} cm of papyrus, turn {turns[0].number} to {turns[-1].number} from the outside to the inside"]
    if len(apart):
        says[0] = f"{len(pages)} columns of writing, one every {np.median(apart) / 10:.1f} cm, on " + says[0]
    says.append("{published_cm2:.0f} cm² read on published surfaces, {elsewhere_cm2:.0f} cm² on others only, {unread_cm2:.0f} cm² that nobody has read".format(**total))
    notes = [*args.note, *([THANKS] if args.published else [])]
    with open(os.path.join(args.out, "book.pdf"), "wb") as f:
        pdf = Pdf(f, name)
        write_contents(pdf, strip, whole, pages, name, says + notes)
        for page in pages:
            if page["file"]:
                write_page(pdf, strip, page, name, kind)
        pdf.end()
    tables = {"columns.csv": [{k: v for k, v in page.items() if k not in ("left", "right", "small")} | {"readings": ";".join(reading for reading, *_ in page["readings"])} for page in pages]}
    tables["readings.csv"] = [
        {"number": k + FIRST, "name": one.name, "published": one.published, "area_cm2": one.area_cm2, "turns": ";".join(map(str, sorted(one.turns)))}
        | {"surface": one.surface, "picture": one.picture}
        for k, one in enumerate(readings)
    ]
    for file, rows in tables.items():
        with open(os.path.join(args.out, file), "w", newline="") as f:
            table = csv.DictWriter(f, list(rows[0]))
            table.writeheader()
            table.writerows({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()} for row in rows)
    numbers, read = [page["column"] for page in pages], [page["published_cm2"] + page["elsewhere_cm2"] for page in pages]
    opens = int(np.argmax(read) if args.open is None else np.argmin(np.abs(np.array(numbers) - args.open)))
    words = {"name": name, "says": says[0], "notes": notes, "columns": len(apart) > 0, "opens": opens}
    browser.write_page(args.out, strip, pages, readings, words, roll["scan"], um, args.papyrus)
    return {"name": name, "says": says, "columns": len(apart) > 0}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="detour-book", description="Put everything that was read of a numbered scroll in its place, and write the scroll as a book.")
    p.add_argument("roll", help="folder that detour-roll wrote")
    p.add_argument("--published", action="store_true", help="take the pictures of ink that the scroll team has published of this scroll")
    p.add_argument("--read", nargs=2, action="append", metavar=("SURFACES", "PICTURES"), help="take what detour-read has read: the surfaces and the folder with their pictures")
    p.add_argument("-o", "--out", required=True, help="folder for book.pdf, index.html (the strip to walk along in a browser), banner.jpg (all of it in one picture), pages (each as a flat surface and as a picture), turns (the ink on each), columns.csv and readings.csv")
    p.add_argument("--near", type=float, default=56.0, help="a surface lies on a turn that is at most so many micrometres away (default: %(default)s)")
    p.add_argument("--papyrus", action="store_true", help="show the papyrus itself under the ink in the browser, and cuts through the rolled scroll. Both are taken from the scan")
    p.add_argument("--open", type=int, metavar="COLUMN", help="column, or turn if there are no columns, at which index.html opens (default: the one of which most was read)")
    p.add_argument("--note", action="append", default=[], metavar="TEXT", help="a line for the first page of the book and for index.html, such as whom to thank. Give it once for every line")
    args = p.parse_args(argv)
    if not (args.published or args.read):
        p.error("take the published pictures with --published, or others with --read")
    try:
        found = run(args)
    except (ValueError, OSError, KeyError) as e:
        print(f"detour-book: {e}", file=sys.stderr)
        return 1
    print("\n".join([f"{found['name']}: {found['says'][0]}", found["says"][1]]))
    if not found["columns"]:
        print("No even row of columns stands out, so every turn has a page of its own.")
    print(f"To walk along it, open {os.path.join(args.out, 'index.html')} in a browser.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
