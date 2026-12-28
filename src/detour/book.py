"""The `detour-book` command: puts everything that was read of a numbered scroll in its place, and writes the scroll as a book.

A scroll was written in columns side by side along one sheet, so its columns are the pages of a book. On the numbered turns they
follow each other as they were written, and the papyrus that nobody has read yet shows. A page for the browser shows the same strip
in one piece, to walk along.
"""

import argparse
import csv
import os
import re
import sys
import tempfile
import textwrap

import imagecodecs
import numpy as np

from . import browser
from .catalog import published_ink
from .columns import find_columns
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
from .where import finished

COARSE = 4  # rows and columns of the turns of which one is used to see which turns a surface lies on
WIDE = 20.0  # micrometres that a pixel of a published picture may be wide: a stroke of the pen is some 300
PRINTED = 3  # pixels of a page, on each side, in one of the PDF, which so stays under 10 MB for 40 columns
LEAD = 4.0  # millimetres before a column begins at which its page does
REST = 0.25  # share of a column's width
LEAST = 0.02  # share of a column's papyrus that has to be read for it to get a page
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


def write_contents(pdf: Pdf, strip: Strip, pages: list[dict], title: str, says: list[str]):
    """The first pages of the book: what it holds, and the whole strip in rows with the numbers of the columns above it."""
    overview = np.rint(sum(share[..., None] * np.array(colour) for share, colour in zip((*strip.shares, 1 - sum(strip.shares)), (UNREAD, KNOWN, NEW, WHITE))))
    black = (np.nan_to_num(strip.ink) * (strip.shares[1] + strip.shares[2]))[..., None]
    overview = np.rint(overview * (1 - black) + np.array(INK) * black).astype(np.uint8)
    long = round(ROW / strip.pixel / MANY)
    points = (PAPER[0] - 2 * EDGE) / long
    high, y, items = overview.shape[0] * points, PAPER[1] - EDGE - 14, [Words(title, EDGE, PAPER[1] - EDGE - 14, 18, True)]
    for line in (line for text in says for line in textwrap.wrap(text, LETTERS)):
        y -= 15
        items.append(Words(line, EDGE, y, 10))
    for begin in range(0, overview.shape[1], long):
        if y - high - 20 < EDGE + 14:
            pdf.page(*PAPER, *items, *legend(EDGE - 12))
            items, y = [], PAPER[1] - EDGE + 6
        row = overview[:, begin : begin + long]
        y -= high + 20
        items.append(Picture(jpeg(row, 85), row.shape[:2], EDGE, y, row.shape[1] * points, high))
        items += [Words(str(page["column"]), EDGE + (page["left"] / MANY - begin) * points, y + high + 3, 8, page["file"] != "") for page in pages if begin <= page["left"] / MANY < begin + long]
    pdf.page(*PAPER, *items, *legend(EDGE - 12))


def write_page(pdf: Pdf, strip: Strip, page: dict, picture: np.ndarray, name: str, column: bool):
    """A page of the book: one column, or one turn if no columns were found."""
    small = smaller(picture, PRINTED)
    points = min((PAPER[0] - 2 * EDGE) / small.shape[1], (PAPER[1] - 2 * EDGE - 170) / small.shape[0])
    wide, high = small.shape[1] * points, small.shape[0] * points
    y, centimetre = PAPER[1] - EDGE - 48 - high, 5 / strip.pixel * points
    items = [
        Words(f"Column {page['column']}" if column else f"Turn {page['column']}", EDGE, PAPER[1] - EDGE - 14, 18, True),
        Words(f"Turn {page['from_turn']:.2f} to {page['to_turn']:.2f} of {name}, counted from the inside", EDGE, PAPER[1] - EDGE - 32, 10),
        Picture(jpeg(small, 75), small.shape[:2], EDGE, y, wide, high),
        Box(EDGE, y - 14, centimetre, 2, INK),
        Words("1 cm", EDGE + centimetre + 5, y - 16, 8.5),
    ]
    y -= 40
    room, rest = int((y - 2 * EDGE) // 13), page["readings"]
    if len(rest) > room:
        rest, more = rest[: room - 1], f"and {len(rest) - room + 1} more, which columns.csv names"
        items.append(Words(more, EDGE + 50, y - 13 * (room - 1), 9))
    for k, (reading, area, published) in enumerate(rest):
        colour, line = KNOWN if published else NEW, y - 13 * k
        items += [Box(EDGE, line - 1.5, 9, 9, colour), Words(f"{area:.1f} cm²", EDGE + 13, line, 9), Words(reading, EDGE + 50, line, 9)]
    pdf.page(*PAPER, *items, *legend(EDGE - 12))


def bound(strip: Strip, readings: list[Reading], out: str, name: str) -> tuple[list[dict], np.ndarray]:
    """Writes the pages one by one, and returns what each holds and how far apart the columns are, in millimetres."""
    begins, end = find_columns(strip.ink, strip.pixel * MANY) * MANY, int(strip.starts[-1])
    column = len(begins) > 1
    if column:
        apart = np.diff(begins)
        left = np.maximum(begins - round(LEAD / strip.pixel), 0)
        left = np.append(0, left[left > REST * np.median(apart)])  # what is left of the column before the first margin is a page of its own, if it is wide enough
        right, numbers = np.append(left[1:], end), range(1, len(left) + 1)
    else:
        apart, left, right, numbers = np.zeros(0), strip.starts[:-1], strip.starts[1:], [turn.number for turn in strip.turns]
    square, pages, files = (strip.pixel / 10) ** 2, [], os.path.join(out, "pages")
    os.makedirs(files, exist_ok=True)
    for number, a, b in zip(numbers, left.tolist(), right.tolist()):
        ink, whose = strip.cut(a, b)
        many = np.bincount(whose.ravel(), minlength=len(readings) + FIRST)
        _, nobody, known, new = np.bincount(strip.kind, many, minlength=4)
        page = {"column": number, "from_turn": strip.turn_at(a), "to_turn": strip.turn_at(b - 1e-6), "left": a, "right": b}
        page |= {"width_mm": (b - a) * strip.pixel, "papyrus_cm2": (nobody + known + new) * square, "published_cm2": known * square}
        page |= {"elsewhere_cm2": new * square, "unread_cm2": nobody * square}
        order = np.argsort(-many[FIRST:], kind="stable")
        page["readings"] = [(readings[k].name, many[k + FIRST] * square, readings[k].published) for k in order if many[k + FIRST] * square >= SMALL]
        page["file"] = ""
        if known + new >= LEAST * max(nobody + known + new, 1):
            page["file"] = f"pages/{'c' if column else 't'}{number:03d}.jpg"
            with open(os.path.join(out, page["file"]), "wb") as f:
                f.write(jpeg(drawn(ink, strip.kind[whose]), 90))
        pages.append(page)
    return pages, apart * strip.pixel


def spoken(name: str) -> str:
    """A scroll's name as people write it: PHerc. 0139 for PHerc0139, PHerc. Paris 4 for PHercParis4."""
    return re.sub(r"(?<=[a-z])(?=\d)", " ", re.sub(r"^PHerc\.?\s*", "PHerc. ", name))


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
    strip = Strip(turns, folder, readings, pixel)
    found = re.search(r"([^/]+)/volumes/", roll["scan"])
    name = spoken(found[1]) if found else f"scan {volume}"
    pages, apart = bound(strip, readings, args.out, name)
    total = {key: sum(page[key] for page in pages) for key in ("papyrus_cm2", "published_cm2", "elsewhere_cm2", "unread_cm2")}
    long = strip.starts[-1] * pixel / 10
    says = [f"{long:.0f} cm of papyrus, turn {turns[0].number} to {turns[-1].number} from the outside to the inside"]
    if len(apart):
        says[0] = f"{len(pages)} columns of writing, one every {np.median(apart) / 10:.1f} cm, on " + says[0]
    says.append("{published_cm2:.0f} cm² read on published surfaces, {elsewhere_cm2:.0f} cm² on others only, {unread_cm2:.0f} cm² that nobody has read".format(**total))
    notes = [*args.note, *([THANKS] if args.published else [])]
    with open(os.path.join(args.out, "book.pdf"), "wb") as f:
        pdf = Pdf(f, name)
        write_contents(pdf, strip, pages, name, says + notes)
        for page in pages:
            if page["file"]:
                with open(os.path.join(args.out, page["file"]), "rb") as picture:
                    write_page(pdf, strip, page, imagecodecs.jpeg_decode(picture.read()), name, bool(len(apart)))
        pdf.end()
    tables = {"columns.csv": [{k: v for k, v in page.items() if k not in ("left", "right")} | {"readings": ";".join(reading for reading, *_ in page["readings"])} for page in pages]}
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
    p.add_argument("-o", "--out", required=True, help="folder for book.pdf, index.html (the strip to walk along in a browser), the pages as pictures, the ink on every turn, columns.csv and readings.csv")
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
