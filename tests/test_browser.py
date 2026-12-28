"""The page for the browser that `detour-book` writes: its pictures, and the numbers from which it says where in the scan a letter lies."""

import base64
import csv
import json
import re
import shutil
import subprocess
import zlib

import imagecodecs
import numpy as np
import pytest
import test_book
from small_roll import write_level
from test_book import FIRST, TALL, TURNS, along_mm, blots, own, place_at, spoil, writing
from test_known_turns import papyrus
from test_missing import HEIGHTS

from detour import book, browser

roll = test_book.roll


def written(folder, *options):
    """What the command puts into the page: the numbers that its script loads, and the page itself."""
    assert book.main([str(folder / "roll"), "--near", "300", "-o", str(folder / "book"), *options]) == 0
    script = (folder / "book" / "browser" / "strip.js").read_text(encoding="utf-8")
    assert script.startswith("const SCROLL = ") and script.endswith(";\n")
    return json.loads(script[15:-2]), (folder / "book" / "index.html").read_text(encoding="utf-8")


def script_of(page):
    return page[page.rindex("<script>") + 8 : page.rindex("</script>")]


def places(strip, x):
    """The places in the roll, in turns from its inner end, of points along the strip that the page counts from its left end."""
    begins = np.array([left for _, left in strip["turns"]] + [strip["points"]])
    k = np.clip(np.searchsorted(begins, x, side="right") - 1, 0, len(begins) - 2)
    number = np.array([number for number, _ in strip["turns"]])[k] - FIRST
    left, right = along_mm(number + 1), along_mm(number)
    return place_at(left + (right - left) * (x - begins[k]) / (begins[k + 1] - begins[k]))


def in_scan(strip, x, y):
    """What really lies there: every point of `y` rows and `x` columns in voxels of the scan, x y z."""
    winds, first = ("in", HEIGHTS[0]) if strip["step"] > 0 else ("out", HEIGHTS[-1])
    return papyrus(places(strip, x), winds, heights=first + strip["step"] * y)


def nodes(strip):
    """The places that the page knows, unpacked by another way than its own."""
    low, high = np.frombuffer(zlib.decompress(base64.b64decode(strip["across"])), np.uint8).reshape(2, -1).astype(int)
    folded = low + 256 * high
    steps = np.where(folded % 2, -(folded + 1) // 2, folded // 2).reshape(*strip["shape"], 2)
    return steps.cumsum(0).cumsum(1).cumsum(1) % 65536


def whole(folder, strip, layer, size):
    """All parts of one size of a picture side by side, after a look at whether each is as wide as the page takes it to be."""
    dense, wide = strip["pixels"][layer][size], strip["tile"] * 4**size
    parts = [imagecodecs.imread(path) for path in sorted((folder / "book" / "browser").glob(f"{layer}{size}-*"))]
    assert len(parts) == -(-strip["points"] // wide)
    for k, part in enumerate(parts):
        assert part.shape[:2] == tuple(np.ceil([strip["rows"] * dense, min(wide, strip["points"] - k * wide) * dense]))
    return np.concatenate(parts, 1).astype(int)


def test_every_letter_has_its_place_in_the_scan(roll):
    folder, cut = roll
    cut("piece", 2.3, 6.7)
    strip, page = written(folder, *own(folder))
    known, n = nodes(strip) * strip["grain"], strip["nodes"]
    y, x = np.random.default_rng(0).uniform(0, 1, (2, 500)) * [[strip["rows"] - 1], [strip["points"] - 2 * n]]
    i, j = (y / n).astype(int), (x / n).astype(int)
    s, t = (y / n - i)[:, None], (x / n - j)[:, None]
    found = (1 - s) * ((1 - t) * known[i, j] + t * known[i, j + 1]) + s * ((1 - t) * known[i + 1, j] + t * known[i + 1, j + 1])
    right = np.array([in_scan(strip, np.array([a]), np.array([b]))[0, 0] for a, b in zip(x, y)])
    assert np.abs(found - right[:, :2]).max() < 1.0  # voxels: these are a tenth of a millimetre wide here, and the places are rounded to whole ones
    assert np.abs(strip["height"] + strip["step"] * y - right[:, 2]).max() < 0.05
    if node := shutil.which("node"):  # the page reads them alike
        reads = re.search(r"async function unpacked.*?\n}\n", page, re.DOTALL)[0]
        code = f"const ALONG = {strip['shape'][1]}; {reads} unpacked(require('fs').readFileSync(0, 'utf-8')).then((a) => console.log(a.join()));"
        said = subprocess.run([node, "-e", code], input=strip["across"], capture_output=True, text=True, check=True).stdout
        assert np.array_equal(np.array(said.split(","), int).reshape(known.shape), nodes(strip))


def test_places_far_apart_are_packed_and_unpacked():
    whole = np.random.default_rng(1).integers(0, 65536, (7, 9, 2))
    assert np.array_equal(nodes({"across": browser.packed(whole), "shape": [7, 9]}), whole)


def test_the_pictures_show_the_ink_and_who_has_read_it(roll):
    folder, cut = roll
    cut("known", 3.4, 6.6, published=True)
    cut("new", 2.2, 3.7)
    strip, _ = written(folder, "--published", *own(folder))
    assert [number - FIRST for number, _ in strip["turns"]] == [6, 5, 4, 3, 2] and strip["readings"] == [["known", True], ["new", False]]

    def centres(dense, shape):
        return (np.arange(shape[1]) + 0.5) / dense, (np.arange(shape[0]) + 0.5) / dense

    for size in range(3):
        ink, dense = whole(folder, strip, "ink", size)[..., 0], strip["pixels"]["ink"][size]
        x, y = centres(dense, ink.shape)
        place = places(strip, x)
        if size < 2:  # the smallest is too coarse for the small letters of this roll
            right = book.BLACK[writing(place, y * strip["mm"])] * ((place > 2.2) & (place < 6.6))
            assert np.corrcoef(right.ravel(), ink.ravel())[0, 1] < -0.95
        readers = whole(folder, strip, "readers", size)
        x, y = centres(strip["pixels"]["readers"][size], readers.shape)
        place = places(strip, x)
        colours = np.select([(place > 3.4) & (place < 6.6), (place > 2.2) & (place < 3.4)], [2, 3], 1)
        sure = np.all([np.abs(place - end) > 0.04 for end in (2.2, 3.4, 6.6)], 0)
        expected = np.array([(*colour, 255) for colour in strip["colours"]])[colours - 1]
        assert (readers == expected).all(-1)[2:-2, sure].mean() > 0.999
    cells = np.repeat(strip["whose"][::2], strip["whose"][1::2]).reshape(strip["cells"][::-1]).T
    place = places(strip, (np.arange(cells.shape[1]) + 0.5) * strip["cell"])
    sure = np.all([np.abs(place - end) > 0.04 for end in (2.2, 3.4, 6.6)], 0)
    assert (cells == np.select([(place > 3.4) & (place < 6.6), (place > 2.2) & (place < 3.4)], [2, 3], 1))[:, sure].mean() > 0.999
    with open(folder / "book" / "columns.csv") as f:
        columns = list(csv.DictReader(f))
    assert strip["areas"] == pytest.approx([sum(float(row[f"{name}_cm2"]) for row in columns) for name in ("unread", "published", "elsewhere")], abs=0.1)
    assert strip["columns"] and [number for number, *_ in strip["pages"]] == [int(row["column"]) for row in columns]
    assert [(right - left) * strip["mm"] for _, left, right in strip["pages"]] == pytest.approx([float(row["width_mm"]) for row in columns], abs=0.1)
    read = [float(row["published_cm2"]) + float(row["elsewhere_cm2"]) for row in columns]
    assert read[strip["opens"]] == max(read)


def test_what_the_page_says_and_where_it_opens(roll):
    folder, cut = roll
    cut("piece", 1, 9)
    said = 'Found in 1752, "in the villa" <b>& read</b> </script>'
    strip, page = written(folder, *own(folder), "--note", said, "--note", "Two", "--open", "3")
    assert strip["name"] == "PHerc. 0001" and "8 columns of writing" in strip["says"] and strip["notes"] == [said, "Two"]
    assert strip["pages"][strip["opens"]][0] == 3 and strip["scan"] == "https://bucket.s3.amazonaws.com/PHerc0001/volumes/scan.zarr"
    assert b"(Two) Tj" in (folder / "book" / "book.pdf").read_bytes()
    assert "<title>PHerc. 0001, unrolled</title>" in page
    # it works without a server and asks nobody for anything: its links are the name of a file format and where a reader can go
    home = "https://github.com/let-the-dreamers-rise/detour"
    assert re.findall(r'(?:src|href)="(?!data:)([^"]*)"', page) == [home, "browser/strip.js"] and not re.search(r"url\(|@import|fetch\(|XMLHttp|import\(", page)
    assert set(re.findall(r"https?://[\w.-]+", page)) == {"http://www.w3.org", "https://neuroglancer-demo.appspot.com", "https://github.com"}
    # every element that its script asks for is there
    assert set(re.findall(r'\$\("([\w-]+)"\)', page)) <= set(re.findall(r' id="([\w-]+)"', page))
    if node := shutil.which("node"):
        subprocess.run([node, "--check", "-"], input=script_of(page), text=True, check=True)


def test_without_columns_its_pages_are_the_turns(roll):
    folder, cut = roll
    cut("piece", 2.1, 4.9, ink=blots)
    strip, _ = written(folder, *own(folder), "--open", str(FIRST + 90))
    assert not strip["columns"] and [number - FIRST for number, *_ in strip["pages"]] == [4, 3, 2] and strip["opens"] == 0
    assert [left for _, left, _ in strip["pages"]] == [left for _, left in strip["turns"]] and not strip["papyrus"] and "cuts" not in strip


def test_the_papyrus_under_the_ink_comes_from_the_scan(roll):
    folder, cut = roll
    cut("piece", 1, 9)

    def shine(x, y, z):
        return 120 + 40 * np.sin(2 * np.pi * z / 9) + 40 * np.sin(2 * np.pi * x / 13)

    z, y, x = np.ogrid[:120, :300, :300]
    volume = np.broadcast_to(np.rint(shine(x, y, z)), (120, 300, 300)).astype(np.uint8).copy()
    volume[:, :20], volume[:, 285:], volume[..., :10], volume[..., 290:] = 0, 0, 0, 0
    scan = str(folder / "20260102150214-100um-test.zarr")
    write_level(scan, volume, 64, None)
    spoil(folder, "roll/roll.json", {"scan": scan})
    strip, _ = written(folder, *own(folder), "--papyrus")
    assert strip["papyrus"] and strip["scan"] is None and strip["edges"] == [9.5, 19.5, 289.5, 284.5]
    for size in range(2):
        shown, dense = whole(folder, strip, "papyrus", size)[..., 0], strip["pixels"]["papyrus"][size]
        x, y = ((np.arange(n) + 0.5) / dense for n in shown.shape[::-1])
        right = shine(*np.moveaxis(in_scan(strip, x[:-4], y), -1, 0))
        assert np.corrcoef(right.ravel(), shown[:, :-4].ravel())[0, 1] > 0.85
    assert len(strip["cuts"]) == round(TALL / browser.CUTS)
    for k, height in enumerate(strip["cuts"]):
        picture = imagecodecs.imread(folder / "book" / "browser" / f"cut-{k:03d}.webp")[..., 0].astype(float)
        right = volume[int(height), 20:285, 10:290].astype(float)
        assert picture.shape == right.shape and np.corrcoef(right.ravel(), picture.ravel())[0, 1] > 0.95
    assert sorted(strip["cuts"], reverse=strip["step"] < 0) == strip["cuts"] and min(strip["cuts"]) > HEIGHTS[0] and max(strip["cuts"]) < HEIGHTS[-1]
    assert len(TURNS) == len(strip["turns"])


def test_smaller_pictures():
    picture = np.arange(30, dtype=np.uint8).reshape(5, 6)
    assert np.array_equal(browser.smaller(picture, 2), [[4, 6, 8], [16, 18, 20], [24, 26, 28]])  # 3.5 to 4, …: halves go to the even number
    kinds = np.array([[1, 1, 2, 2], [1, 3, 2, 0], [3, 3, 0, 0]], np.uint8)
    assert np.array_equal(browser.commonest(kinds, 2), [[1, 2], [0, 0]])
    kinds = np.full((9, 9), 2, np.uint8)
    kinds[4, 4] = kinds[0:5, 7:9] = 0
    mended = browser.mended(kinds)
    assert mended[4, 4] == 2 and not mended[1:3, 8].any()


@pytest.mark.parametrize(
    "name, said",
    [("20260127000000-w047_2026012713", "w047"), ("20261028201525-crop1711-lines123-v9", "crop1711-lines123-v9"), ("t053", "t053"), ("1218_2", "1218_2")],
)
def test_short_names(name, said):
    assert browser.short(name) == said
