"""The PDF writer: whether what it writes is a PDF as a reader takes it apart."""

import io
import re

import imagecodecs
import numpy as np

from detour.pdf import Box, Pdf, Picture, Words


def test_every_part_is_where_the_file_says():
    file, grey = io.BytesIO(), np.arange(3 * 40 * 30, dtype=np.uint8).reshape(40, 30, 3)
    jpeg = imagecodecs.jpeg_encode(grey, 90)
    pdf = Pdf(file, "A scroll (whole)")
    pdf.page(200, 300, Words("Column 1 (\\ 5 cm², µ, Ω)", 10, 280, 12, True), Picture(jpeg, (40, 30), 10, 20, 60, 80), Box(1, 2, 3, 4, (255, 0, 51)))
    pdf.page(595, 842, Words("last", 1.5, 2, 8.5))
    pdf.end()
    raw = file.getvalue()
    assert raw.startswith(b"%PDF-1.4") and raw.endswith(b"%%EOF\n")
    begin = int(re.search(rb"startxref\n(\d+)\n%%EOF\n$", raw)[1])
    size, table = re.match(rb"xref\n0 (\d+)\n((?:\d{10} \d{5} [nf] \n)+)trailer", raw[begin:]).groups()
    starts = [int(line[:10]) for line in table.splitlines()]
    assert len(starts) == int(size)
    parts = {k: raw[at:].split(b"\nendobj\n")[0] for k, at in enumerate(starts) if k}
    assert all(part.startswith(b"%d 0 obj\n" % k) for k, part in parts.items())
    tree = parts[int(re.search(rb"/Pages (\d+) 0 R", parts[int(re.search(rb"/Root (\d+) 0 R", raw)[1])])[1])]
    pages = [parts[int(k)] for k in re.search(rb"/Kids \[(.*)\]", tree)[1].split(b" 0 R") if k.strip()]
    assert b"/Count 2 " in tree and len(pages) == 2 and all(b"/Type /Page " in page for page in pages)
    for part in parts.values():
        if b"stream\n" in part:
            about, data = part.split(b"stream\n", 1)
            assert len(data) == int(re.search(rb"/Length (\d+)", about)[1]) + len(b"\nendstream")
    picture = parts[int(re.search(rb"/P1 (\d+) 0 R", pages[0])[1])]
    assert jpeg in picture and b"/Width 30 /Height 40 " in picture
    drawn = parts[int(re.search(rb"/Contents (\d+) 0 R", pages[0])[1])]
    assert "(Column 1 \\(\\\\ 5 cm², µ, ?\\)) Tj".encode("cp1252") in drawn
    assert b"60.00 0 0 80.00 10.00 20.00 cm /P1 Do" in drawn and b"1.000 0.000 0.200 rg 1.00 2.00 3.00 4.00 re f" in drawn
    assert b"/MediaBox [0 0 595 842]" in pages[1] and b"/P1" not in pages[1]
    assert b"/Title (A scroll \\(whole\\))" in raw
