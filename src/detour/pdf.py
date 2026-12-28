"""Writes a PDF file page by page: JPEG pictures as they are, words in Helvetica and coloured boxes.

All places are in points, 72 to the inch, from the lower left corner of the page.
"""

from dataclasses import dataclass

FONTS = ("Helvetica", "Helvetica-Bold")


@dataclass
class Picture:
    jpeg: bytes
    shape: tuple[int, int]  # rows and columns of pixels
    x: float
    y: float
    wide: float
    high: float


@dataclass
class Words:
    text: str
    x: float
    y: float
    size: float
    bold: bool = False


@dataclass
class Box:
    x: float
    y: float
    wide: float
    high: float
    colour: tuple[int, int, int]


class Pdf:
    """Writes the pages one after the other, so that only one has to be held in memory. What is written is a PDF once `end` was called."""

    def __init__(self, file, title: str):
        self._file, self._starts, self._pages = file, {}, []
        self._file.write(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
        self._tree, self._next = 1, 2  # the list of pages comes last, but every page names it
        fonts = [self._add(f"<< /Type /Font /Subtype /Type1 /BaseFont /{name} /Encoding /WinAnsiEncoding >>".encode()) for name in FONTS]
        self._fonts = " ".join(f"/F{k} {number} 0 R" for k, number in enumerate(fonts))
        self._about = self._add(b"<< /Title (" + _text(title) + b") /Producer (detour-book) >>")

    def _add(self, body: bytes, number: int | None = None) -> int:
        """Writes an object and returns its number."""
        if number is None:
            number, self._next = self._next, self._next + 1
        self._starts[number] = self._file.tell()
        self._file.write(b"%d 0 obj\n%s\nendobj\n" % (number, body))
        return number

    def _stream(self, about: str, data: bytes) -> int:
        return self._add(f"<< {about} /Length {len(data)} >>\nstream\n".encode() + data + b"\nendstream")

    def page(self, wide: float, high: float, *items):
        drawn, pictures = [], []
        for item in items:
            if isinstance(item, Picture):
                rows, columns = item.shape
                about = f"/Type /XObject /Subtype /Image /Width {columns} /Height {rows} /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode"
                pictures.append(self._stream(about, item.jpeg))
                drawn.append(f"q {item.wide:.2f} 0 0 {item.high:.2f} {item.x:.2f} {item.y:.2f} cm /P{len(pictures)} Do Q".encode())
            elif isinstance(item, Words):
                drawn.append(f"BT /F{int(item.bold)} {item.size:g} Tf {item.x:.2f} {item.y:.2f} Td (".encode() + _text(item.text) + b") Tj ET")
            else:
                colour = " ".join(f"{value / 255:.3f}" for value in item.colour)
                drawn.append(f"{colour} rg {item.x:.2f} {item.y:.2f} {item.wide:.2f} {item.high:.2f} re f 0 g".encode())
        held = " ".join(f"/P{k} {number} 0 R" for k, number in enumerate(pictures, 1))
        content = self._stream("", b"\n".join(drawn))
        self._pages.append(
            self._add(
                f"<< /Type /Page /Parent {self._tree} 0 R /MediaBox [0 0 {wide:g} {high:g}] /Contents {content} 0 R "
                f"/Resources << /Font << {self._fonts} >> /XObject << {held} >> >> >>".encode()
            )
        )

    def end(self):
        kids = " ".join(f"{number} 0 R" for number in self._pages)
        self._add(f"<< /Type /Pages /Count {len(self._pages)} /Kids [{kids}] >>".encode(), self._tree)
        root, begin = self._add(f"<< /Type /Catalog /Pages {self._tree} 0 R >>".encode()), self._file.tell()
        self._file.write(b"xref\n0 %d\n0000000000 65535 f \n" % self._next)
        self._file.writelines(b"%010d 00000 n \n" % self._starts[number] for number in range(1, self._next))
        self._file.write(f"trailer\n<< /Size {self._next} /Root {root} 0 R /Info {self._about} 0 R >>\nstartxref\n{begin}\n%%EOF\n".encode())


def _text(words: str) -> bytes:
    """Words as a PDF holds them. A letter that its plain fonts lack becomes a question mark."""
    return words.encode("cp1252", "replace").replace(b"\\", b"\\\\").replace(b"(", b"\\(").replace(b")", b"\\)")
