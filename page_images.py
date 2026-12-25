"""
page_images.py
--------------
Pictures of PDF pages with the quoted words marked in yellow, so a visitor can
see each statement where it stands in the paper. They are made while a PDF is
read, because the app doesn't keep the PDFs themselves.
"""

import io

import ocr
from source_text import span_of

WIDTH = 900  # pixels; readable on a laptop, about 100 KB a page
JPEG_QUALITY = 70
MAX_PAGES = 12  # per paper
MAX_HEIGHT = 2.5  # times the width; a PDF can claim a page is a kilometre long
MARK = (255, 205, 0, 105)


def _lines(text_page, start: int, end: int, raw: str) -> list[list[float]]:
    """[left, bottom, right, top] of each line of the characters start..end."""
    lines = []
    for place in range(start, end):
        if raw[place].isspace():
            continue
        left, bottom, right, top = text_page.get_charbox(place, loose=True)
        if right <= left or top <= bottom:
            continue
        now = lines[-1] if lines else None
        middle = (bottom + top) / 2
        if now and now[1] <= middle <= now[3] and left >= now[0] - 1:
            now[1], now[2], now[3] = min(now[1], bottom), max(now[2], right), max(now[3], top)
        else:
            lines.append([left, bottom, right, top])
    return lines


def _marked_page(page, quotes: list[str]) -> bytes | None:
    """The page as a JPEG, or None if none of the quotes is found on it."""
    from PIL import Image, ImageDraw

    if page.get_rotation():
        return None  # its letters and its picture don't line up
    text_page = page.get_textpage()
    try:
        raw = text_page.get_text_range()
        spans = [span for span in (span_of(raw, quote) for quote in quotes) if span]
        lines = [line for start, end in spans for line in _lines(text_page, start, end, raw)]
    finally:
        text_page.close()
    if not lines:
        return None
    left, bottom, right, top = page.get_cropbox()
    if not (right - left > 50 and 0 < top - bottom < MAX_HEIGHT * (right - left)):
        return None
    scale = WIDTH / (right - left)
    bitmap = page.render(scale=scale)
    try:
        picture = bitmap.to_pil().convert("RGBA")
    finally:
        bitmap.close()
    marks = Image.new("RGBA", picture.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(marks)
    for x0, y0, x1, y1 in lines:
        draw.rectangle(
            [(x0 - left) * scale, (top - y1) * scale, (x1 - left) * scale, (top - y0) * scale],
            fill=MARK,
        )
    out = io.BytesIO()
    Image.alpha_composite(picture, marks).convert("RGB").save(out, "JPEG", quality=JPEG_QUALITY)
    return out.getvalue()


def marked_pages(data: bytes, quotes: list[tuple[int, str]]) -> dict[int, bytes]:
    """{page number: JPEG} for (page number, words) pairs, page numbers from 1.
    Pages where the words can't be found (scanned ones, for example) are left out."""
    import pypdfium2

    by_page: dict[int, list[str]] = {}
    for number, words in quotes:
        by_page.setdefault(number, []).append(words)
    pictures = {}
    with ocr._LOCK:  # PDFium works for one visitor at a time
        document = pypdfium2.PdfDocument(data)
        try:
            for number in sorted(by_page)[:MAX_PAGES]:
                if not 1 <= number <= len(document):
                    continue
                page = document[number - 1]
                try:
                    picture = _marked_page(page, by_page[number])
                finally:
                    page.close()
                if picture:
                    pictures[number] = picture
        finally:
            document.close()
    return pictures
