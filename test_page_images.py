"""Tests for the page pictures with marked quotes (page_images.py)."""

import io

from PIL import Image

from conftest import Paper, make_pdf
from page_images import WIDTH, marked_pages

LINES = ["Sleep and exam scores", "We surveyed 120 students in two public", "universities. The rest is filler text."]
PDF = make_pdf(LINES, ["Another page without anything of interest."])


def yellow_box(jpeg):
    """(left, top, right, bottom) of the marked area, or None."""
    picture = Image.open(io.BytesIO(jpeg)).convert("RGB")
    assert picture.width == WIDTH
    spots = [
        (x, y) for y in range(0, picture.height, 2) for x in range(0, picture.width, 2)
        if (lambda r, g, b: r > 200 and g > 180 and b < 190)(*picture.getpixel((x, y)))
    ]
    xs, ys = zip(*spots) if spots else ((), ())
    return (min(xs), min(ys), max(xs), max(ys)) if spots else None


def test_the_quote_is_marked_where_it_stands_over_two_lines():
    pictures = marked_pages(PDF, [(1, "surveyed 120 students in two public universities")])
    assert list(pictures) == [1]
    left, top, right, bottom = yellow_box(pictures[1])
    # Text starts 50 pt from the left and 62 pt from the top, 14 pt a line.
    scale = WIDTH / 595
    assert 45 * scale <= left <= 55 * scale and right < 300 * scale
    assert 60 * scale <= top and bottom <= 96 * scale  # lines 2 and 3, not line 1
    assert len(pictures[1]) < 200_000


def test_pages_without_the_words_are_left_out():
    assert marked_pages(PDF, [(2, "surveyed 120 students in two public universities"), (9, "x y z")]) == {}


def test_a_page_of_a_kilometre_is_not_drawn():
    endless = PDF.replace(b"[0 0 595 842]", b"[0 0 595 9999]")
    assert marked_pages(endless, [(1, "surveyed 120 students in two public universities")]) == {}


def test_the_app_shows_the_page(app):
    sleep = Paper("Sleep and exam scores")
    app.papers(sleep).run().upload(sleep)
    assert set(app.state.page_images[sleep.file_name]) == {1, 2}
    app.click("See it on page 2")
    assert "PDF page 2" in app.text("caption")


def test_a_pdf_that_can_not_be_drawn_is_still_added(app, monkeypatch):
    import page_images

    def broken(data, quotes):
        raise RuntimeError("broken")

    sleep = Paper("Sleep and exam scores")
    app.papers(sleep).run()
    monkeypatch.setattr(page_images, "marked_pages", broken)
    monkeypatch.setattr("importlib.reload", lambda module: module)
    app.upload(sleep)
    assert app.titles == [sleep.title] and app.state.page_images[sleep.file_name] == {}
