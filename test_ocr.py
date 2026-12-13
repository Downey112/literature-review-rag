import io

import pytest

from ocr import ocr_available, ocr_pdf, pages_to_ocr


def test_pages_to_ocr_short_document():
    assert pages_to_ocr(5) == [0, 1, 2, 3, 4]


def test_pages_to_ocr_samples_both_ends():
    assert pages_to_ocr(30) == list(range(6)) + list(range(24, 30))
    assert pages_to_ocr(0) == []


def test_ocr_reads_image_pdf():
    pytest.importorskip("rapidocr")
    pytest.importorskip("onnxruntime")
    pytest.importorskip("pypdfium2")
    from PIL import Image, ImageDraw, ImageFont

    image = Image.new("RGB", (1100, 220), "white")
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.load_default(size=48)
    except TypeError:
        font = ImageFont.load_default()
    draw.text((30, 60), "Customer churn prediction", fill="black", font=font)
    pdf = io.BytesIO()
    image.save(pdf, format="PDF", resolution=72)

    assert ocr_available()
    result = ocr_pdf(pdf.getvalue(), [0, 5])  # page 5 does not exist: ignored
    assert len(result) == 1 and result[0][0] == 0
    assert "churn" in result[0][1].lower()


def test_huge_page_is_scaled_down():
    from ocr import MAX_PAGE_PIXELS, _render_scale
    scale = _render_scale(14400, 14400, 150)  # a 200-inch page
    assert (14400 * scale) ** 2 <= MAX_PAGE_PIXELS * 1.001
    assert _render_scale(595, 842, 150) == 150 / 72  # A4 untouched


def test_reload_keeps_lock_and_engine():
    import importlib
    import ocr
    lock = ocr._LOCK
    ocr._ENGINE = sentinel = object()
    importlib.reload(ocr)
    assert ocr._LOCK is lock and ocr._ENGINE is sentinel
    ocr._ENGINE = None
