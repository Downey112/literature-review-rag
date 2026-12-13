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
