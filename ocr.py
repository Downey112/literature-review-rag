"""Optional OCR for scanned PDFs (rapidocr + pypdfium2, imported lazily).

OCR is slow on a shared CPU (several seconds per page), so long PDFs are
sampled: the first and last pages, where the abstract, method summary,
limitations and future work usually are.
"""

from functools import lru_cache

OCR_MAX_PAGES = 12
OCR_DPI = 150


def ocr_available() -> bool:
    """True if the OCR and PDF-rendering packages import."""
    try:
        import onnxruntime  # noqa: F401
        import pypdfium2  # noqa: F401
        import rapidocr  # noqa: F401
    except (ImportError, OSError):
        return False
    return True


def pages_to_ocr(page_count: int, max_pages: int = OCR_MAX_PAGES) -> list[int]:
    """0-based pages to read: all of a short PDF, else the first and last ones."""
    if page_count <= 0 or max_pages <= 0:
        return []
    if page_count <= max_pages:
        return list(range(page_count))
    first_count = max_pages // 2
    last_count = max_pages - first_count
    return sorted(set(range(first_count)) | set(range(page_count - last_count, page_count)))


@lru_cache(maxsize=1)
def _engine():
    """One RapidOCR engine per process (its models take seconds to load)."""
    import logging

    from rapidocr import RapidOCR

    logging.getLogger("RapidOCR").setLevel(logging.WARNING)
    try:
        return RapidOCR(params={"Global.log_level": "error"})
    except TypeError:
        return RapidOCR()


def ocr_pdf(data: bytes, pages: list[int], dpi: int = OCR_DPI, progress=None) -> list[tuple[int, str]]:
    """[(0-based page, text)] for the given pages that have any text."""
    import numpy as np
    import pypdfium2

    document = pypdfium2.PdfDocument(data)
    engine = _engine()
    selected = sorted({p for p in pages if 0 <= p < len(document)})
    output = []
    try:
        for done, page_index in enumerate(selected, start=1):
            image = document[page_index].render(scale=dpi / 72).to_pil().convert("RGB")
            array = np.asarray(image)
            try:
                result = engine(array, use_cls=False)
            except TypeError:
                result = engine(array)
            text = "\n".join(part for part in (getattr(result, "txts", None) or ()) if part)
            if text.strip():
                output.append((page_index, text))
            if progress is not None:
                progress(done, len(selected))
    finally:
        document.close()
    return output
