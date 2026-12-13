"""Optional OCR for scanned PDFs (rapidocr + pypdfium2, imported lazily).

OCR is slow on a shared CPU (several seconds per page), so long PDFs are
sampled: the first and last pages, where the abstract, method summary,
limitations and future work usually are.

PDFium is not thread-safe and every Streamlit session runs in its own
thread, so all OCR runs one at a time behind a process-wide lock. The app
reloads this module on every run; the lock and the engine live in the
module's globals, which importlib.reload keeps, so they survive reloads.
"""

import importlib.util
import math
import threading

OCR_MAX_PAGES = 12
OCR_DPI = 150
MAX_PAGE_PIXELS = 12_000_000  # about A4 at 300 dpi; bigger pages are scaled down

_LOCK = globals().get("_LOCK") or threading.Lock()
_ENGINE = globals().get("_ENGINE")


def ocr_available() -> bool:
    """True if the OCR and PDF-rendering packages are installed (no import)."""
    return all(
        importlib.util.find_spec(name) is not None
        for name in ("rapidocr", "onnxruntime", "pypdfium2")
    )


def pages_to_ocr(page_count: int, max_pages: int = OCR_MAX_PAGES) -> list[int]:
    """0-based pages to read: all of a short PDF, else the first and last ones."""
    if page_count <= 0 or max_pages <= 0:
        return []
    if page_count <= max_pages:
        return list(range(page_count))
    first_count = max_pages // 2
    last_count = max_pages - first_count
    return sorted(set(range(first_count)) | set(range(page_count - last_count, page_count)))


def _engine():
    """One RapidOCR engine per process (its models take seconds to load).

    Call with _LOCK held.
    """
    global _ENGINE
    if _ENGINE is None:
        import logging

        from rapidocr import RapidOCR

        logging.getLogger("RapidOCR").setLevel(logging.WARNING)
        try:
            _ENGINE = RapidOCR(params={"Global.log_level": "error"})
        except TypeError:
            _ENGINE = RapidOCR()
    return _ENGINE


def _render_scale(width_pt: float, height_pt: float, dpi: int) -> float:
    """dpi/72, reduced so one rendered page stays under MAX_PAGE_PIXELS."""
    scale = dpi / 72
    pixels = width_pt * height_pt * scale * scale
    if pixels > MAX_PAGE_PIXELS:
        scale *= math.sqrt(MAX_PAGE_PIXELS / pixels)
    return scale


def ocr_pdf(data: bytes, pages: list[int], dpi: int = OCR_DPI, progress=None) -> list[tuple[int, str]]:
    """[(0-based page, text)] for the given pages that have any text."""
    import numpy as np
    import pypdfium2

    output = []
    with _LOCK:
        engine = _engine()
        document = pypdfium2.PdfDocument(data)
        try:
            selected = sorted({p for p in pages if 0 <= p < len(document)})
            for done, page_index in enumerate(selected, start=1):
                page = document[page_index]
                try:
                    width, height = page.get_size()
                    bitmap = page.render(scale=_render_scale(width, height, dpi))
                    try:
                        array = np.asarray(bitmap.to_pil().convert("RGB"))
                    finally:
                        bitmap.close()
                finally:
                    page.close()
                try:
                    result = engine(array, use_cls=False)
                except TypeError:
                    result = engine(array)
                del array
                text = "\n".join(part for part in (getattr(result, "txts", None) or ()) if part)
                if text.strip():
                    output.append((page_index, text))
                if progress is not None:
                    progress(done, len(selected))
        finally:
            document.close()
    return output
