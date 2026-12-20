"""Small checks for literature-matrix values (no Streamlit, unit tested)."""

import math
import re

INFERRED_MARKER = "[Inferred]"

_PAGE_CITATION = re.compile(r"\(\s*pp?\.\s*\d+(?:\s*[-–]\s*\d+)?\s*\)", re.IGNORECASE)
_METRIC = re.compile(
    r"\b(?:accuracy|auc|f1|f[- ]score|precision|recall|sensitivity|"
    r"specificity|r(?:²|2))\b",
    re.IGNORECASE,
)
_NUMBER = re.compile(r"(?<![\w.])(?:\d+(?:\.\d+)?|\.\d+)\s*%?")
_P_VALUE = re.compile(
    r"\bp\s*(?:[<=>]\s*|[- ]?value(?:\s*(?:of|=))?\s*)\d+(?:\.\d+)?",
    re.IGNORECASE,
)
_NO_RESULTS = re.compile(r"no quantitative|not reported|no experimental results", re.IGNORECASE)


def _is_missing(value) -> bool:
    if value is None:
        return True
    try:
        return bool(math.isnan(value))
    except (TypeError, ValueError):
        return False


def has_inference(text) -> bool:
    """True if the cell holds the app's own reading ("[Inferred]")."""
    if _is_missing(text):
        return False
    return INFERRED_MARKER in str(text)


def _metric_near(text: str, start: int, end: int, distance: int) -> bool:
    left = max(0, start - distance)
    right = min(len(text), end + distance)
    return _METRIC.search(text[left:right]) is not None


def result_flags(results) -> list[str]:
    """Plain-English reasons a Results cell needs checking (max 2)."""
    if _is_missing(results):
        return []
    text = str(results).strip()
    if not text or text.lower().startswith("unknown"):
        return []

    scan_text = _PAGE_CITATION.sub("", text)
    flags = []
    no_results = _NO_RESULTS.search(scan_text) is not None
    if no_results:
        flags.append("The paper reports no measurable results.")

    metric_text = _P_VALUE.sub("", scan_text)
    candidates = []
    for match in _NUMBER.finditer(metric_text):
        raw = match.group(0).strip()
        number = float(raw.replace("%", "").strip())
        if "%" in raw:
            if number >= 98 and _metric_near(metric_text, match.start(), match.end(), 60):
                candidates.append((number, raw))
        elif 0.98 <= number <= 1.0 and _metric_near(metric_text, match.start(), match.end(), 40):
            candidates.append((number * 100, raw))
    if candidates:
        _, highest = max(candidates, key=lambda item: item[0])
        flags.append(
            f"Very high score ({highest}): check for data leakage, "
            "overfitting or testing on training data."
        )

    if not no_results and not re.search(r"\d", scan_text) and len(scan_text) > 40:
        flags.append("No numbers reported: check whether the paper gives measurable results.")

    return list(dict.fromkeys(flags))[:2]
