"""
source_text.py
--------------
Finds a quote in the text of a PDF page, and the whole sentence around it.

The AI often quotes half a sentence. The whole one matters twice: it is what a
statement is checked against ("aspirin reduces mortality" may go on with "remains
untested"), and it is what the app shows, in quotation marks, when it can't prove
the AI's wording. Showing the paper's own sentence can't be a mistake; deleting a
true finding is one. Half a sentence is never shown.
"""

import re

MAX_SHOWN_WORDS = 90

# The end of a sentence, perhaps with a footnote number ("set.8 BERT and") or a
# reference ("shown. [12] The").
_STOP = re.compile(
    r"[.!?][\"'”’)\]]{0,3}(?:(?<=[a-z)]\.)\d{1,2}|\s?\[\d[\d, –-]{0,30}\])?"
    r"\s+(?=[\"'“‘(\[•]?[A-Z0-9])"
)
# A full stop after these doesn't end a sentence.
_SHORT_FORM = re.compile(
    r"(?:\b(?:et al|e\.g|i\.e|etc|vs|cf|ca|approx|resp|figs?|eqs?|secs?|tabs?|refs?|no|nos|"
    r"pp?|vol|dr|prof|mr|mrs|ms|st)|\b[A-Z])\.$",
    re.I,
)
# "Table A1." at the start of a line or sentence belongs to the caption after it.
_CAPTION_LABEL = re.compile(r"(?:^|[.\n]\s*)(?:table|figure|fig\.?)\s+[A-Z]?\d{0,2}[a-z]?\.$", re.I)
# Only lines that can't be anything else: "We found no evidence that" is short and
# stands above a capital letter too.
_HEADING = re.compile(
    r"\s*(?:\d{1,2}(?:\.\d{1,2}){0,3}\.?\s+[A-Z][^.!?;,]{0,60}|"
    r"(?:abstract|introduction|background|related work|(?:materials and )?methods?|methodology|"
    r"results?(?: and discussion)?|findings|discussion|conclusions?|limitations?|future work))\s*",
    re.I,
)
# Captions and small print say nothing about the study.
_NOT_A_FINDING = re.compile(
    r"(?:appendix|table|figure|fig\.|supplementary|keywords?|copyright|©|https?:|doi\b|"
    r"received|accepted|published|correspondence)\b",
    re.I,
)
_DASHES = str.maketrans({c: "-" for c in "‐‑‒–—−"})


def _marks(text: str) -> tuple[str, list[int]]:
    """Letters, digits and the signs that belong to a number, in lower case, with
    the place of each. PDFs and AIs disagree about spaces, line breaks and
    quotation marks, but 1.5 is not 15, and -5 is not 5."""
    kept, places = [], []
    for place, char in enumerate(text):
        if not char.isalnum():
            char = char.translate(_DASHES)
            # A dot, comma or minus only counts in front of a digit.
            if char not in "<>=≤≥±%" and not (
                char in ".,-" and text[place + 1 : place + 2].isdigit()
            ):
                continue
        for c in char.lower():
            kept.append(c)
            places.append(place)
    return "".join(kept), places


def span_of(text: str, quote: str) -> tuple[int, int] | None:
    """(start, end) of the quote in the text, or None if it isn't there."""
    flat, places = _marks(text)
    wanted, _ = _marks(quote)
    at = flat.find(wanted) if wanted else -1
    if at < 0:
        return None
    return places[at], places[at + len(wanted) - 1] + 1


def _stops(text: str) -> list[int]:
    """Where each new sentence begins."""
    return [
        m.end()
        for m in _STOP.finditer(text)
        if not _SHORT_FORM.search(text[max(0, m.start() - 12) : m.start() + 1])
        and not _CAPTION_LABEL.search(text[max(0, m.start() - 24) : m.start() + 1])
    ]


def clean(text: str) -> str:
    """One line, with words that were split at the end of a line put together."""
    text = re.sub(r"(?<=[a-z])[-\u00ad\ufffe][ \t\r]*\n[ \t\r]*(?=[a-z])", "", text)
    return " ".join(text.replace("\u00ad", "").split())


def _passage(text: str, start: int, end: int) -> str:
    """text[start:end] as one clean line, without a heading on the lines above it:
    '4.3 SWAG\\nThe dataset contains' -> 'The dataset contains'."""
    before = text[:start]
    if before.strip() and "\n" not in before[len(before.rstrip()) :]:
        return clean(text[start:end])  # it begins in the middle of a line
    lines = text[start:end].split("\n")
    first = 0
    while first < len(lines) - 1 and _HEADING.fullmatch(lines[first]):
        first += 1
    return clean("\n".join(lines[first:]))


def _bounds(text: str, start: int, end: int) -> tuple[int, int, list[int]]:
    """Grow start..end to whole sentences: (first, last, all sentence starts)."""
    begins = _stops(text)
    first = max((b for b in begins if b <= start), default=0)
    last = min((b for b in begins if b >= end), default=len(text))
    return first, last, begins


def _ends_well(text: str) -> bool:
    return bool(re.search(r"[.!?][\"'”’)\]]{0,3}(?:\d{1,2}|\s?\[\d[\d, –-]{0,30}\])?\s*$", text))


def page_around(page_texts: list[tuple[int, str]], page: int, quote: str) -> str:
    """The text of the page the quote is on, joined with its neighbour when the
    sentence clearly runs on there (the next page goes on in lower case)."""
    pages = dict(page_texts)
    text, after, before = pages.get(page, ""), pages.get(page + 1, ""), pages.get(page - 1, "")
    span = span_of(text, quote)
    if span is None:
        return f"{text}\n{after}"  # the quote itself runs over the page break
    first, last, _ = _bounds(text, *span)
    if last == len(text) and not _ends_well(text) and after.lstrip()[:1].islower():
        text = f"{text}\n{after}"
    if first == 0 and text.lstrip()[:1].islower() and before:
        text = f"{before}\n{text}"
    return text


def sentence_around(text: str, quote: str) -> tuple[str, str] | None:
    """(the whole sentence or sentences holding the quote, the one before it)."""
    span = span_of(text, quote)
    if span is None:
        return None
    first, last, begins = _bounds(text, *span)
    before = max((b for b in begins if b < first), default=0)
    return _passage(text, first, last), _passage(text, before, first) if first else ""


def whole_sentences(text: str, chunk: str) -> str:
    """A passage cut at whole sentences: search passages begin and end anywhere,
    and "aspirin reduced mortality" may have lost its "we found no evidence that".
    text is the page the passage comes from ("" if it isn't known)."""
    span = span_of(text, chunk) if text else None
    if span is None:
        begins = _stops(chunk)
        return chunk[begins[0] :] if begins else ""
    first, last, _ = _bounds(text, *span)
    if first == 0 and text.lstrip()[:1].islower():
        first = next(iter(_stops(text[:last])), last)  # goes on from the page before
    return text[first:last]


def own_words(text: str, quote: str) -> str | None:
    """The paper's own complete sentence around a quote, ready to show in quotation
    marks. None if it isn't there, isn't complete or isn't readable."""
    around = sentence_around(text, quote)
    if around is None:
        return None
    sentence = around[0].strip(" •")
    letters = sum(c.isalpha() or c.isspace() for c in sentence)
    if (
        not 5 <= len(sentence.split()) <= MAX_SHOWN_WORDS
        or letters / len(sentence) < 0.75  # a table row or a formula
        or not _ends_well(sentence)
        or sentence[0].islower()
        or _NOT_A_FINDING.match(sentence)
    ):
        return None
    return sentence
