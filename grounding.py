"""Deterministic checks that every statement shown comes from the papers.

The LLM must back each matrix statement with a verbatim quote; this module
finds that quote in the PDF text (the page it is really on wins over the
page the LLM claims), checks the statement's numbers and words against it,
and drops anything it cannot prove. The same check drops chat, outline and
comparison sentences that the passages they cite don't support.

Code, not another LLM, makes these decisions. No Streamlit, unit tested.
"""

import re
import unicodedata

from rapidfuzz import fuzz

SUMMARY_FIELDS = ("Methodology", "Results", "Limitations", "Research Gap")
NOT_STATED = "Not stated by the authors."
NOT_FOUND = "unknown (not found in the paper)"
NOT_VERIFIED = "unknown (the app could not verify this in the paper)"
NO_ANSWER = "The uploaded papers don't clearly answer this."
METADATA_FIELDS = ("Title", "Authors", "Year", "Journal", "Volume", "Issue", "Pages", "DOI")
MAX_CLAIMS = 5

_WORD = re.compile(r"[^\W_]+(?:['-][^\W_]+)*", re.UNICODE)
_NUMBER = re.compile(r"(?<![\w.])-?(?:\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?|\.\d+)")
_NEGATIONS = {
    "not", "no", "never", "without", "none", "neither", "nor", "cannot",
    "can't", "didn't", "doesn't", "don't", "isn't", "wasn't", "weren't",
    "won't", "aren't", "hasn't", "haven't", "couldn't", "wouldn't",
    "shouldn't", "unable", "fail", "fails", "failed", "lack", "lacks",
    "lacked", "insignificant", "non-significant", "nonsignificant",
}
_MATH = re.compile(r"\$\$.*?\$\$|\$[^$\n]+\$|\\[A-Za-z]+")
_READABLE_CITE = re.compile(r"\[(?:No\.\s*\d+[^\]]*|[^\[\]\n]+?\.(?:pdf|txt|docx?)[^\]]*)\]", re.I)
_ANCHOR = re.compile(r"\b(?:vol|volume|issue|no|pp|pages?|article|issn)\b")
_PAGE_CITE = re.compile(r"\(\s*pp?\.?\s*\d+(?:\s*[-–—]\s*\d+|\s*,\s*\d+)*\s*\)", re.I)
_BRACKET_CITE = re.compile(r"\[(?:[ES]\d+(?:\s*,\s*[ES]\d+)*|No\.\s*\d+[^\]]*)\]", re.I)
_PAPER_NO = re.compile(r"\bNo\.\s*\d+\b")
_LABEL = re.compile(r"\b([ES]\d+)\b")
_LABEL_GROUP = re.compile(r"\[[ES]\d+(?:\s*,\s*[ES]\d+)*\]")
_DOUBLE_QUOTE = re.compile(r'"([^"]+)"|“([^”]+)”')
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
_STOPWORDS = {
    "about", "after", "again", "against", "also", "among", "because", "been",
    "before", "being", "between", "both", "could", "does", "during", "each",
    "from", "have", "here", "into", "might", "more", "most", "other", "over",
    "same", "should", "some", "such", "than", "that", "their", "them", "then",
    "there", "these", "they", "this", "those", "through", "under", "until",
    "were", "what", "when", "where", "which", "while", "will", "with", "would",
    "your", "paper", "papers", "study", "studies", "authors", "author",
}


def normalise(text: str) -> str:
    """Text for MATCHING only (never shown): typography and spacing unified."""
    text = unicodedata.normalize("NFKC", str(text)).replace("­", "")
    text = re.sub(r"(?<=\w)-\s*\n\s*(?=\w)", "", text)  # predic-\ntion
    text = text.translate(str.maketrans({
        "‘": "'", "’": "'", "‚": "'", "‛": "'",
        "“": '"', "”": '"', "„": '"', "‟": '"',
        "‐": "-", "‑": "-", "‒": "-", "–": "-", "—": "-", "−": "-",
    }))
    return re.sub(r"\s+", " ", text.casefold()).strip()


def _word_count(text: str) -> int:
    return len(_WORD.findall(text))


def find_quote(quote: str, page_texts: list[tuple[int, str]], hint_page: int | None = None) -> int | None:
    """1-based page where the quote really is, or None if it isn't in the paper."""
    quote_norm = normalise(quote)
    if _word_count(quote_norm) < 6:
        return None
    pages = [(page, normalise(text)) for page, text in page_texts]
    by_page = dict(pages)

    if hint_page in by_page and quote_norm in by_page[hint_page]:
        return hint_page
    for page, text in pages:
        if quote_norm in text:
            return page
    for (page, left), (_, right) in zip(pages, pages[1:]):
        if quote_norm in f"{left[-2000:]} {right[:2000]}":
            return page
    if _word_count(quote_norm) >= 8:
        for page, text in pages:
            match = fuzz.partial_ratio_alignment(quote_norm, text)
            if match is None or match.score < 92:
                continue
            # A near match may hide a changed number or a dropped "not":
            # the matched span must have the quote's numbers and negation.
            span = text[max(0, match.dest_start - 3):match.dest_end + 3]
            if numbers_in(quote_norm) <= numbers_in(span) and has_negation(quote_norm) == has_negation(span):
                return page
    return None


def _canon_number(token: str) -> str:
    token = token.replace(",", "")
    sign = "-" if token.startswith("-") else ""
    token = token.lstrip("-")
    if "." in token:
        whole, frac = token.split(".", 1)
        token = (whole.lstrip("0") or "") + "." + frac  # 0.8 == .8
    else:
        token = token.lstrip("0") or "0"
    return sign + token


def numbers_list(text: str) -> list[str]:
    """Numbers in order ('0.84' -> '.84', '1,234' -> '1234', '-0.5' -> '-.5'),
    ignoring page cites, citation labels and paper numbers."""
    text = normalise(str(text))
    text = _PAGE_CITE.sub(" ", text)
    text = _PAPER_NO.sub(" ", _BRACKET_CITE.sub(" ", text.replace("no.", "No.")))
    return [_canon_number(m.group(0)) for m in _NUMBER.finditer(text)]


def numbers_in(text: str) -> set[str]:
    return set(numbers_list(text))


def _is_subsequence(small: list, big: list) -> bool:
    it = iter(big)
    return all(item in it for item in small)


def has_negation(text: str) -> bool:
    text = re.sub(r"\bno\.\s*\d+", " ", normalise(text))  # "No. 2" is a paper number
    return bool(set(_WORD.findall(text)) & _NEGATIONS) or "n't" in text


def content_words(text: str) -> set[str]:
    words = set()
    for match in _WORD.finditer(normalise(_MATH.sub(" ", str(text)))):
        word = match.group(0)
        if len(word) < 4 or word in _STOPWORDS:
            continue
        if word.endswith("s") and len(word) > 4:
            word = word[:-1]
        words.add(word)
    return words


def supported(statement: str, sources: list[str], min_overlap: float = 0.6) -> bool:
    """True only if the sources contain the statement's numbers, quoted
    phrases and most of its content words."""
    source_text = " ".join(str(s) for s in sources)
    if not numbers_in(statement) <= numbers_in(source_text):
        return False
    source_norm = normalise(source_text)
    for match in _DOUBLE_QUOTE.finditer(statement):
        phrase = next(g for g in match.groups() if g is not None)
        if normalise(phrase) not in source_norm:
            return False
    words = content_words(_BRACKET_CITE.sub(" ", _PAGE_CITE.sub(" ", statement)))
    if not words:
        return True  # only numbers, already found in the sources
    if len(words & content_words(source_text)) / len(words) < min_overlap:
        return False
    # "did not reduce" must not become "reduced": the closest source
    # sentence must agree on negation.
    best = _closest_sentence(words, source_text)
    return best is None or has_negation(statement) == has_negation(best)


def _closest_sentence(words: set, source_text: str) -> str | None:
    best, best_score = None, 0
    for sentence in _split_sentences(re.sub(r"\s+", " ", source_text)):
        score = len(words & content_words(sentence))
        if score > best_score:
            best, best_score = sentence, score
    return best


def _as_text(value, default: str = "unknown") -> str:
    text = "" if value is None else str(value).strip()
    return text or default


def _whole_word_in(value: str, text_norm: str) -> bool:
    return bool(re.search(rf"(?<!\w){re.escape(normalise(value))}(?!\w)", text_norm))


def _split_names(authors: str) -> list[str]:
    names = []
    for chunk in re.split(r"\s*;\s*|\s+and\s+|\s*&\s*", authors):
        parts = [p.strip() for p in chunk.split(",") if p.strip()]
        i = 0
        while i < len(parts):
            # "Kingma, D. P." keeps its initials.
            if i + 1 < len(parts) and re.fullmatch(r"(?:[A-Z]\.?[\s-]*)+", parts[i + 1]):
                names.append(f"{parts[i]}, {parts[i + 1]}")
                i += 2
            else:
                names.append(parts[i])
                i += 1
    return names


_HONORIFICS = {"dr", "prof", "assoc", "ir", "ts", "mr", "ms", "mrs", "sir"}


def _keep_authors(authors: str, text_norm: str) -> str:
    """Keep a name only if every full word of it (not initials or titles)
    is printed in the paper, so 'Mallory Smith' can't ride on 'Ada Smith'."""
    kept = []
    for name in _split_names(authors):
        words = [
            w for w in _WORD.findall(normalise(name))
            if len(w) > 1 and w.strip(".") not in _HONORIFICS
        ]
        if words and all(_whole_word_in(w, text_norm) for w in words):
            kept.append(name)
    return ", ".join(dict.fromkeys(kept)) if kept else "unknown"


_VOL_ISSUE = re.compile(r"\b\d{1,4}\s*\(\s*\d{1,4}\s*\)")


def _citation_lines(lines: list[str], journal: str) -> list[str]:
    """Header lines that carry citation details: they name 'Vol.', 'Issue',
    'pp.', the journal, or a '12(2)' volume(issue); plus the line under a
    'Page Number :' style label. Prose such as '500 managers' doesn't count."""
    picked = []
    for index, line in enumerate(lines):
        if _ANCHOR.search(line) or _VOL_ISSUE.search(line) or (journal and journal in line):
            picked.append(line)
            if line.rstrip().endswith(":") and index + 1 < len(lines):
                picked.append(lines[index + 1])
    return picked


def _on_citation_line(value: str, lines: list[str], journal: str) -> bool:
    pattern = rf"(?<![\w.]){re.escape(normalise(value))}(?![\w])"
    return any(re.search(pattern, line) for line in _citation_lines(lines, journal))


def _metadata(raw: dict, page_texts: list[tuple[int, str]]) -> dict:
    head = normalise(" ".join(t for _, t in page_texts[:2]))
    whole = normalise(" ".join(t for _, t in page_texts))
    out = {}
    title = _as_text(raw.get("Title"))
    out["Title"] = title if title != "unknown" and head and fuzz.partial_ratio(normalise(title), head) >= 90 else "unknown"
    authors = _as_text(raw.get("Authors"))
    out["Authors"] = _keep_authors(authors, head) if authors != "unknown" else "unknown"
    year = _as_text(raw.get("Year"))
    # The header, not the reference list, gives the paper's own year.
    out["Year"] = year if year != "unknown" and _whole_word_in(year, head) else "unknown"
    journal = _as_text(raw.get("Journal"))
    out["Journal"] = journal if journal != "unknown" and head and fuzz.partial_ratio(normalise(journal), head) >= 90 else "unknown"
    lines = [
        normalise(line)
        for _, text in page_texts[:2]
        for line in str(text).splitlines()
        if line.strip()
    ]
    journal_norm = normalise(journal) if out["Journal"] != "unknown" else ""
    for field in ("Volume", "Issue"):
        value = _as_text(raw.get(field), "")
        out[field] = value if value and _on_citation_line(value, lines, journal_norm) else ""
    pages = _as_text(raw.get("Pages"), "")
    page_numbers = re.findall(r"\d+", pages)
    out["Pages"] = pages if page_numbers and all(
        _on_citation_line(n, lines, journal_norm) for n in page_numbers
    ) else ""
    doi = _as_text(raw.get("DOI"), "")
    doi_chars = normalise(doi).replace(" ", "")
    # Spaces/line breaks may split a printed DOI; a longer DOI must not match.
    doi_ok = bool(doi_chars) and re.search(
        r"\s?".join(re.escape(c) for c in doi_chars) + r"(?![\w/-]|\.\w)", whole
    )
    out["DOI"] = doi if doi_ok else ""
    return out


def verify_extraction(raw: dict, page_texts: list[tuple[int, str]], trusted: dict | None = None) -> tuple[dict, dict, dict]:
    """-> (fields, evidence {field: [claim, quote, page]}, removed {field: n}).

    A summary claim survives only if its quote is in the paper and the claim
    matches the quote's numbers and words. Cells get the verified page.
    """
    raw = raw if isinstance(raw, dict) else {}
    fields = _metadata(raw, page_texts)
    evidence, removed = {}, {}
    for field in SUMMARY_FIELDS:
        value = raw.get(field)
        items = value if isinstance(value, list) else ([value] if isinstance(value, (str, dict)) and value else [])
        kept, dropped, seen = [], 0, set()
        for item in items:
            if len(kept) >= MAX_CLAIMS:
                break  # over the cap: not shown, but not "unproven" either
            if not isinstance(item, dict):
                dropped += 1
                continue
            claim, quote, page = item.get("claim"), item.get("quote"), item.get("page")
            if not isinstance(claim, str) or not isinstance(quote, str) or not claim.strip():
                dropped += 1
                continue
            hint = page if type(page) is int and page > 0 else None
            found = find_quote(quote, page_texts, hint)
            if (
                found is None
                or not supported(claim, [quote], min_overlap=0.5)
                # numbers in the same order as the quote: no swapped values
                or not _is_subsequence(numbers_list(claim), numbers_list(quote))
                or has_negation(claim) != has_negation(quote)
            ):
                dropped += 1
                continue
            key = normalise(claim)
            if key in seen:
                continue
            seen.add(key)
            kept.append({"claim": claim.strip(), "quote": quote.strip(), "page": found})
        evidence[field] = kept
        if dropped:
            removed[field] = dropped
        if kept:
            parts = []
            for entry in kept:
                claim = entry["claim"].rstrip()
                stop = claim[-1] if claim[-1] in ".!?" else "."
                claim = claim[:-1] if claim[-1] in ".!?" else claim
                parts.append(f"{claim} (p. {entry['page']}){stop}")
            fields[field] = " ".join(parts)
        elif dropped:
            # Something was claimed but couldn't be proven: don't say the
            # authors are silent.
            fields[field] = NOT_VERIFIED
        else:
            fields[field] = NOT_FOUND if field in ("Methodology", "Results") else NOT_STATED
    for field, value in (trusted or {}).items():
        if field in METADATA_FIELDS and value is not None and str(value).strip():
            fields[field] = str(value).strip()
    return fields, evidence, removed


def _split_sentences(line: str) -> list[str]:
    protected = re.sub(
        r"\b(?:et al|e\.g|i\.e|pp|p|No|vs|Fig|Eq)\.",
        lambda m: m.group(0)[:-1] + "\x00",
        line,
        flags=re.I,
    )
    protected = re.sub(r"(?<=\d)\.(?=\d)", "\x00", protected)
    return [p.replace("\x00", ".").strip() for p in _SENTENCE_END.split(protected) if p.strip()]


_TRAILING_LABELS = re.compile(
    r"([.!?])[ \t]+((?:\[[ES]\d+(?:\s*,\s*[ES]\d+)*\][ \t]*)+)(?=$|[ \t]+[A-Z*\-])"
)


def _labels_before_stop(line: str) -> str:
    """'... sentence. [E1]' -> '... sentence [E1].' so the cite stays with it."""
    return _TRAILING_LABELS.sub(lambda m: " " + m.group(2).strip() + m.group(1), line)


def _statement_ok(statement: str, label_texts: dict) -> bool:
    labels = []
    for group in _LABEL_GROUP.findall(statement):
        labels.extend(_LABEL.findall(group))
    known = [label for label in dict.fromkeys(labels) if label in label_texts]
    if not known:
        return False
    plain = _LABEL_GROUP.sub(" ", statement)
    return supported(plain, [label_texts[label] for label in known])


def _needs_check(sentence: str) -> bool:
    """Anything with two content words or a number must be proven; only
    fillers such as 'In short:' pass unchecked."""
    plain = _LABEL_GROUP.sub(" ", sentence)
    return len(content_words(plain)) >= 2 or bool(numbers_in(plain))


def _structure_ok(line: str, all_numbers: set) -> bool:
    """Headings, bold labels and maths are kept, but may not carry a number
    that none of the cited material has."""
    return numbers_in(_LABEL_GROUP.sub(" ", line)) <= all_numbers


def verify_answer(answer: str, label_texts: dict[str, str], paper_count: int) -> tuple[str, int]:
    """Drop sentences (and table rows) the cited labels don't support.

    Works on raw [E1]/[S2] labels, before citations.resolve_citations.
    -> (clean answer, removed count); NO_ANSWER if no checked sentence survives.
    """
    del paper_count  # labels are checked against label_texts
    output, removed, survived = [], 0, False
    heading_indices = []
    table_header_seen = False
    all_numbers = numbers_in(" ".join(label_texts.values()))
    # Readable cites like [No. 2, p. 999] come only from the app, never the LLM.
    answer = _READABLE_CITE.sub("", answer)
    for line in answer.splitlines():
        line = _labels_before_stop(line)
        stripped = line.strip()
        if not stripped:
            table_header_seen = False
            output.append(line)
            continue
        if stripped.startswith("#"):
            if _structure_ok(stripped, all_numbers):
                heading_indices.append(len(output))
                output.append(line)
            else:
                removed += 1
            continue
        if stripped.startswith("|"):
            if re.fullmatch(r"\|?[\s:|-]+\|?", stripped) or not table_header_seen:
                table_header_seen = True  # header row or separator
                if _structure_ok(stripped, all_numbers):
                    output.append(line)
                else:
                    removed += 1
            elif _statement_ok(stripped, label_texts):
                output.append(line)
                survived = True
            else:
                removed += 1
            continue
        table_header_seen = False
        if "$$" in stripped or re.fullmatch(r"\*\*[^*\n.!?]+\*\*:?", stripped):
            if _structure_ok(stripped, all_numbers):
                output.append(line)
            else:
                removed += 1
            continue
        bullet = re.match(r"^(\s*(?:[-*+]\s+|\d+\.\s+))", line)
        prefix = bullet.group(1) if bullet else ""
        kept = []
        for sentence in _split_sentences(line[len(prefix):]):
            if not _needs_check(sentence):
                kept.append(sentence)
            elif _statement_ok(sentence, label_texts):
                kept.append(sentence)
                survived = True
            else:
                removed += 1
        if kept and any(_word_count(_LABEL_GROUP.sub(" ", s)) for s in kept):
            output.append(prefix + " ".join(kept))

    # Drop headings whose section lost all its content.
    for index in reversed(heading_indices):
        level = len(output[index].lstrip()) - len(output[index].lstrip().lstrip("#"))
        end = len(output)
        for j in range(index + 1, len(output)):
            s = output[j].lstrip()
            if s.startswith("#") and len(s) - len(s.lstrip("#")) <= level:
                end = j
                break
        if not any(output[j].strip() and not output[j].lstrip().startswith("#") for j in range(index + 1, end)):
            output.pop(index)

    if not survived:
        return NO_ANSWER, removed
    return re.sub(r"\n{3,}", "\n\n", "\n".join(output)).strip(), removed
