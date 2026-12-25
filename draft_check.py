"""
draft_check.py
--------------
Compares a visitor's own text with the papers it cites: is each cited sentence
really in the paper? Both models run inside the app, so there is no AI call, no
cost, and the text goes nowhere.

It finds the sentences of the cited paper that are closest in meaning (embed.py)
and asks the statement checker (entail.py, with the rules of grounding.py) whether
the visitor's sentence follows from them.
"""

import re
import unicodedata
from dataclasses import dataclass, field

from grounding import (
    MODEL_CONTRADICTS,
    _split_sentences,
    content_words,
    follows_in_context,
    numbers_in,
    supported,
)
from source_text import clean

MAX_CHARACTERS = 12_000
CLOSEST = 6  # sentences of the paper that are looked at for one of the visitor's

_YEAR = r"(?:1[89]|20|21)\d{2}"
_NAME = r"[A-ZÀ-Þ][\w'’-]+"
_IN_BRACKETS = re.compile(rf"\(([^()]*\b{_YEAR}[a-z]?\b[^()]*)\)")
_ONE_SOURCE = re.compile(rf"({_NAME})[^;]*?\b({_YEAR})[a-z]?\b")
_IN_TEXT = re.compile(
    rf"\b({_NAME})(?:\s*,\s*{_NAME})*"
    rf"(?:\s+(?:&|and|dan)\s+{_NAME}|\s+et al\.?|\s+dan rakan-rakan)?\s*\(({_YEAR})[a-z]?(?:\s*,\s*pp?\.[^)]*)?\)"
)
_NUMBERED = re.compile(r"\[(\d{1,2}(?:\s*[,–-]\s*\d{1,2})*)\]")
_SECTION_LINE = re.compile(r"(?m)^\s*\d{1,2}(?:\.\d{1,2}){0,3}\.?\s+[A-Z][^.!?;,\n]{0,60}$")
_SAYS_SOMETHING = re.compile(
    r"\d|\b(?:stud(?:y|ies)|research|evidence|findings?|found|shows?|showed|significan\w+|"
    r"increas\w+|decreas\w+|reduc\w+|improv\w+|kajian|dapatan|mendapati|signifikan)\b",
    re.I,
)


@dataclass
class Paper:
    number: int
    surnames: list[str]
    year: str
    title: str = ""
    sentences: list[tuple[int, str]] = field(default_factory=list)  # (page, text)
    vectors: object = None  # one row per sentence


@dataclass
class Finding:
    """What was found for one of the visitor's sentences in one paper."""

    sentence: str
    verdict: str  # found | different | not_found | no_text | not_here | no_source
    paper: int | None = None
    page: int | None = None
    words: str = ""  # the paper's closest sentence
    cited: str = ""  # the citation, if the paper isn't in the matrix


def _plain(name: str) -> str:
    text = unicodedata.normalize("NFKD", name.casefold())
    return re.sub(r"[^a-z]", "", "".join(c for c in text if not unicodedata.combining(c)))


def paper_sentences(page_texts: list[tuple[int, str]]) -> list[tuple[int, str]]:
    """The readable sentences of a paper with their page, without the reference
    list (its titles sound like findings)."""
    found = []
    for page, text in page_texts:
        text = _SECTION_LINE.sub("", text)
        heading = re.search(r"(?im)^\s*(?:\d+\.?\s*)?(?:references|bibliography|rujukan)\s*$", text)
        if heading and page > page_texts[-1][0] / 2:
            text = text[: heading.start()]
        for sentence in _split_sentences(clean(text)):
            letters = sum(c.isalpha() or c.isspace() for c in sentence)
            if 5 <= len(sentence.split()) <= 90 and letters / len(sentence) > 0.7:
                found.append((page, sentence))
        if heading and page > page_texts[-1][0] / 2:
            break
    return found


def split_draft(text: str) -> list[str]:
    """The sentences of the visitor's text."""
    return [
        sentence
        for paragraph in re.split(r"\n\s*\n|\n(?=[A-Z•\-*])", text[:MAX_CHARACTERS])
        for sentence in _split_sentences(" ".join(paragraph.split()))
    ]


def _number_list(text: str) -> list[int]:
    numbers = []
    for part in re.split(r"\s*,\s*", text):
        ends = [int(n) for n in re.findall(r"\d+", part)]
        numbers += range(ends[0], ends[-1] + 1) if len(ends) == 2 and ends[0] < ends[1] else ends
    return numbers


def citations(sentence: str, papers: list[Paper]) -> tuple[list[Paper], list[str]]:
    """(papers of the matrix it cites, citations that aren't in the matrix)."""
    named = [
        (m.group(1), m.group(2))
        for block in _IN_BRACKETS.findall(sentence)
        for m in _ONE_SOURCE.finditer(block)
    ]
    named += _IN_TEXT.findall(sentence)
    here, missing = [], []
    for surname, year in dict.fromkeys(named):
        matches = [p for p in papers if p.year == year and _plain(surname) in map(_plain, p.surnames[:1])]
        here += matches
        if not matches:
            missing.append(f"{surname}, {year}")
    by_number = {p.number: p for p in papers}
    for block in _NUMBERED.findall(sentence):
        for number in _number_list(block):
            if number in by_number:
                here.append(by_number[number])
            else:
                missing.append(f"[{number}]")
    return list({p.number: p for p in here}.values()), list(dict.fromkeys(missing))


def without_citations(sentence: str) -> str:
    text = _NUMBERED.sub("", _IN_BRACKETS.sub("", _IN_TEXT.sub("The authors", sentence)))
    text = re.sub(r"^\s*(?:According to|Menurut) The authors\s*,?\s*", "", text)
    text = re.sub(r"\s+([.,;:])", r"\1", " ".join(text.split()))
    return text[:1].upper() + text[1:]


def compare(statement: str, paper: Paper, vector, judge) -> tuple[str, int | None, str]:
    """(verdict, page, the paper's sentence) for one statement and one paper."""
    import numpy as np

    if not paper.sentences:
        return "no_text", None, ""
    likeness = np.asarray(paper.vectors) @ np.asarray(vector)
    closest = [int(i) for i in np.argsort(-likeness)[:CLOSEST]]
    for i in closest:
        page, sentence = paper.sentences[i]
        if supported(statement, [sentence], judge=judge) or (
            i and follows_in_context(statement, sentence, paper.sentences[i - 1][1], judge)
        ):
            return "found", page, sentence
    # Two facts in one sentence may stand in two places of the paper.
    together = " ".join(paper.sentences[i][1] for i in sorted(closest))
    # The one that shares most words with it is what the visitor most likely
    # meant. Only that one can disagree: a sentence about the decoder doesn't
    # contradict one about the encoder.
    words = content_words(statement)
    shared = {i: len(words & content_words(paper.sentences[i][1])) for i in closest}
    page, sentence = paper.sentences[max(closest, key=lambda i: shared[i])]
    if supported(statement, [together], judge=judge):
        return "found", page, sentence
    same_topic = max(shared.values()) >= len(words) / 2
    if same_topic and judge(sentence, statement)[1] > MODEL_CONTRADICTS:
        return "different", page, sentence
    return "not_found", page, sentence


def check_draft(text: str, papers: list[Paper], embeddings, judge, progress=None) -> list[Finding]:
    """One finding per sentence and cited paper, in the order of the text."""
    sentences = split_draft(text)
    cited = [citations(s, papers) for s in sentences]
    statements = [without_citations(s) for s in sentences]
    wanted = [i for i, (here, _) in enumerate(cited) if here]
    vectors = dict(zip(wanted, embeddings.embed_documents([statements[i] for i in wanted]))) if wanted else {}
    findings = []
    for i, (sentence, (here, missing)) in enumerate(zip(sentences, cited)):
        for paper in here:
            verdict, page, words = compare(statements[i], paper, vectors[i], judge)
            findings.append(Finding(sentence, verdict, paper.number, page, words))
        findings += [Finding(sentence, "not_here", cited=name) for name in missing]
        if not here and not missing and _SAYS_SOMETHING.search(sentence) and len(sentence.split()) >= 6:
            findings.append(Finding(sentence, "no_source"))
        if progress is not None:
            progress((i + 1) / len(sentences))
    return findings


def numbers_not_in_paper(sentence: str, paper: Paper) -> list[str]:
    """Numbers of the visitor's sentence that the whole paper doesn't have."""
    everything = " ".join(text for _, text in paper.sentences)
    return sorted(numbers_in(without_citations(sentence)) - numbers_in(everything))
