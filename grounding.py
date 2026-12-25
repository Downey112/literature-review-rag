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

import malay
from entail import bare_statement
from own_columns import NOT_IN_PAPER
from source_text import own_words, page_around, sentence_around

SUMMARY_FIELDS = ("Methodology", "Results", "Limitations", "Research Gap")
NOT_STATED = "Not stated by the authors."
NOT_FOUND = "unknown (not found in the paper)"
NOT_VERIFIED = "unknown (the app could not verify this in the paper)"
NO_ANSWER = "The uploaded papers don't clearly answer this."
METADATA_FIELDS = ("Title", "Authors", "Year", "Journal", "Volume", "Issue", "Pages", "DOI")
MAX_CLAIMS = 5

_WORD = re.compile(r"[^\W_]+(?:['-][^\W_]+)*", re.UNICODE)
_NUMBER = re.compile(r"(?<![\w.])-?(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)")
_NEGATIONS = {
    "not", "no", "never", "without", "none", "neither", "nor", "cannot",
    "can't", "didn't", "doesn't", "don't", "isn't", "wasn't", "weren't",
    "won't", "aren't", "hasn't", "haven't", "couldn't", "wouldn't",
    "shouldn't", "unable", "fail", "fails", "failed", "lack", "lacks",
    "lacked", "insignificant", "non-significant", "nonsignificant",
    # near-negators: "rarely effective" must not become "effective"
    "rarely", "seldom", "hardly", "barely", "scarcely", "unlikely", "unclear",
    # exclusion: "children were excluded" must not become "children took part"
    "excluded", "exclude", "excludes", "excluding", "ineligible",
} | malay.NEGATIONS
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
    text = "".join(c for c in text.casefold() if unicodedata.category(c) != "Mn")
    return re.sub(r"\s+", " ", text).strip()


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
                # ... and every long word of the quote must be in the span,
                # allowing only small OCR-like differences, so "increased"
                # cannot pass for "decreased".
                if _span_words_ok(quote_norm, span):
                    return page
    return None


def _span_words_ok(quote: str, span: str) -> bool:
    """Every word of the quote (4+ letters) is in the span, or nearly: a
    fuzzy match good enough for an OCR typo but not a different word."""
    span_words = _WORD.findall(span)
    for word in _WORD.findall(quote):
        if len(word) < 4 or word in span_words:
            continue
        if not any(
            fuzz.ratio(word, other) >= 85 and not _opposite_by_prefix(word, other)
            for other in span_words
        ):
            return False
    return True


def _opposite_by_prefix(a: str, b: str) -> bool:
    """'effective'/'ineffective', 'significant'/'insignificant' and the like."""
    short, long = sorted((a, b), key=len)
    return any(long == prefix + short for prefix in ("in", "un", "non", "non-", "im", "ir", "il", "dis"))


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


def _strip_cite_noise(text: str) -> str:
    """Normalised text without page cites, citation labels and paper numbers."""
    text = normalise(str(text))
    text = _PAGE_CITE.sub(" ", text)
    return _PAPER_NO.sub(" ", _BRACKET_CITE.sub(" ", text.replace("no.", "No.")))


def numbers_list(text: str) -> list[str]:
    """Numbers in order ('0.84' -> '.84', '1,234' -> '1234', '-0.5' -> '-.5'),
    ignoring page cites, citation labels and paper numbers."""
    return [_canon_number(m.group(0)) for m in _NUMBER.finditer(_strip_cite_noise(text))]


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


def _forms(*stems: str) -> set[str]:
    out = set()
    for stem in stems:
        base = stem[:-1] if stem.endswith("e") else stem
        out |= {stem, stem + "s", base + "ed", base + "ing"}
    return out


_UP = _forms(
    "increase", "improve", "raise", "boost", "enhance", "gain", "rise",
    "outperform", "strengthen", "grow", "exceed", "speed",
) | {"higher", "better", "larger", "greater", "faster", "stronger",
     "rose", "risen", "grew", "grown", "positive", "positively", "more"}
_UP.discard("boosting")  # "gradient boosting" is a method, not a direction
_DOWN = _forms(
    "decrease", "reduce", "lower", "worsen", "decline", "drop", "fall",
    "underperform", "weaken", "shrink", "hurt", "harm", "degrade", "impair",
    "slow", "lose",
) | {"worse", "smaller", "fewer", "slower", "weaker", "loss",
     "losses", "fell", "fallen", "lost", "negative", "negatively", "less",
     "dropped", "dropping"}  # _forms cannot build doubled-consonant forms


def _direction_ok(statement: str, source: str) -> bool:
    """'higher' in the claim must not ride on 'lower' in the paper."""
    words = set(_WORD.findall(normalise(statement)))
    source_words = set(_WORD.findall(normalise(source)))
    if words & _UP and source_words & _DOWN and not source_words & _UP:
        return False
    if words & _DOWN and source_words & _UP and not source_words & _DOWN:
        return False
    return True


def _direction_bound_ok(statement: str, source: str) -> bool:
    """'higher sleep quality' must not ride on 'higher screen time ...
    lower sleep quality': a direction word glued to a noun in the claim
    must not meet only the opposite direction on that noun in the paper."""
    def pairs(text):
        tokens = _WORD.findall(normalise(text))
        found = set()
        for word, nxt in zip(tokens, tokens[1:]):
            sign = 1 if word in _UP else -1 if word in _DOWN else 0
            if sign and nxt not in _UP and nxt not in _DOWN and nxt not in _STOPWORDS and len(nxt) > 2:
                found.add((sign, nxt[:5]))
        return found
    mine, theirs = pairs(statement), pairs(source)
    return not any((-sign, noun) in theirs and (sign, noun) not in theirs
                   for sign, noun in mine)


_OPPOSITE_SETS = (
    # not opposites, but never the same: "coping mediates" is not "coping moderates"
    ({"mediate", "mediates", "mediated", "mediating", "mediator", "mediation"},
     {"moderate", "moderates", "moderated", "moderating", "moderator", "moderation"}),
    ({"man", "men", "male", "males", "boy", "boys"},
     {"woman", "women", "female", "females", "girl", "girls"}),
    ({"adult", "adults"},
     {"child", "children", "adolescent", "adolescents", "infant", "infants"}),
    ({"young", "younger", "youth"}, {"old", "older", "elderly"}),
    ({"before", "pre"}, {"after", "post"}),
    ({"high", "highest"}, {"low", "lowest"}),
    ({"early"}, {"late"}),
    ({"short", "shorter", "shortest"}, {"long", "longer", "longest"}),
    ({"strong", "stronger", "strongest", "strongly"}, {"weak", "weaker", "weakest", "weakly"}),
    ({"halved", "halve", "halves", "halving"},
     {"doubled", "double", "doubles", "doubling", "tripled", "triple", "quadrupled"}),
    ({"both", "all"}, {"only", "solely", "exclusively"}),
    ({"fast", "faster", "fastest", "quick", "quicker"}, {"slow", "slower", "slowest"}),
    ({"urban"}, {"rural"}),
    ({"public"}, {"private"}),
    ({"small", "smaller", "smallest"}, {"large", "larger", "largest"}),
    ({"cheap", "cheaper", "cheapest", "inexpensive"},
     {"expensive", "costly", "costlier"}),
    ({"simple", "simpler"}, {"complex", "complicated"}),
    ({"few", "fewer", "minority"}, {"most", "many", "majority"}),
    ({"placebo"}, {"drug", "treatment", "intervention"}),
    ({"recall", "sensitivity"}, {"precision"}),
    ({"above", "over"}, {"below", "under"}),
    ({"day", "days"}, {"week", "weeks"}),
    ({"day", "days"}, {"month", "months"}),
    ({"day", "days"}, {"year", "years"}),
    ({"week", "weeks"}, {"month", "months"}),
    ({"week", "weeks"}, {"year", "years"}),
    ({"month", "months"}, {"year", "years"}),
    ({"thousand", "thousands"}, {"million", "millions"}),
    ({"thousand", "thousands"}, {"billion", "billions"}),
    ({"million", "millions"}, {"billion", "billions"}),
    ({"linear", "logarithmic"}, {"quadratic", "exponential", "cubic"}),
    ({"control"}, {"treatment", "treated", "intervention", "experimental"}),
    ({"random", "randomly", "randomised", "randomized"},
     {"convenience", "nonrandom", "nonrandomised", "nonrandomized"}),
    ({"human", "humans"}, {"rat", "rats", "mice", "mouse", "monkeys", "animals"}),
    ({"teacher", "teachers"}, {"student", "students", "pupils"}),
    ({"firm", "firms", "company", "companies", "business", "businesses"},
     {"household", "households", "individual", "individuals", "consumers"}),
    ({"claim", "claims", "claimed", "claiming", "assert", "asserts", "asserted"},
     {"deny", "denies", "denied", "denying", "refute", "refutes", "refuted",
      "dispute", "disputes", "disputed", "reject", "rejects", "rejected"}),
    ({"well", "good"}, {"poorly", "poor", "badly"}),
    ({"conclude", "concludes", "concluded", "concluding"},
     {"question", "questions", "questioned", "questioning", "doubt", "doubts", "doubted"}),
    ({"proposed"}, {"baseline", "baselines"}),
    ({"better", "superior", "outperforms", "outperformed", "outperform", "exceeds", "exceeded", "surpasses", "surpassed"},
     {"comparable", "similar", "equivalent", "equal", "equally", "noninferior", "indistinguishable"}),
    ({"both"}, {"neither", "none"}),
    ({"robust", "robustness", "stable", "reliable", "unaffected", "invariant", "immune"},
     {"sensitive", "fragile", "unstable", "brittle", "unreliable"}),
    ({"necessary", "required", "essential"}, {"sufficient"}),
    ({"persisted", "persist", "persists", "persisting", "sustained", "lasted"},
     {"disappeared", "vanished", "faded", "vanish", "disappear", "disappears"}),
    ({"discovered", "demonstrated", "proved", "confirmed"},
     {"hypothesised", "hypothesized", "speculated", "conjectured", "hypothesis"}),
)


_CORE_UP = _UP - {"positive", "positively", "more", "rise", "rises", "gain", "gains"}
_CORE_DOWN = _DOWN - {"loss", "losses", "lost", "negative", "negatively", "less", "fall", "falls", "drop", "drops"}


def _verb_direction_ok(statement: str, source: str) -> bool:
    """'Loss decreased' must not ride on 'Loss increased': the noun 'loss'
    counts as a down word, so check unambiguous verbs/adjectives alone."""
    words = set(_WORD.findall(normalise(statement)))
    src = set(_WORD.findall(normalise(source)))
    if words & _CORE_UP and not words & _CORE_DOWN and src & _CORE_DOWN and not src & _CORE_UP:
        return False
    if words & _CORE_DOWN and not words & _CORE_UP and src & _CORE_UP and not src & _CORE_DOWN:
        return False
    # Shared words can hide a flip: "improves with larger data" vs
    # "degrades with larger data" both contain the up-word "larger".
    # Compare only the direction words that differ between the two.
    only_s, only_src = words - src, src - words
    if only_s & _CORE_UP and not only_s & _CORE_DOWN and only_src & _CORE_DOWN and not only_src & _CORE_UP:
        return False
    if only_s & _CORE_DOWN and not only_s & _CORE_UP and only_src & _CORE_UP and not only_src & _CORE_DOWN:
        return False
    return True


_COMPARATOR = re.compile(r"\b(?:outperform\w*|beat|beats|exceed\w*|surpass\w*|than|(?:superior|inferior|preferable) to)\b")
# "A decreases B" must not ride on "B decreases A". Passive wording is
# skipped because it legitimately swaps sides ("B is decreased by A").
_EFFECT_VERB = re.compile(
    r"\b(?:(?:decrease|increase|reduce|raise|lower|improve|worsen|predict|cause|affect|influence|drive"
    r"|impair|enhance|promote|inhibit|boost|prevent|trigger|induce|mitigate|hinder|undermine|strengthen|weaken|determine)(?:s|d|ed)?"
    r"|(?:lead|leads|led) to|(?:result|results|resulted) in|(?:contribute|contributes|contributed) to"
    r"|(?:risk factors?|predictors?|determinants?|causes?|drivers?|precursors?) (?:for|of))\b")
_PASSIVE = re.compile(r"\b(?:with|from|through|via|when|if|as|after|following)\b")
_BY_PASSIVE = re.compile(r"\b(?:is|are|was|were|been|being)\s+(?:\w+\s+)?\w+ed by\b")


def _roles_ok(statement: str, source: str) -> bool:
    """'A outperformed B' must not ride on 'B outperformed A': the words
    on each side of the comparison must not have swapped sides."""
    def sides(text):
        norm = normalise(text)
        m = _COMPARATOR.search(norm)
        if not m:
            return None
        return set(_WORD.findall(norm[:m.start()])), set(_WORD.findall(norm[m.end():]))
    def effect_sides(text):
        norm = normalise(text)
        m = _EFFECT_VERB.search(norm)
        if not m or _PASSIVE.search(norm):
            return None
        left, right = set(_WORD.findall(norm[:m.start()])), set(_WORD.findall(norm[m.end():]))
        if _BY_PASSIVE.search(norm):  # "B is caused by A" means "A causes B"
            right = set(_WORD.findall(norm[m.end():].replace("by ", "", 1)))
            left, right = right, left
        return left, right
    a, b = sides(statement), sides(source)
    if not a and b:
        # "Control had higher scores" must not ride on "Treatment had higher
        # scores than control": only the compared-against side is named.
        s_words = content_words(statement)
        only_left, only_right = content_words(" ".join(b[0] - b[1])), content_words(" ".join(b[1] - b[0]))
        degree = {"higher", "lower", "more", "less", "fewer", "greater", "better", "worse",
                  "larger", "smaller", "faster", "slower"}
        # the claim keeps the comparison word and the compared-against name,
        # but drops the name the source put on the winning side
        if (s_words & only_right and s_words & degree and only_left & s_words & degree
                and only_left - s_words - degree):
            return False
    if not a or not b:
        a, b = effect_sides(statement), effect_sides(source)
    if not a or not b:
        return True
    left, right = a[0] - a[1], a[1] - a[0]
    src_left, src_right = b[0] - b[1], b[1] - b[0]
    return not (left & src_right and right & src_left)


_ONLY_COND = re.compile(r"\bonly (?:when|if|in|for|after|during|with|among|on|at|within|against|to|by|across|between)\b")


_STANCE_AGAINST = re.compile(
    r"\b(?:recommend|advise|advocate|argue|caution|warn|decide|vote|rule|speak|counsel)\w*\s+(?:strongly\s+)?against\b")


def _opposites_ok(statement: str, source: str) -> bool:
    """'women' in the claim must not ride on a source that only says
    'men' (and the same for adults/children, before/after, ...)."""
    st = set(_WORD.findall(normalise(statement)))
    src = set(_WORD.findall(normalise(source)))
    # "only when/if/in ..." restricts a condition; dropping "only" widens it.
    if _ONLY_COND.search(normalise(source)) and not _ONLY_COND.search(normalise(statement)):
        return False
    # "recommend against X" must not become "recommend X" (and back).
    if bool(_STANCE_AGAINST.search(normalise(source))) != bool(_STANCE_AGAINST.search(normalise(statement))):
        return False
    for a, b in _OPPOSITE_SETS:
        for mine, other in ((a, b), (b, a)):
            if st & mine and not src & mine and src & other:
                return False
    return True


_NEGATING_PREFIXES = ("un", "in", "im", "ir", "il", "non", "dis")


def _polarity_ok(statement: str, source: str) -> bool:
    """'successful' must not ride on 'unsuccessful' (or the reverse): a
    word whose only source form carries a negating prefix is a flip."""
    st = set(_WORD.findall(normalise(statement)))
    src = set(_WORD.findall(normalise(source)))
    for word in st - src:
        for prefix in _NEGATING_PREFIXES:
            # "un" is a safe negator even on short stems (safe/unsafe)
            floor = 4 if prefix == "un" and word != "unless" else 5
            if len(word) - len(prefix) >= floor and word.startswith(prefix) and word[len(prefix):] in src:
                return False
            if len(word) >= floor and prefix + word in src:
                return False
    return True


_STRONG = {
    "all", "always", "any", "best", "dominant", "every", "first", "least",
    "most", "never", "novel", "only", "optimal", "significant",
    "significantly", "sole", "state-of-the-art", "superior", "inferior",
    "unique", "worst", "outperform", "outperforms", "outperformed",
    # certainty verbs: "reduces" or "is consistent with" is not "proves"/"eliminates"
    "prove", "proves", "proved", "proven", "proving", "eliminate", "eliminates",
    "eliminated", "guarantee", "guarantees", "guaranteed",
    "prevents", "prevented", "cures", "cured",
    # absolute intensifiers: "largely ignored" is not "completely ignored"
    "completely", "entirely", "totally", "fully", "wholly", "universally",
    "invariably", "perfectly", "absolutely", "exclusively",
    # "similar" is not "identical"; "agreed" is not "unanimous"
    "identical", "identically", "unanimous", "unanimously", "flawless",
    "flawlessly",
} | malay.STRONG


_NOT_FULLY = re.compile(
    r"\b(?:not|cannot|can't|never)(?: \w+){0,2} (completely|entirely|totally|fully|wholly|perfectly)\b"
)


_DESIGN_STEMS = ("random", "blind")


def _design_ok(statement: str, source_text: str) -> bool:
    """'Randomly assigned' / 'blinded' are study-design claims: the source
    must use the same word family, not just 'assigned' or 'masked'."""
    src = normalise(source_text)
    return all(
        stem in src
        for stem in _DESIGN_STEMS
        if any(stem in w for w in _WORD.findall(normalise(statement)))
    )


_WEAK_SIG = re.compile(
    r"\b(?:marginal(?:ly)?|borderline|nearly|almost|approach(?:ed|es|ing)?"
    r"|trend(?:s|ed|ing)?(?: towards?)?)\W+(?:\w+\W+){0,2}?significan\w*"
)
_WEAK_WORDS = {"marginal", "marginally", "borderline", "nearly", "almost",
               "approach", "approached", "approaches", "approaching",
               "trend", "trends", "trended", "trending"}


def _significance_ok(statement: str, source_text: str) -> bool:
    """'marginally significant (p = 0.08)' must not become plain
    'statistically significant'."""
    if not _WEAK_SIG.search(normalise(source_text)):
        return True
    st = normalise(statement)
    if "significan" not in st:
        return True
    return bool(set(_WORD.findall(st)) & _WEAK_WORDS)


def _strong_ok(statement: str, source_text: str) -> bool:
    """Superlatives and absolutes must be printed in the source, not
    added by the model ('the best' cannot ride on 'efficient')."""
    if not _design_ok(statement, source_text):
        return False
    if not _significance_ok(statement, source_text):
        return False
    strong = set(_WORD.findall(normalise(statement))) & _STRONG
    source_words = set(_WORD.findall(normalise(source_text)))
    if "initial" in source_words:
        strong.discard("first")  # an initial step is a first step
    # "could not be fully compared" claims less, not more
    strong -= set(_NOT_FULLY.findall(normalise(statement)))
    if not strong:
        return True
    # "significant" may stand for the paper's "significance"
    if not all(
        w in source_words or (len(w) >= 8 and any(o.startswith(w[:8]) for o in source_words))
        for w in strong
    ):
        return False
    # ... and must not come only from a negated clause ("reduced pain,
    # but the difference was not significant").
    if has_negation(statement):
        return True
    clauses = _source_clauses(source_text)
    for w in strong - {"only", "first", "least"}:
        stem = w[:8] if len(w) >= 8 else w
        hits = [c for c in clauses if any(x.startswith(stem) if len(w) >= 8 else x == w
                                          for x in _WORD.findall(normalise(c)))]
        if hits and all(has_negation(c) for c in hits):
            return False
    return True


_HEDGES = {
    "may", "might", "could", "can", "possible", "possibility", "potential",
    "possibly", "potentially", "perhaps", "probably",
    "likely", "suggest", "suggests", "suggested", "suggesting", "appear", "appears",
    "appeared", "seem", "seems", "seemed", "sometimes", "some", "often",
    "partly", "partially", "tend", "tends",
    "hypothesize", "hypothesizes", "hypothesized", "hypothesise", "hypothesises",
    "hypothesised", "speculate", "speculates", "speculated", "unclear", "uncertain",
    "presumably", "conjecture", "conjectured",
    "expected", "projected", "predicted", "forecast", "forecasted",
    "claim", "claims", "claimed", "allegedly", "purportedly",
    "generally", "typically", "usually", "mostly", "mainly", "largely",
    "rarely", "occasionally", "frequently", "commonly", "normally",
    # intended or proposed, not done: "plans to launch" is not "launched"
    "proposed", "proposes", "plans", "planned", "intend", "intends",
    "intended", "scheduled", "supposed", "recommended", "pending",
    "aims", "aimed",
} | malay.HEDGES
# Hedges that only limit how many/how often ("some", "usually") do not
# stand in for a hedge on how sure the paper is ("may", "suggests").
_QUANTITY_HEDGES = {
    "sometimes", "some", "often", "partly", "partially", "tend", "tends",
    "generally", "typically", "usually", "mostly", "mainly", "largely",
    "rarely", "occasionally", "frequently", "commonly", "normally",
} | malay.QUANTITY_HEDGES
_CAUSAL = {
    "cause", "causes", "caused", "causing", "causal", "causally", "leads",
    "lead", "led", "results", "resulted", "result", "because", "produces",
    "produced", "drives", "drove", "driven", "triggers", "triggered",
    "prevents", "prevent", "prevented", "cures", "cure", "cured",
    "eliminates", "eliminated", "eliminate", "necessary", "essential",
    "due", "owing", "attributable",
} | malay.CAUSAL
_EXPLICIT_CAUSAL = {
    "cause", "causes", "caused", "causing", "causal", "causally", "because",
    "due", "owing", "attributable",
} | malay.CAUSAL
_CORRELATIONAL = {
    "followed", "coincided", "accompanied",
    "associated", "association", "correlated", "correlation", "correlates",
    "linked", "relationship", "related", "co-occurs", "co-occurred",
} | malay.CORRELATIONAL


_EFFECT_VERBS = {
    "reduce", "reduces", "reduced", "reducing", "increase", "increases",
    "increased", "increasing", "improve", "improves", "improved", "improving",
    "lower", "lowers", "lowered", "raise", "raises", "raised", "boost",
    "boosts", "boosted", "worsen", "worsens", "worsened", "decrease",
    "decreases", "decreased", "enhance", "enhances", "enhanced",
    "diminish", "diminishes", "diminished",
} | malay.EFFECT_VERBS


# The same caution in other words: "is recommended" and "should", "aimed to test"
# and "the goal was to test".
_SAME_CAUTION = (
    ({"recommended"}, ("recommend", "should", "must", "ought", "need", "advis")),
    ({"aims", "aimed", "intend", "intends", "intended", "plans", "planned"},
     ("aim", "goal", "objective", "purpose", "sought", "seek", "intend", "plan")),
    ({"suggest", "suggests", "suggested", "suggesting", "proposed", "proposes",
      "hypothesized", "hypothesised", "speculated", "claimed", "claims"},
     ("suggest", "propos", "hypothes", "speculat", "claim", "argu", "believ")),
    ({"can"}, ("able", "abilit", "capab", "enabl", "allow")),
)
# "It is unclear" is not a "maybe": it may become "nobody knows".
_UNKNOWN = {"unclear", "uncertain"}
_UNKNOWN_KEPT = re.compile(
    r"\b(?:un(?:known|clear|certain|resolved|explored|settled)|inconclusive|debat\w+|"
    r"nobody|no one|open question|poorly understood|little (?:is|was) known)\b"
)
# "Given X, Y" is the paper giving X as the reason for Y.
_REASON = re.compile(
    r"\b(?:given|on account of|thanks to|(?:limited|driven|explained) by)\b"
)


def _certainty_ok(statement: str, source_sentence: str) -> bool:
    """A hedged source ('may reduce') must not become a plain fact
    ('reduces'), and a correlational one ('associated with') must not
    become causal ('causes')."""
    st = set(_WORD.findall(normalise(statement)))
    # "It is not possible" is as firm as "cannot".
    src = set(_WORD.findall(re.sub(r"\bnot (?:be )?possible\b", " ", normalise(source_sentence))))
    if has_negation(statement) or _UNKNOWN_KEPT.search(normalise(statement)):
        src -= _UNKNOWN
    stems = tuple(s for words, same in _SAME_CAUTION if src & words for s in same)
    reworded = bool(stems) and any(word.startswith(stems) for word in st - src)
    if src & _HEDGES and not st & _HEDGES and not reworded:
        return False
    # "may reduce pain in some patients" must not become "reduces pain in
    # some patients": "some" is not a substitute for "may".
    sure = _HEDGES - _QUANTITY_HEDGES
    if src & sure and not st & sure and not reworded:
        return False
    if st & _CAUSAL and not src & _CAUSAL and src & _CORRELATIONAL:
        return False
    # "associated with reduced mortality" must not become "reduced mortality"
    # as an action of the subject: the correlational wording must be kept.
    if (src & _CORRELATIONAL and not src & _CAUSAL
            and not st & _CORRELATIONAL and st & _EFFECT_VERBS):
        return False
    # Unambiguous causal words must be the paper's own, even when the
    # source is not explicitly correlational ("scored lower" is not
    # "scored lower because of ...").
    if (st & _EXPLICIT_CAUSAL and not src & _CAUSAL
            and not _REASON.search(normalise(source_sentence))):
        return False
    return True


_CONDITION_SRC = re.compile(
    r"\b(?:unless|provided|assuming|as long as|conditional on|contingent on|if"
    r"|only (?:under|when|if|in|for|with|among|after|during|where))\b"
)
_CONDITION_KEEP = {
    "if", "when", "whenever", "unless", "provided", "assuming", "given", "under",
    "only", "conditional", "contingent", "where", "long", "depending",
    "depends", "dependent", "subject",
}


def _condition_ok(statement: str, source_sentence: str) -> bool:
    """'robust only under strong assumptions' or 'works unless data are
    noisy' must not become an unconditional 'robust' / 'works'."""
    if not _CONDITION_SRC.search(normalise(source_sentence)):
        return True
    return bool(set(_WORD.findall(normalise(statement))) & _CONDITION_KEEP)


_SCOPE = re.compile(
    r"\b(?:in[- ]vitro|in[- ]silico|in[- ]vivo|in (?:mice|rats|animals|simulations?|cell cultures?)"
    r"|(?:mouse|rat|animal|simulated|preliminary|pilot)(?= (?:model|study|data|trial|experiment|results?)))\b"
)


# What should be done is not what was done: "should improve" is not "improved",
# and "further studies are warranted to replicate" is not "replicated".
_ADVICE = re.compile(
    r"\b(?:should|must|ought to|needs? to|needs? for|needed|warranted|required|calls? for|"
    r"(?:is|are|it is) (?:an? )?(?:urgent |necessary |important |critical |essential |crucial )+"
    r"(?:to|need)|" + malay.ADVICE + r")\b"
)
_ADVICE_KEPT = re.compile(
    r"\b(?:should|must|ought|need\w*|warrant\w*|requir\w*|call\w* for|recommend\w*|advis\w*|"
    r"suggest\w*|urg\w+|necess\w+|importance|"
    r"(?:important|critical|essential|crucial) (?:to|that|for)|"
    r"plan\w*|propos\w*|remain\w*|would|could|may|might|aims?|to be|"
    + malay.ADVICE + r")\b"
)


def _advice_ok(statement: str, source_sentence: str) -> bool:
    return bool(
        not _ADVICE.search(normalise(source_sentence))
        or _ADVICE_KEPT.search(normalise(statement))
    )


def _scope_ok(statement: str, source_sentence: str) -> bool:
    """'effective in vitro' or 'in mice' must keep its setting: dropping it
    turns a lab or animal result into a general claim."""
    have = {m.group(0).replace("-", " ") for m in _SCOPE.finditer(normalise(statement))}
    need = {m.group(0).replace("-", " ") for m in _SCOPE.finditer(normalise(source_sentence))}
    return need <= have


_PERIODS = (
    ("year", re.compile(r"\b(?:annual(?:ly)?|yearly|(?:per|a|each|every) year|year[- ]on[- ]year)\b")),
    ("month", re.compile(r"\b(?:monthly|(?:per|a|each|every) month)\b")),
    ("week", re.compile(r"\b(?:weekly|(?:per|a|each|every) week)\b")),
    ("day", re.compile(r"\b(?:daily|(?:per|a|each|every) day)\b")),
    ("total", re.compile(r"\b(?:in total|cumulative(?:ly)?|in aggregate)\b")),
)


def _period_tags(text: str) -> set[str]:
    norm = normalise(text)
    return {tag for tag, rx in _PERIODS if rx.search(norm)}


def _period_ok(statement: str, source_text: str) -> bool:
    """'8% annually' must not ride on '8% in total': a rate period (or
    'in total') in the statement has to be in the source too."""
    given = _period_tags(source_text)
    if re.search(r"\btotal\b", normalise(source_text)):
        given.add("total")  # "a total of 40" is "40 in total"
    missing = _period_tags(statement) - given
    return not missing or (missing == {"total"} and not given)


def _makes_claim(text: str) -> bool:
    """Negation, direction or superlative words: the text asserts something."""
    words = set(_WORD.findall(normalise(text)))
    return has_negation(text) or bool(words & (_UP | _DOWN | _STRONG))


# Capitalised words that start sentences without being names.
_SENTENCE_OPENERS = {
    "the", "we", "it", "they", "this", "these", "those", "our", "their",
    "its", "his", "her", "in", "on", "for", "with", "as", "a", "an",
    "at", "by", "to", "from", "of", "and", "but", "or", "nor", "so",
    "yet", "both", "each", "some", "many", "most", "all", "one", "two",
    "three", "four", "five", "first", "second", "third", "next", "then",
    "now", "here", "there", "when", "while", "after", "before", "during",
    "although", "though", "because", "since", "if", "unless", "until",
    "however", "moreover", "furthermore", "additionally", "overall",
    "finally", "also", "thus", "therefore", "hence", "similarly",
    "instead", "notably", "importantly", "interestingly", "surprisingly",
    "critically", "consequently", "meanwhile", "nonetheless",
    "nevertheless", "other", "another", "such", "no", "not", "only",
    "even", "still", "again", "further", "once", "up", "down", "over",
    "under", "between", "among", "through", "against", "about", "into",
    "above", "below", "off", "out", "why", "how", "what", "which", "who",
    "whose", "based", "compared", "using", "considering", "regarding",
    "given", "taken", "note", "methodology", "methods", "results",
    "limitations", "research", "gap", "findings", "conclusion",
    "conclusions", "answer", "summary", "overview", "background",
    "details", "similarities", "differences", "comparison",
    "introduction", "discussion",
}

_LEADING_MARKUP = re.compile(
    r"^\s*(?:#{1,6}\s*|\*\*[^*\n.!?]+\*\*:?\s*|[-*+]\s+|\d+\.\s+|\|\s*)+"
)


def _name_like_tokens(statement: str) -> set[str]:
    """Names of methods, models, datasets or papers: capitalised words (a
    sentence-initial one only when it is not an opener such as 'However'),
    ALL-CAPS acronyms, and letter+digit mixes such as CIFAR-10 or GPT-4."""
    text = _PAPER_NO.sub(" ", _BRACKET_CITE.sub(" ", statement))
    text = _LEADING_MARKUP.sub("", text)
    tokens = [m.group(0) for m in _WORD.finditer(text)]
    names = set()
    for index, token in enumerate(tokens):
        if any(c.isalpha() for c in token) and any(c.isdigit() for c in token):
            names.add(normalise(token))
            continue
        if len(token) >= 2 and token.isalpha() and token.isupper():
            names.add(normalise(token))  # SVM, CNN, BERT
            continue
        if len(token) < 2 or token.lower() in _STOPWORDS:
            continue
        if index == 0:
            if token[0].isupper() and len(token) >= 4 and token.lower() not in _SENTENCE_OPENERS:
                names.add(normalise(token))
        elif token[0].isupper():
            names.add(normalise(token))
    return names


def _names_ok(statement: str, source_text: str) -> bool:
    """Every name-like token must be printed in the cited material, so
    'Adam' cannot ride on a paper about dropout."""
    names = _name_like_tokens(statement)
    if not names:
        return True
    source_words = set(_WORD.findall(normalise(source_text)))
    return all(name in source_words or _root_in(name, source_words) for name in names)


def _root_in(word: str, source_words: set[str]) -> bool:
    """'Training' may stand for the paper's 'train', 'Learning' for 'learn';
    'Adam' still needs 'adam'. Only plain words, roots of 4+ letters."""
    if not word.isalpha():
        return False
    root = re.sub(r"(?:ing|ed|es|s|ion|ions)$", "", word)
    return len(root) >= 4 and root != word and any(w.startswith(root) for w in source_words)


_BINDING_TOKEN = re.compile(
    r"(?<![\w.])-?(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)"
    r"|[^\W_]+(?:['-][^\W_]+)*"
)
_IS_NUMBER = re.compile(r"-?\.?\d")
_CLAUSE_BREAK = re.compile(
    r"[.;:!?](?=\s|$)|,\s|\s(?:while|whereas|but|and|or|versus|vs\.?|compared (?:with|to)|than)\s"
)
_SHORT_STOP = {
    "the", "and", "was", "are", "for", "but", "not", "has", "had", "its",
    "our", "all", "any", "can", "may", "per", "via", "use", "used", "one",
    "two", "new", "set", "who", "how", "why", "did", "got", "yet", "nor",
}


def _clauses(text: str) -> list[str]:
    protected = re.sub(r"(?<=\d)\.(?=\d)", "\x00", text)
    return [c.replace("\x00", ".") for c in _CLAUSE_BREAK.split(protected) if c.strip()]


def _anchor_words(token: str) -> set[str]:
    if len(token) == 3 and token.isalpha() and token not in _SHORT_STOP:
        return {token}  # cnn, svm
    return content_words(token)


def _anchors_by_number(text: str) -> dict[str, set[str]]:
    """{number -> words before it in its clause}: 'the model reached 95.1'
    binds 'model' to 95.1."""
    anchors: dict[str, set[str]] = {}
    real = numbers_in(text)  # "beta_1" or "x2" are not results
    for clause in _clauses(_strip_cite_noise(_MATH.sub(" ", str(text)))):
        words: set[str] = set()  # words since the clause start or last number
        for token in _BINDING_TOKEN.findall(clause):
            if not _IS_NUMBER.match(token):
                words |= _anchor_words(token)
                continue
            number = _canon_number(token)
            if number in real:
                anchors.setdefault(number, set()).update(words)
            words = set()
    return anchors


def _trailing_anchors(text: str) -> dict[str, set[str]]:
    """{number -> words after it in its clause}: '92% accuracy on the test
    set' binds 'test' to 92."""
    anchors: dict[str, set[str]] = {}
    real = numbers_in(text)
    for clause in _clauses(_strip_cite_noise(_MATH.sub(" ", str(text)))):
        current = None
        for token in _BINDING_TOKEN.findall(clause):
            if _IS_NUMBER.match(token):
                number = _canon_number(token)
                current = number if number in real else None
            elif current is not None:
                anchors.setdefault(current, set()).update(_anchor_words(token))
    return anchors


_SPLIT_LABELS = {"train", "training", "test", "testing", "validation", "val", "dev",
                 "development", "holdout", "baseline", "control", "treatment"}


def _trailing_bound(statement: str, source_text: str) -> bool:
    """'92% on the test set' cannot ride on '92% on the training set and
    80% on the test set': a split label (test, training, control...) the
    claim puts after a number must not be missing there while the paper
    gives that number a different label."""
    src_pre, src_post = _anchors_by_number(source_text), _trailing_anchors(source_text)
    for number, anchors in _trailing_anchors(statement).items():
        near = src_pre.get(number, set()) | src_post.get(number, set())
        if not near & _SPLIT_LABELS:
            continue
        if (anchors & _SPLIT_LABELS) and not anchors & near & _SPLIT_LABELS:
            return False
    return True


_LABEL_NOUNS = (r"dataset|data set|group|arm|cohort|condition|trial|experiment|task|"
                r"setting|site|phase|study|sample|benchmark|scenario")
_LABELLED = re.compile(rf"\b({_LABEL_NOUNS})\s+([A-Za-z]|\d{{1,2}}|[IV]{{1,3}})\b")


def _labelled_numbers(text: str) -> dict[str, set[tuple[str, str]]]:
    """{number -> {(noun, label)}}: '90% on dataset B' ties 90 to ('dataset', 'b')."""
    found: dict[str, set[tuple[str, str]]] = {}
    real = numbers_in(text)
    for clause in _clauses(_strip_cite_noise(_MATH.sub(" ", str(text)))):
        for m in _LABELLED.finditer(clause):
            before = [n for n in numbers_list(clause[:m.start()]) if n in real]
            if before:
                found.setdefault(_canon_number(before[-1]), set()).add(
                    (m.group(1).lower().replace(" ", ""), m.group(2).lower()))
    return found


def _labelled_ok(statement: str, source_text: str) -> bool:
    """'90% on dataset A' cannot ride on '90% on dataset B and 70% on dataset
    A': a one-letter or numbered label the claim gives a number must be the
    label the paper gives that same number."""
    source = _labelled_numbers(source_text)
    for number, pairs in _labelled_numbers(statement).items():
        have = source.get(number)
        if have and not pairs <= have:
            return False
    return True


def _next_nouns(text: str) -> dict[str, set[str]]:
    """{number -> first content word after it in its clause}: '60 women'
    binds 'women' to 60."""
    out: dict[str, set[str]] = {}
    real = numbers_in(text)
    for clause in _clauses(_strip_cite_noise(_MATH.sub(" ", str(text)))):
        current = None
        for token in _BINDING_TOKEN.findall(clause):
            if _IS_NUMBER.match(token):
                number = _canon_number(token)
                current = number if number in real else None
            elif current is not None:
                words = _anchor_words(token)
                if words:
                    out.setdefault(current, set()).update(words)
                    current = None
    return out


_DATA_UNITS = {
    "token", "image", "sample", "sentence", "document", "word", "parameter",
    "pixel", "frame", "class", "layer", "epoch", "query", "feature",
    "neuron", "video", "gene", "graph", "node", "question", "example",
}


# Different kinds of place or site: '3 countries' cannot ride on '3 cities'.
_SITE_UNITS = content_words(
    "countries cities hospitals schools clinics regions states provinces districts "
    "villages universities companies firms sites centers centres laboratories labs"
)


def _next_noun_ok(statement: str, source_text: str) -> bool:
    """'120 women' cannot ride on '120 participants, 60 women': the word
    right after a number in the claim must not be the paper's label for a
    different number only."""
    theirs = _next_nouns(source_text)
    for number, words in _next_nouns(statement).items():
        mine = theirs.get(number, set())
        if not mine:
            continue  # the paper gives this number no label to contradict
        for word in words - mine:
            if any(word in w for n, w in theirs.items() if n != number):
                return False
            # '1M images' cannot ride on '1M tokens': the claim names a
            # thing the paper never mentions where the paper names another.
            if word in _DATA_UNITS and mine & _DATA_UNITS and word not in mine:
                return False
            if word in _SITE_UNITS and mine & _SITE_UNITS and word not in mine:
                return False
    return True


def _number_clause_dirs(text: str) -> dict[str, list[tuple[bool, bool]]]:
    """{number -> [(has up word, has down word)] for each clause holding it}."""
    out: dict[str, list[tuple[bool, bool]]] = {}
    real = numbers_in(text)
    for clause in _clauses(_strip_cite_noise(_MATH.sub(" ", str(text)))):
        words = set(_WORD.findall(normalise(clause)))
        flags = (bool(words & _UP), bool(words & _DOWN))
        for token in _BINDING_TOKEN.findall(clause):
            if _IS_NUMBER.match(token) and _canon_number(token) in real:
                out.setdefault(_canon_number(token), []).append(flags)
    return out


def _number_direction_ok(statement: str, source_text: str) -> bool:
    """'improved by 5%' cannot ride on 'dropped by 5%': around the same
    number the claim and the paper must not point opposite ways."""
    source = _number_clause_dirs(source_text)
    for number, clauses in _number_clause_dirs(statement).items():
        for up, down in clauses:
            if up == down:
                continue
            theirs = source.get(number, [])
            if theirs and all((d and not u) if up else (u and not d) for u, d in theirs):
                return False
    return True


def _elided_clause_ok(statement: str, source_text: str) -> bool:
    """'Revenue grew in Europe' must not ride on 'grew in Asia and fell in
    Europe': a bare 'fell in Europe' clause (verb + place only) points the
    other way, so the place cannot be credited with the claim's direction."""
    words = set(_WORD.findall(normalise(statement)))
    up, down = bool(words & _UP), bool(words & _DOWN)
    if up == down:
        return True
    same, opp = (_UP, _DOWN) if up else (_DOWN, _UP)
    clauses = []
    for clause in _clauses(_strip_cite_noise(_MATH.sub(" ", str(source_text)))):
        cw = set(_WORD.findall(normalise(clause)))
        clauses.append((content_words(clause) - same - opp, bool(cw & same), bool(cw & opp)))
    own = content_words(statement) - same - opp
    for word in own:
        if any(word in rest and has_same for rest, has_same, _ in clauses):
            continue
        if any(word in rest and rest <= own and has_opp and not has_same for rest, has_same, has_opp in clauses):
            return False
    return True


# Verbs that say what the researchers did, not what a number is about: "54 papers
# were analysed" and "we analysed 54 papers" tie the same number to the same thing.
_RESEARCH_VERBS = {
    "conduct", "conducted", "perform", "performed", "carried", "collect", "collected",
    "include", "included", "analyze", "analyzed", "analyse", "analysed", "record",
    "recorded", "using", "used", "assess", "assessed", "examine", "examined",
}


def _numbers_bound(statement: str, source_text: str) -> bool:
    """False when a word the claim ties to a number is tied to a different
    number (and not to that one) in the source: 'the model reached 80.2'
    cannot ride on 'the model reached 95.1'."""
    source = _anchors_by_number(source_text)
    for number, anchors in _anchors_by_number(statement).items():
        near = source.get(number, set())
        for anchor in anchors - _RESEARCH_VERBS:
            if anchor not in near and any(
                anchor in words for other, words in source.items() if other != number
            ):
                return False
    return True


_LOWER_BOUND = r"at least|no fewer than|no less than|more than|greater than|over|above|exceeding|minimum of|min of"
_UPPER_BOUND = r"at most|no more than|up to|fewer than|less than|under|below|maximum of|max of"
_BOUND_NUMBER = re.compile(
    rf"(?:(?P<lo>\b(?:{_LOWER_BOUND})|(?<![-=<>])(?:>=|>|≥))|(?P<hi>\b(?:{_UPPER_BOUND})|(?<![-=<>])(?:<=|<|≤)))?\s*[$€£]?\s*"
    r"(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)"
)


def _bound_kinds(text: str) -> dict[str, set[str]]:
    """For each number: which of 'lo' (at least), 'hi' (at most) or 'none'
    (stated plainly) it is written with."""
    kinds: dict[str, set[str]] = {}
    for m in _BOUND_NUMBER.finditer(_strip_cite_noise(text)):
        kind = "lo" if m.group("lo") else "hi" if m.group("hi") else "none"
        kinds.setdefault(_canon_number(m.group("num")), set()).add(kind)
    return kinds


def _bounds_ok(statement: str, source_text: str) -> bool:
    """'at most 40' must not become '40', 'at least 40' or 'over 40' must
    not become 'under 40': a bound on a number is part of the fact."""
    source = _bound_kinds(source_text)
    # "from 27% up to 78%" is a range, not a limit.
    statement = re.sub(
        r"(\bfrom\b(?:[^.;]|\.(?=\d)){1,80}?)\bup to\b", r"\1to", statement, flags=re.I
    )
    for number, kinds in _bound_kinds(statement).items():
        have = source.get(number)
        if have and not kinds <= have:
            return False
    return True


_UNIT_NUMBER = re.compile(
    r"([$€£])?\s?(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)(\s?%|\s?percent\b|\s?per cent\b)?"
)


def _units(text: str) -> set[tuple[str, str]]:
    """(number, unit) pairs where unit is '%', a currency sign or ''."""
    found = set()
    for m in _UNIT_NUMBER.finditer(_strip_cite_noise(text)):
        unit = "%" if m.group(3) else (m.group(1) or "")
        found.add((_canon_number(m.group(2)), unit))
    return found


def _units_ok(statement: str, source_text: str) -> bool:
    """A number the claim gives as a percentage or an amount of money must
    be printed that way in the source ('5%' cannot ride on '5 million')."""
    source = _units(source_text)
    return all(
        unit == "" or (num, unit) in source for num, unit in _units(statement)
    )


_MULTIPLIER = re.compile(
    r"(?<![\w.])(\d+(?:\.\d+)?|\.\d+)(?:\s?(?:times|-?fold)\b|\s?[x\u00d7](?![\w]))", re.I
)


def _multiplier_ok(statement: str, source_text: str) -> bool:
    """'3 times higher' cannot ride on '3 percent higher': a multiplier
    (times, -fold, x) in the claim must be printed as one in the source."""
    claimed = {_canon_number(n) for n in _MULTIPLIER.findall(_strip_cite_noise(statement))}
    if not claimed:
        return True
    have = {_canon_number(n) for n in _MULTIPLIER.findall(_strip_cite_noise(source_text))}
    return claimed <= have


_MAGNITUDE = re.compile(
    r"\b(doubl\w*|tripl\w*|quadrupl\w*|halv\w*|twice|thrice|(?:two|three|four|five|ten)-?fold)\b", re.I
)
_MAGNITUDE_SOURCE_OK = re.compile(
    r"\b(?:doubl\w*|tripl\w*|quadrupl\w*|halv\w*|twice|thrice|half|(?:two|three|four|five|ten)-?fold"
    r"|\d+(?:\.\d+)?\s?(?:times|-?fold)|\d+(?:\.\d+)?\s?[x\u00d7])(?!\w)|\b(?:100|200|300|50)\s?(?:%|percent)",
    re.I,
)


def _magnitude_ok(statement: str, source_text: str) -> bool:
    """'doubled' / 'halved' / 'twofold' is a precise size claim: it cannot
    ride on a source that only says 'increased'. The source must itself use
    a magnitude word, a multiplier, or a matching round percentage."""
    if not _MAGNITUDE.search(statement):
        return True
    return bool(_MAGNITUDE_SOURCE_OK.search(source_text))


_POINTS = re.compile(
    r"(?<![\w.])(\d+(?:\.\d+)?|\.\d+)\s?(?:percentage[ -]points?|percent(?:age)? points?|pp|points?)\b",
    re.I,
)


_TO_BY = re.compile(r"\b(to|by)\s+(?:[$€£]\s?)?(\d+(?:,\d{3})*(?:\.\d+)?|\.\d+)", re.I)


_FROM_NUM = re.compile(r"\bfrom\s+(?:[$€£]\s?)?(\d+(?:,\d{3})*(?:\.\d+)?|\.\d+)", re.I)


def _to_by_ok(statement: str, source_text: str) -> bool:
    """'fell to 5' (a level) cannot ride on 'fell by 5' (a change), or the
    reverse: if the claim says 'to N'/'by N' and the source only has N after
    the other word, the claim is a different statement."""
    def pairs(text: str) -> set[tuple[str, str]]:
        return {(w.lower(), _canon_number(n)) for w, n in _TO_BY.findall(_strip_cite_noise(text))}

    have = pairs(source_text)
    for word, num in pairs(statement):
        other = "by" if word == "to" else "to"
        if (word, num) not in have and (other, num) in have:
            return False
    # 'fell to 3%' cannot ride on 'fell from 3% to 2%': 3 is where it started.
    starts = {_canon_number(n) for n in _FROM_NUM.findall(_strip_cite_noise(source_text))}
    for word, num in pairs(statement):
        if word == "to" and ("to", num) not in have and num in starts:
            return False
    return True


def _points_ok(statement: str, source_text: str) -> bool:
    """'improved by 5 points' cannot ride on 'improved by 5%': a relative
    gain and a gain in percentage points are different claims."""
    claimed = {_canon_number(n) for n in _POINTS.findall(_strip_cite_noise(statement))}
    if not claimed:
        return True
    have = {_canon_number(n) for n in _POINTS.findall(_strip_cite_noise(source_text))}
    return all(n in have or (n, "%") not in _units(source_text) for n in claimed)


_UNIT_WORDS = {
    "second", "seconds", "minute", "minutes", "hour", "hours", "day", "days",
    "week", "weeks", "month", "months", "year", "years", "ms", "mg", "kg",
    "g", "km", "m", "cm", "mm", "gb", "mb", "kb", "tb", "hz", "khz", "mhz",
    "ghz", "epoch", "epochs", "participants", "patients", "samples",
    "lb", "lbs", "pound", "pounds", "oz", "ounce", "ounces", "mi", "mile",
    "miles", "ft", "feet", "foot", "inch", "inches", "mph", "kph",
    "kilogram", "kilograms", "gram", "grams", "kilometer", "kilometers",
    "kilometre", "kilometres", "meter", "meters", "metre", "metres",
}
# Spellings of the same unit, so '5 kg' still matches '5 kilograms'.
_UNIT_ALIASES = {
    "kilogram": "kg", "kilograms": "kg", "gram": "g", "grams": "g",
    "kilometer": "km", "kilometers": "km", "kilometre": "km",
    "kilometres": "km", "meter": "m", "meters": "m", "metre": "m",
    "metres": "m", "pound": "lb", "pounds": "lb", "lbs": "lb",
    "ounce": "oz", "ounces": "oz", "mile": "mi", "miles": "mi",
    "inch": "in", "inches": "in", "foot": "ft", "feet": "ft",
}
_NUMBER_UNIT_WORD = re.compile(
    r"(?<![\w.])(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)\s?([A-Za-z]+)"
)


def _unit_words(text: str) -> dict[str, set[str]]:
    found: dict[str, set[str]] = {}
    for m in _NUMBER_UNIT_WORD.finditer(_strip_cite_noise(text)):
        word = m.group(2).lower()
        if word in _UNIT_WORDS:
            word = _UNIT_ALIASES.get(word, word)
            found.setdefault(_canon_number(m.group(1)), set()).add(word)
    return found


_DATA_NOUNS = {
    "image", "images", "trial", "trials", "item", "items", "token", "tokens",
    "sentence", "sentences", "document", "documents", "word", "words",
    "frame", "frames", "question", "questions", "query", "queries",
    "example", "examples", "pixel", "pixels", "record", "records",
    "paper", "papers", "article", "articles", "sample", "samples",
}
_PERSON_UNITS = {"participants", "patients"}


def _people_vs_data_ok(statement: str, source_text: str) -> bool:
    """'500 participants' cannot ride on '500 images': a head-count claim
    needs the source not to label that number with a data item."""
    source = _next_nouns(source_text)
    for num, words in _unit_words(statement).items():
        if words & _PERSON_UNITS and source.get(num, set()) & _DATA_NOUNS:
            return False
    return True


def _unit_words_ok(statement: str, source_text: str) -> bool:
    """'3 hours' cannot ride on '3 days': when the source gives a number a
    unit word, the claim must use one of the source's unit words for it."""
    if not _people_vs_data_ok(statement, source_text):
        return False
    source = _unit_words(source_text)
    source_units = _units(source_text)
    return all(
        words & source[num] if num in source
        # '30 mg' cannot ride on '30%': the source only has it as a percentage
        else not ((num, "%") in source_units and (num, "") not in source_units)
        for num, words in _unit_words(statement).items()
    )


_METRICS = {
    "accuracy": "accuracy", "precision": "precision", "recall": "recall",
    "sensitivity": "recall", "specificity": "specificity", "f1": "f1",
    "auc": "auc", "rmse": "rmse", "mae": "mae", "mse": "mse", "bleu": "bleu",
    "rouge": "rouge", "perplexity": "perplexity",
}


_RATE_KIND = re.compile(r"\b([a-z]{4,})[ -](?:rate|rates|ratio)\b")
_RATE_FILLER = {
    "that", "this", "with", "than", "their", "overall", "average", "mean",
    "base", "growth", "were", "which", "also", "high", "higher", "lower",
}


def _metrics_ok(statement: str, source_text: str) -> bool:
    """'92% accuracy' cannot ride on '92% recall': when the claim has a
    number, every metric it names must be a metric the source names."""
    if not numbers_in(statement):
        return True
    found = lambda t: {_METRICS[w] for w in _WORD.findall(normalise(t)) if w in _METRICS}
    if not found(statement) <= found(source_text):
        return False
    # '5% error rate' cannot ride on '5% dropout rate': the word naming the
    # kind of rate must appear in the paper.
    source_words = set(_WORD.findall(normalise(source_text)))
    for m in _RATE_KIND.finditer(normalise(statement)):
        kind = m.group(1)
        if kind in _RATE_FILLER or kind in source_words or _root_in(kind, source_words):
            continue
        return False
    return True


def _swapped_head_ok(statement: str, source_text: str) -> bool:
    """'reduced mortality by 20%' cannot ride on 'reduced hospital stays by
    20%': when the word right before a number is nowhere in the paper, and
    the paper ties that number to words the claim lacks, the claim swapped
    the thing measured."""
    source = _anchors_by_number(source_text)
    source_words = content_words(source_text)
    for clause in _clauses(_strip_cite_noise(_MATH.sub(" ", str(statement)))):
        last: set[str] = set()
        statement_words = content_words(clause)
        for token in _BINDING_TOKEN.findall(clause):
            if not _IS_NUMBER.match(token):
                found = _anchor_words(token)
                last = found or last
                continue
            near = source.get(_canon_number(token))
            if near and last and not last & source_words and near - statement_words:
                return False
            last = set()
    return True


_NUMBER_WORDS = {
    "two": "2", "three": "3", "four": "4", "five": "5", "six": "6", "seven": "7",
    "eight": "8", "nine": "9", "ten": "10", "eleven": "11", "twelve": "12",
    "twenty": "20", "thirty": "30", "forty": "40", "fifty": "50", "hundred": "100",
}


def _number_words_ok(statement: str, source_text: str) -> bool:
    """A spelled-out count ('three countries') must be in the source, as a
    word or as digits: 'three' must not ride on a source that says 'two'."""
    source_norm = normalise(source_text)
    source_words = set(_WORD.findall(source_norm))
    source_nums = numbers_in(source_text)
    for word in _WORD.findall(normalise(_strip_cite_noise(statement))):
        digit = _NUMBER_WORDS.get(word)
        if digit and word not in source_words and digit not in source_nums:
            return False
    return True


_AGAINST = re.compile(r"\bagainst\s+((?:[\w-]+\s+){0,2}[\w-]+)", re.I)


def _against_ok(statement: str, source_text: str) -> bool:
    """'90% effective against severe disease' cannot ride on '...against
    mild disease': when the paper names what the result holds against,
    the claim's first word after 'against' must be one of the paper's."""
    theirs = _AGAINST.findall(normalise(source_text))
    if not theirs:
        return True
    source_words = content_words(source_text)
    for phrase in _AGAINST.findall(normalise(statement)):
        words = [w for w in _WORD.findall(phrase) if content_words(w)]
        if words and not content_words(words[0]) <= source_words:
            return False
    return True


def _needs_digitizing(statement: str, source_text: str) -> bool:
    """True when the claim has a digit the source only spells out."""
    return bool(numbers_in(statement) - numbers_in(source_text))


def _digitize_words(text: str) -> str:
    """Spell 'three hospitals' in the source as '3 hospitals', so a claim
    that says '3 hospitals' is checked against it like any other number."""
    # compounds ('twenty-five', 'two hundred') are left alone: digitizing
    # them piecemeal would let '20' or '100' ride on the wrong number
    names = "|".join(_NUMBER_WORDS)
    pattern = re.compile(rf"(?<![\w-])(?:{names})(?![\w-])", re.I)
    parts = re.split(r"(\s+)", text)
    out = []
    for i, part in enumerate(parts):
        m = pattern.fullmatch(part.strip(".,;:!?)(")) if part.strip() else None
        near = [parts[j].strip(".,;:!?)(").lower() for j in (i - 2, i + 2) if 0 <= j < len(parts)]
        if m and not any(n in _NUMBER_WORDS for n in near) and part.isalpha():
            part = _NUMBER_WORDS[part.lower()]
        out.append(part)
    return "".join(out)


_LABEL_NUM = re.compile(
    r"\b(?P<kind>group|arm|condition|cohort|model|method|system|variant|class|algorithm)\s+"
    r"(?P<label>[A-Z]|[0-9]|I{1,3}|IV)\b[^\d]{0,30}?(?P<num>\d+(?:\.\d+)?)",
    re.IGNORECASE,
)
_NUM_YEAR = re.compile(
    r"(?P<num>\d+(?:\.\d+)?)\s*%?[^\d;]{0,25}?\b(?:in|during|by|of)\s+(?P<year>(?:19|20)\d\d)\b"
)
_YEAR_NUM = re.compile(
    r"\b(?:in|during|by)\s+(?P<year>(?:19|20)\d\d)\b[^\d;]{0,25}?(?P<num>\d+(?:\.\d+)?)"
)


def _pair_set(text: str) -> set[tuple[str, str]]:
    pairs: set[tuple[str, str]] = set()
    for clause in _clauses(_strip_cite_noise(str(text))):
        for m in _LABEL_NUM.finditer(clause):
            pairs.add((m["kind"].lower() + " " + m["label"].upper(), _canon_number(m["num"])))
        for m in _NUM_YEAR.finditer(clause):
            pairs.add(("year " + m["year"], _canon_number(m["num"])))
        for m in _YEAR_NUM.finditer(clause):
            pairs.add(("year " + m["year"], _canon_number(m["num"])))
    return pairs


def _pairs_ok(statement: str, source_text: str) -> bool:
    """'group A scored 80' cannot ride on 'group A scored 60, group B 80',
    and '85% in 2019' not on '85% in 2021; in 2019 it was 70%': when the
    paper pairs a label (or year) with other numbers only, a claim that
    pairs it with this number is a swap."""
    theirs = _pair_set(source_text)
    for label, number in _pair_set(statement) - theirs:
        if any(l == label for l, _ in theirs) and any(n == number for _, n in theirs):
            return False
    return True


# How sure the model (entail.py) must be to accept a statement: normally, and
# when the statement is the source with one word replaced or the same words in
# another order. Those are either honest rewording or the most convincing kinds
# of mistake ("job satisfaction" -> "job performance", "teachers did better than
# students" -> "students did better than teachers"). See benchmark/README.md.
MODEL_SURE = 0.85
MODEL_VERY_SURE = 0.985
MODEL_CONTRADICTS = 0.9


def supported(statement: str, sources: list[str], min_overlap: float = 0.6, judge=None) -> bool:
    """True only if the statement is proven by the sources.

    With a judge (entail.Judge) the model decides whether the statement
    follows from a sentence of the sources, and the rules that catch what the
    model misses can still say no to that sentence. Without a judge, all the
    rules must agree.
    """
    if judge is None:
        return _rules_accept(statement, " ".join(str(s) for s in sources), min_overlap)
    premises, nearest = _premises(statement, sources)
    if len(sources) == 1:
        return _follows(statement, premises, nearest, judge)
    # Several papers: one of them may prove it alone, unless another one's nearest
    # sentence says the opposite. Together they must leave no doubt, because a
    # joined text can hide who found what.
    alone = [_follows(statement, *_premises(statement, [s]), judge) for s in sources]
    against = [judge(s, statement)[1] > MODEL_CONTRADICTS for s in nearest]
    if any(against):
        return False
    if any(alone):
        return True
    joined = premises[0] if premises else ""
    return judge(joined, statement)[0] > MODEL_VERY_SURE and not _vetoed(statement, joined)


def _follows(statement: str, premises: list[str], nearest: list[str], judge) -> bool:
    """Does the statement follow from one of the premises? nearest is the sentence
    it was most likely taken from."""
    close = [s for s in nearest if _close_copy(statement, s)]
    if close:
        premises = close  # only the sentence it came from can justify the change
    sure = MODEL_VERY_SURE if close else MODEL_SURE
    for premise in premises:
        follows, contradicts = judge(premise, statement)
        if follows > sure:
            return not _vetoed(statement, premise)
        # The sentence it is taken from says the opposite: joining that with
        # another sentence must not hide it.
        if contradicts > MODEL_CONTRADICTS and premise in nearest:
            return False
    return False


def _stems(text: str) -> list[str]:
    return [w[:5] for w in _content_words_in_order(bare_statement(text))]


def _close_copy(statement: str, premise: str) -> bool:
    return _word_replaced(statement, premise) or _reordered(statement, premise)


def _reordered(statement: str, premise: str) -> bool:
    """Only words of the premise, but not in its order: roles may be swapped."""
    mine, theirs = _stems(statement), _stems(premise)
    return set(mine) <= set(theirs) and not _is_subsequence(mine, theirs)


def _word_replaced(statement: str, premise: str) -> bool:
    """The same sentence, except that one content word, or the word it starts
    with ("Dropout improved..." -> "Adam improved..."), is another one."""
    mine, theirs = _stems(statement), _stems(premise)
    if not mine or not theirs:
        return False
    new, gone = set(mine) - set(theirs), set(theirs) - set(mine)
    return len(new) == 1 and (len(gone) == 1 or (mine[0] in new and theirs[0] in gone))


def _premises(statement: str, sources: list[str]) -> tuple[list[str], list[str]]:
    """What to show the model, and which of these is the nearest sentence of
    each source: the sentences most like the statement, alone and joined,
    because it judges one or two sentences far better than a whole passage."""
    words = content_words(_BRACKET_CITE.sub(" ", statement))
    out, best_of_each = [], []
    for source in sources:
        text = re.sub(r"(?<=[a-z])[-\u00ad\ufffe]\s*\n\s*(?=[a-z])", "", str(source))
        sentences = _split_sentences(" ".join(text.split()))
        ranked = sorted(
            range(len(sentences)),
            key=lambda i: -len(words & content_words(sentences[i])),
        )[:3]
        if not ranked:
            continue
        best_of_each.append(sentences[ranked[0]])
        out.extend(sentences[i] for i in ranked)
        for size in range(2, len(ranked) + 1):
            out.append(" ".join(sentences[i] for i in sorted(ranked[:size])))
    if len(best_of_each) > 1:
        out.insert(0, " ".join(best_of_each))
    return out, best_of_each


_NEAR_NEGATORS = {"rarely", "seldom", "hardly", "barely", "scarcely"}


def _vetoed(statement: str, source_text: str) -> bool:
    """True when a rule the model can't replace says no: numbers and units,
    quoted words, how sure the paper is, cause, scope and conditions."""
    if _needs_digitizing(statement, source_text):
        source_text = _digitize_words(source_text)
    if not numbers_in(statement) <= numbers_in(source_text):
        return True
    if not all(rule(statement, source_text) for rule in (
        _number_words_ok, _numbers_bound, _units_ok, _multiplier_ok, _magnitude_ok,
        _bounds_ok, _trailing_bound, _number_direction_ok, _direction_bound_ok,
        _next_noun_ok, _elided_clause_ok, _unit_words_ok, _metrics_ok, _points_ok,
        _to_by_ok, _against_ok, _pairs_ok, _fractions_ok, _labelled_ok,
        _strong_ok, _period_ok,
    )):
        return True
    source_norm = normalise(source_text)
    if any(
        normalise(next(g for g in match.groups() if g is not None)) not in source_norm
        for match in _DOUBLE_QUOTE.finditer(statement)
    ):
        return True
    words = content_words(_BRACKET_CITE.sub(" ", _PAGE_CITE.sub(" ", statement)))
    best = _closest_sentence(words, source_text) if words else None
    if best is None:
        return bool(words)  # nothing in the source to compare the words with
    if (set(_WORD.findall(normalise(best))) & _NEAR_NEGATORS) and not has_negation(statement):
        return True  # "barely reduced" is not "reduced"
    if malay.is_malay(best) and has_negation(best) != has_negation(statement):
        return True  # the model reads "not" well in English only
    return not (
        all(rule(statement, best) for rule in (
            _verb_direction_ok, _roles_ok, _polarity_ok, _opposites_ok,
            _certainty_ok, _advice_ok, _scope_ok, _condition_ok,
        ))
        and _negated_sibling_ok(statement, words, best, source_text)
        and _hedged_sibling_ok(statement, words, best, source_text)
    )


def _rules_accept(statement: str, source_text: str, min_overlap: float) -> bool:
    """Every rule, for when the model is not available: the source has the
    statement's numbers, quoted phrases and most of its content words."""
    if _needs_digitizing(statement, source_text):
        source_text = _digitize_words(source_text)
    if not numbers_in(statement) <= numbers_in(source_text):
        return False
    if not _number_words_ok(statement, source_text):
        return False
    if not _numbers_bound(statement, source_text) or not _units_ok(statement, source_text):
        return False
    if not _multiplier_ok(statement, source_text) or not _magnitude_ok(statement, source_text):
        return False
    if not _swapped_head_ok(statement, source_text) or not _bounds_ok(statement, source_text):
        return False
    if not _trailing_bound(statement, source_text) or not _number_direction_ok(statement, source_text):
        return False
    if not _direction_bound_ok(statement, source_text):
        return False
    if not _next_noun_ok(statement, source_text) or not _elided_clause_ok(statement, source_text):
        return False
    if not _unit_words_ok(statement, source_text) or not _metrics_ok(statement, source_text):
        return False
    if not _points_ok(statement, source_text) or not _to_by_ok(statement, source_text):
        return False
    if not _against_ok(statement, source_text) or not _pairs_ok(statement, source_text):
        return False
    if not _fractions_ok(statement, source_text) or not _labelled_ok(statement, source_text):
        return False
    source_norm = normalise(source_text)
    # "both" must not ride on "one group but not the other".
    if (re.search(r"\bboth\b", normalise(statement))
            and re.search(r"\bbut not (?:in )?the other\b", source_norm)):
        return False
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
    if best is not None and (
        has_negation(statement) != has_negation(best)
        or not _direction_ok(statement, best)
        or not _verb_direction_ok(statement, best)
        or not _roles_ok(statement, best)
        or not _polarity_ok(statement, best)
        or not _opposites_ok(statement, best)
        or not _certainty_ok(statement, best)
        or not _scope_ok(statement, best)
        or not _condition_ok(statement, best)
        or not _negated_sibling_ok(statement, words, best, source_text)
        or not _hedged_sibling_ok(statement, words, best, source_text)
    ):
        return False
    # Superlatives ("best", "all") and names ("Adam", "CIFAR-10") must be
    # the paper's words, not the model's.
    return (_strong_ok(statement, source_text) and _names_ok(statement, source_text)
            and _period_ok(statement, source_text))


def _closest_sentence(words: set, source_text: str) -> str | None:
    """The source clause sharing most words with the statement: 'reduced
    mortality but did not change readmissions' is two clauses."""
    best, best_score = None, 0
    clauses = _source_clauses(source_text)
    for sentence in clauses:
        score = len(words & content_words(sentence))
        if score > best_score:
            best, best_score = sentence, score
    return best


def _negated_sibling_ok(statement: str, words: set, best: str, source_text: str) -> bool:
    """'in mice and humans' must not ride on 'in mice but not in humans':
    a word found only in a negated neighbouring clause is a flip."""
    if has_negation(statement):
        return True
    own = content_words(best)
    for clause in _source_clauses(source_text):
        if clause != best and has_negation(clause) and not has_negation(best):
            if (words & content_words(clause)) - own:
                return False
    return True


def _hedged_sibling_ok(statement: str, words: set, best: str, source_text: str) -> bool:
    """'the intervention led to X' must not ride on 'X was observed; the
    intervention may have contributed': a word found only in a hedged
    neighbouring clause drags its hedge along."""
    if set(_WORD.findall(normalise(statement))) & _HEDGES:
        return True
    own = content_words(best)
    for clause in _source_clauses(source_text):
        if clause != best and set(_WORD.findall(normalise(clause))) & _HEDGES:
            if (words & content_words(clause)) - own:
                return False
    return True


_FRACTIONS = {"half": "50", "third": "33", "quarter": "25", "fifth": "20", "tenth": "10"}


def _fractions_ok(statement: str, source_text: str) -> bool:
    """'by half' must not ride on 'by a third': a fraction word in the
    claim must be in the source, as a word or as its percentage."""
    src_words = set(_WORD.findall(normalise(source_text)))
    src_nums = numbers_in(source_text)
    for word in set(_WORD.findall(normalise(statement))) & set(_FRACTIONS):
        if word not in src_words and word + "s" not in src_words and _FRACTIONS[word] not in src_nums:
            return False
    return True


def _source_clauses(source_text: str) -> list[str]:
    return [
        part.strip()
        for sentence in _split_sentences(re.sub(r"\s+", " ", source_text))
        for part in re.split(r",?\s(?:while|whereas|but)\s|;\s", sentence)
        if part.strip()
    ]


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
    head_raw = " \n".join(str(t) for _, t in page_texts[:2])
    head_raw = re.split(r"\n\s*(?:references|bibliography)\s*\n", head_raw, maxsplit=1, flags=re.I)[0]
    head = normalise(head_raw)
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
    # Only the paper's own header counts: a DOI printed in its reference
    # list belongs to another paper.
    doi_ok = bool(doi_chars) and re.search(
        r"(?<![\w.])" + r"\s?".join(re.escape(c) for c in doi_chars) + r"(?![\w/-]|\.\w)", head
    )
    out["DOI"] = doi if doi_ok else ""
    return out


def _content_words_in_order(text: str) -> list[str]:
    words = []
    for match in _WORD.finditer(normalise(_MATH.sub(" ", str(text)))):
        word = match.group(0)
        if len(word) < 4 or word in _STOPWORDS:
            continue
        if word.endswith("s") and len(word) > 4:
            word = word[:-1]
        words.append(word)
    return words


def _subject_in_quote(claim: str, quote: str) -> bool:
    """One of the claim's first two content words (its subject) must be in
    the quote, so 'batch normalisation' cannot replace 'dropout'."""
    claim_words = _content_words_in_order(claim)
    if not claim_words:
        return True
    quote_words = content_words(quote)
    return any(word in quote_words for word in claim_words[:2])


def _negated_by_context(claim: str, quote: str, page_texts, page) -> bool:
    """'X improved Y' quoted out of 'The authors did not find that X
    improved Y': the words before the quote in its sentence negate it."""
    text = normalise(dict(page_texts).get(page, ""))
    at = text.find(normalise(quote))
    if at <= 0:
        return False
    before = re.split(r"[.!?]\s", text[:at])[-1]
    before = " ".join(before.split()[-12:])
    return has_negation(before) and has_negation(claim) == has_negation(quote)


def follows_in_context(claim: str, sentence: str, before: str, judge) -> bool:
    """Does the claim follow from the sentence? If it names what the sentence calls
    "it", the sentence before tells; that one can explain the claim but never
    prove it."""
    premises = [sentence]
    words = content_words(claim)
    if before and len(words & content_words(sentence)) >= len(words) / 2:
        premises.append(f"{before} {sentence}")
    return _follows(claim, premises, [sentence], judge)


def _claim_ok(claim: str, quote: str, page_texts, page: int, judge) -> bool:
    if _negated_by_context(claim, quote, page_texts, page):
        return False
    if judge is None:
        return (
            supported(claim, [quote], min_overlap=0.5)
            # numbers in the same order as the quote: no swapped values
            and _is_subsequence(numbers_list(claim), numbers_list(quote))
            # the claim's subject must be the quote's subject
            and _subject_in_quote(claim, quote)
        )
    around = sentence_around(page_around(page_texts, page, quote), quote)
    if around is None:
        return supported(claim, [quote], judge=judge)
    # Always the whole sentence: "aspirin reduces mortality" may go on with
    # "remains untested".
    return follows_in_context(claim, around[0], around[1], judge)


def _proven_items(value, page_texts, judge, quote_instead: bool) -> tuple[list[dict], int]:
    """(entries to show for one column, number left out)."""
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
        entry = {"claim": claim.strip(), "quote": quote.strip(), "page": found}
        if found is None or not _claim_ok(claim, quote, page_texts, found, judge):
            words = None
            if quote_instead and found is not None:
                words = own_words(page_around(page_texts, found, quote), quote)
            if words is None:
                dropped += 1
                continue
            entry.update(claim=f"“{words}”", quote=words, own_words=True)
        key = normalise(entry["claim"])
        if key in seen:
            continue
        seen.add(key)
        kept.append(entry)
    return kept, dropped


def _cell(kept: list[dict], dropped: int, when_empty: str) -> str:
    """The matrix cell: every statement with its page."""
    if kept:
        parts = []
        for entry in kept:
            claim = re.sub(r"\.”$", "”", entry["claim"].rstrip())
            stop = claim[-1] if claim[-1] in ".!?" else "."
            claim = claim[:-1] if claim[-1] in ".!?" else claim
            parts.append(f"{claim} (p. {entry['page']}){stop}")
        return " ".join(parts)
    # If something was claimed but couldn't be proven, don't say the authors
    # are silent.
    return NOT_VERIFIED if dropped else when_empty


def verify_columns(
    raw: dict, names, page_texts: list[tuple[int, str]], judge=None, quote_instead: bool = False
) -> tuple[dict, dict, dict]:
    """The visitor's own columns, checked like the fixed ones."""
    raw = {str(k).strip().casefold(): v for k, v in raw.items()} if isinstance(raw, dict) else {}
    fields, evidence, removed = {}, {}, {}
    for name in names:
        if name.casefold() not in raw:
            fields[name], evidence[name] = "", []  # not answered, which isn't "not found"
            continue
        evidence[name], dropped = _proven_items(
            raw[name.casefold()], page_texts, judge, quote_instead
        )
        fields[name] = _cell(evidence[name], dropped, NOT_IN_PAPER)
        if dropped:
            removed[name] = dropped
    return fields, evidence, removed


def verify_extraction(
    raw: dict,
    page_texts: list[tuple[int, str]],
    trusted: dict | None = None,
    judge=None,
    quote_instead: bool = False,
) -> tuple[dict, dict, dict]:
    """-> (fields, evidence {field: [claim, quote, page]}, removed {field: n}).

    A summary claim survives only if its quote is in the paper and the claim
    follows from it. With quote_instead, a claim that can't be proven is
    replaced by the paper's own sentence, in quotation marks, when its quote is
    really there. Cells get the verified page.
    """
    raw = raw if isinstance(raw, dict) else {}
    fields = _metadata(raw, page_texts)
    evidence, removed = {}, {}
    for field in SUMMARY_FIELDS:
        evidence[field], dropped = _proven_items(raw.get(field), page_texts, judge, quote_instead)
        when_empty = NOT_FOUND if field in ("Methodology", "Results") else NOT_STATED
        fields[field] = _cell(evidence[field], dropped, when_empty)
        if dropped:
            removed[field] = dropped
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
    protected = re.sub(r"\b([A-Z])\.(?=\s+[a-z])", "\\1\x00", protected)  # "B. subtilis"
    return [p.replace("\x00", ".").strip() for p in _SENTENCE_END.split(protected) if p.strip()]


_TRAILING_LABELS = re.compile(
    r"([.!?])[ \t]+((?:\[[ES]\d+(?:\s*,\s*[ES]\d+)*\][ \t]*)+)(?=$|[ \t]+[A-Z*\-])"
)


def _labels_before_stop(line: str) -> str:
    """'... sentence. [E1]' -> '... sentence [E1].' so the cite stays with it."""
    return _TRAILING_LABELS.sub(lambda m: " " + m.group(2).strip() + m.group(1), line)


_CMP_MORE = {"more", "larger", "greater", "higher", "bigger"}
_CMP_NOUN = re.compile(r"\b(more|larger|greater|higher|bigger|fewer|smaller|lower|less)\s+([a-z]{3,})\b[^.]*?\bthan\b")


def _cross_label_comparison_ok(plain: str, sources: list[str]) -> bool:
    """'A enrolled more patients than B [E1, E2]' must match the counts the
    two cited papers give ("80 patients" vs "90 patients"), in citing order."""
    if len(sources) != 2 or numbers_in(plain):
        return True
    m = _CMP_NOUN.search(normalise(plain))
    if not m:
        return True
    noun = re.escape(m.group(2))
    counts = []
    for source in sources:
        hit = re.search(r"(\d[\d,]*(?:\.\d+)?)\s+(?:[a-z]+\s+)?" + noun, normalise(source))
        if not hit:
            return True
        counts.append(float(hit.group(1).replace(",", "")))
    if counts[0] == counts[1]:
        return False
    return (counts[0] > counts[1]) == (m.group(1) in _CMP_MORE)


_CONTRAST = re.compile(r"\b(?:but|whereas|while|however|although|though|yet|unlike|differ\w*|mixed|conflict\w*|contrast\w*|disagree\w*|inconsistent)\b")


def _labels_agree_ok(plain: str, sources: list[str]) -> bool:
    """'The drug reduced pain [E1, E2]' must not hide that E2 says it did
    NOT: when one cited paper talks about the same thing with the opposite
    polarity, the sentence has to say the papers differ."""
    if len(sources) < 2 or _CONTRAST.search(normalise(plain)):
        return True
    words = content_words(_BRACKET_CITE.sub(" ", _PAGE_CITE.sub(" ", plain)))
    for source in sources:
        best = _closest_sentence(words, source)
        if best is None:
            continue
        mine, theirs = _negated_words(plain), _negated_words(best)
        if has_negation(plain) != has_negation(best) or mine or theirs:
            if any(_same_stem(w, words) for w in theirs - mine) and not has_negation(plain):
                return False
            if any(_same_stem(w, content_words(best)) for w in mine) and not has_negation(best):
                return False
    return True


def _same_stem(word: str, words: set[str]) -> bool:
    return any(word[:5] == w[:5] for w in words)


def _negated_words(text: str) -> set[str]:
    """Content words within three words after a negation: 'did not reduce
    pain in 200 patients' -> reduce, pain, patients."""
    tokens = _WORD.findall(normalise(text))
    out: set[str] = set()
    for i, tok in enumerate(tokens):
        if tok in _NEGATIONS:
            out |= content_words(" ".join(tokens[i + 1:i + 4]))
    return out


def _statement_ok(statement: str, label_texts: dict, judge=None) -> bool:
    labels = []
    for group in _LABEL_GROUP.findall(statement):
        labels.extend(_LABEL.findall(group))
    known = [label for label in dict.fromkeys(labels) if label in label_texts]
    if not known:
        return False
    sources = [label_texts[label] for label in known]
    plain = _LABEL_GROUP.sub(" ", statement)
    if not supported(plain, sources, judge=judge):
        return False
    if not _cross_label_comparison_ok(plain, sources):
        return False
    if not _labels_agree_ok(plain, sources):
        return False
    # With several labels, the statement's numbers must appear in the
    # sources in the order the labels are cited: 80/90 can't swap papers.
    if len(known) > 1 and not _is_subsequence(
        numbers_list(plain), numbers_list(" ".join(sources))
    ):
        return False
    return True


def _needs_check(sentence: str) -> bool:
    """Anything with a content word or a number must be proven. Short
    connective fragments ('In short:') are dropped rather than shown."""
    plain = _LABEL_GROUP.sub(" ", sentence).strip()
    if content_words(plain) or numbers_in(plain):
        return True
    # "It can fly." is a claim made of short words; "In short:" is not.
    return not (plain.endswith(":") and _word_count(plain) <= 4)


def _structure_ok(line: str, all_numbers: set) -> bool:
    """Headings, bold labels and maths are kept, but may not carry a number
    that none of the cited material has."""
    return numbers_in(_LABEL_GROUP.sub(" ", line)) <= all_numbers


def _own_words_instead(sentence: str, label_texts: dict[str, str]) -> str | None:
    """The sentence of the cited passage that says it, as a quotation, for a
    chat sentence that can't be proven. Only from PDF passages ([E1]): paper
    summaries ([S1]) are not the paper's own words."""
    labels = [x for group in _LABEL_GROUP.findall(sentence) for x in _LABEL.findall(group)]
    labels = [x for x in dict.fromkeys(labels) if x in label_texts and x.startswith("E")]
    words = content_words(_LABEL_GROUP.sub(" ", sentence))
    if len(labels) != 1 or not words:
        return None
    _, nearest = _premises(_LABEL_GROUP.sub(" ", sentence), [label_texts[labels[0]]])
    if not nearest or len(words & content_words(nearest[0])) < 0.6 * len(words):
        return None
    shown = own_words(label_texts[labels[0]], nearest[0])
    return None if shown is None else f"“{shown.rstrip('.')}” [{labels[0]}]."


_PAPER_PREFIX = re.compile(r"^(?:paper|study|no\.?)?\s*\d{0,3}\s*[:.,-]*\s*")
_YEAR_AFTER = re.compile(r"\s*\((\d{4})\)\s*:?$")


def _names_a_paper(text: str, label_texts: dict[str, str]) -> bool:
    """'Paper 2: Attention Is All You Need (2017)' says nothing that needs proof.
    It must be the whole title (or all of it before the colon), word for word,
    and the right year: leaving out a "not" would make it a finding."""
    name = _PAPER_PREFIX.sub("", normalise(text), count=1)
    year = _YEAR_AFTER.search(name)
    name = _YEAR_AFTER.sub("", name).strip()
    for label, summary in label_texts.items():
        first_line = normalise(summary.split("\n", 1)[0])
        title_year = _YEAR_AFTER.search(first_line)
        title = _YEAR_AFTER.sub("", first_line).strip()
        if label.startswith("S") and name and name in (title, title.split(":")[0].strip()):
            return year is None or (title_year is not None and year.group(1) == title_year.group(1))
    return False


def verify_answer(
    answer: str,
    label_texts: dict[str, str],
    paper_count: int,
    judge=None,
    quote_instead: bool = False,
) -> tuple[str, int]:
    """Drop sentences (and table rows) the cited labels don't support.

    Works on raw [E1]/[S2] labels, before citations.resolve_citations.
    -> (clean answer, removed count); NO_ANSWER if no checked sentence survives.
    With quote_instead, a sentence that can't be proven is replaced by the
    sentence of the cited passage that says it, in quotation marks.
    """
    del paper_count  # labels are checked against label_texts
    output, removed, survived, quoted = [], 0, False, set()
    heading_indices = []
    table_header_seen = False
    combined_sources = " ".join(label_texts.values())
    all_numbers = numbers_in(combined_sources)
    # Readable cites like [No. 2, p. 999] come only from the app, never the LLM.
    answer = _READABLE_CITE.sub("", answer)
    lines = answer.splitlines()
    for index, line in enumerate(lines):
        line = _labels_before_stop(line)
        stripped = line.strip()
        if not stripped:
            table_header_seen = False
            output.append(line)
            continue
        if stripped.startswith("#"):
            heading_plain = _LABEL_GROUP.sub(" ", stripped.lstrip("#").strip())
            # Short titles ("## Methods") are structure; a heading that says
            # something ("## Adam outperforms all optimizers") must be proven.
            if _names_a_paper(heading_plain, label_texts) or _structure_ok(stripped, all_numbers) and (
                (len(content_words(heading_plain)) < 3 and not _makes_claim(heading_plain))
                or supported(heading_plain, [combined_sources])
            ):
                heading_indices.append(len(output))
                output.append(line)
            else:
                removed += 1
            continue
        if stripped.startswith("|"):
            separator = bool(re.fullmatch(r"\|?[\s:|-]+\|?", stripped))
            following = lines[index + 1].strip() if index + 1 < len(lines) else ""
            next_is_separator = bool(
                following.startswith("|")
                and re.fullmatch(r"\|?[\s:|-]+\|?", following)
            )
            if separator:
                output.append(line)
            elif not table_header_seen and next_is_separator and not _makes_claim(stripped):
                table_header_seen = True  # a real header row, above a separator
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
        bold_label = re.fullmatch(r"\*\*([^*\n.!?]+)\*\*(:?)", stripped)
        if bold_label and _names_a_paper(bold_label.group(1), label_texts):
            output.append(line)
            continue
        maths_only = re.fullmatch(r"\$\$.*\$\$", stripped)
        if maths_only or (
            bold_label
            and len(content_words(bold_label.group(1))) < 2
            and not _makes_claim(bold_label.group(1))
        ):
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
            elif _statement_ok(sentence, label_texts, judge):
                kept.append(sentence)
                survived = True
            else:
                words = _own_words_instead(sentence, label_texts) if quote_instead else None
                if words is None:
                    removed += 1
                elif words not in quoted:
                    quoted.add(words)
                    kept.append(words)
                    survived = True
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
