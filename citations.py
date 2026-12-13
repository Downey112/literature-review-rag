"""Numbered excerpts for the chat prompt, and readable per-sentence citations.

The LLM cites excerpts as [E1] and paper summaries as [S2]; resolve_citations
turns them into "[No. 2, p. 5]" / "[No. 2]", drops labels that match nothing,
and counts sentences left without a source. No Streamlit, unit tested.
"""

import re


def build_context(passages: list[dict]) -> tuple[str, dict]:
    """Label passages E1, E2, ... and return (context text, id -> readable cite)."""
    blocks = []
    id_map = {}
    for index, passage in enumerate(passages, start=1):
        citation_id = f"E{index}"
        source = str(passage.get("source") or "")
        paper_no = passage.get("paper_no")
        page = passage.get("page")
        if paper_no is None:
            readable = source
            heading = source
        else:
            readable = f"No. {paper_no}"
            heading = f"No. {paper_no} · {source}"
        if page is not None:
            readable += f", p. {page}"
            heading += f" · p. {page}"
        id_map[citation_id] = readable
        blocks.append(f"[{citation_id}] {heading}\n{passage.get('text') or ''}")
    return "\n\n---\n\n".join(blocks), id_map


_ID = r"[ES]\d+"
_ID_GROUP = rf"\[(?:{_ID}(?:\s*,\s*{_ID})*)\]"
_CITATION_GROUP = re.compile(rf"{_ID_GROUP}(?:[ \t]*{_ID_GROUP})*")
_SINGLE_READABLE = (
    r"(?:No\.\s*\d+(?:,\s*p\.\s*\d+)?|"
    r"[^\[\];\n]+?\.(?:pdf|txt|docx?)(?:,\s*p\.\s*\d+)?)"
)
_READABLE_INNER = rf"{_SINGLE_READABLE}(?:;\s*{_SINGLE_READABLE})*"
_READABLE_CITATION = re.compile(rf"\[{_READABLE_INNER}\]", re.IGNORECASE)
# Only when the cite ends the line or the next sentence starts with a capital,
# so "ended. [S2] describes ..." (cite as subject) is left alone.
_POST_PUNCTUATION_CITATION = re.compile(
    rf"([.!?])([ \t]+)(\[{_READABLE_INNER}\])(?=[ \t]*(?:$|\n)|[ \t]+[A-Z*(])",
    re.MULTILINE,  # no IGNORECASE: [A-Z] must mean a capital letter
)
_DIRECT_PAPER_CITE = re.compile(r"\[No\.\s*(\d+)(?:,\s*p\.\s*\d+)?\]")
_CODE = re.compile(r"```.*?```|`[^`\n]+`", re.DOTALL)
_MATH = re.compile(r"\$\$.*?\$\$|\$(?!\$).*?\$", re.DOTALL)
_MARKDOWN_LINK = re.compile(r"\[[^\]\n]*\]\([^)\n]*\)")
_FIXED_REFUSAL = re.compile(
    r"^\s*(?:i(?:'m| am) sorry[, ]+)?(?:i cannot|i can't|i am unable to)\s+"
    r"(?:answer|help|provide|assist)\b",
    re.IGNORECASE,
)


def _protect(text: str):
    protected = []

    def store(match):
        token = f"\x00PROTECTED{len(protected)}\x00"
        protected.append((token, match.group(0)))
        return token

    text = _CODE.sub(store, text)
    text = _MATH.sub(store, text)
    text = _MARKDOWN_LINK.sub(store, text)
    return text, protected


def _restore(text: str, protected) -> str:
    for token, original in protected:
        text = text.replace(token, original)
    return text


def _citation_replacement(match, id_map: dict, paper_count: int):
    readable = []
    seen = set()
    removed = 0
    for citation_id in re.findall(_ID, match.group(0)):
        if citation_id.startswith("E"):
            value = id_map.get(citation_id)
            if value is None:
                removed += 1
                continue
        else:
            paper_no = int(citation_id[1:])
            if not 1 <= paper_no <= paper_count:
                removed += 1
                continue
            value = f"No. {paper_no}"
        if value not in seen:
            readable.append(value)
            seen.add(value)
    return (f"[{'; '.join(readable)}]" if readable else ""), removed


def _attach_citations_to_sentences(answer: str) -> str:
    """'strong. [No. 2, p. 5]' -> 'strong [No. 2, p. 5].'"""
    return _POST_PUNCTUATION_CITATION.sub(
        lambda m: f"{m.group(2)}{m.group(3)}{m.group(1)}", answer
    )


def _count_uncited(answer: str) -> int:
    if _FIXED_REFUSAL.search(answer):
        return 0
    text = re.sub(r"\$\$.*?\$\$|\$(?!\$).*?\$", " ", answer, flags=re.DOTALL)
    text = re.sub(r"\[([^\]\n]*)\]\([^)\n]*\)", r"\1", text)

    lines = []
    in_math_block = False
    for line in text.splitlines():
        if "$$" in line:
            in_math_block = not in_math_block
            continue
        if in_math_block:
            continue
        stripped = line.strip()
        if (
            stripped.startswith("####")
            or re.fullmatch(r"\*\*[^*\n]+\*\*:?", stripped)
            or re.fullmatch(r"\|?[\s:|-]+\|?", stripped)
        ):
            continue
        lines.append(re.sub(r"^\s*(?:[-*]\s+|\d+\.\s+)", "", stripped))

    text = "\n".join(lines)
    # Whole cites become one token first: "No." inside "[No. 2, p. 5]" must
    # not end a sentence.
    text = _READABLE_CITATION.sub(" \x00CITE\x00", text)
    text = re.sub(r"(?<=\d)\.(?=\d)", "\x00DOT\x00", text)
    text = re.sub(
        r"\b(?:et al|e\.g|i\.e|pp|p)\.",
        lambda m: m.group(0)[:-1] + "\x00DOT\x00",
        text,
        flags=re.IGNORECASE,
    )
    uncited = 0
    for sentence in re.split(r"\n+|(?<=[.!?])[ \t]+", text):
        sentence = sentence.replace("\x00DOT\x00", ".").strip()
        has_citation = "\x00CITE\x00" in sentence
        words = re.findall(r"\b[\w'-]+\b", sentence.replace("\x00CITE\x00", ""))
        if len(words) >= 6 and not has_citation:
            uncited += 1
    return uncited


def resolve_citations(answer: str, id_map: dict, paper_count: int) -> tuple[str, int, int]:
    """-> (answer with readable cites, uncited sentences, invalid labels removed)."""
    protected_answer, protected = _protect(answer)
    removed_invalid = 0

    def replace(match):
        nonlocal removed_invalid
        replacement, removed = _citation_replacement(match, id_map, paper_count)
        removed_invalid += removed
        return replacement

    def drop_bad_direct(match):
        # A "[No. 9]" the model wrote itself, for a paper that isn't there.
        nonlocal removed_invalid
        if 1 <= int(match.group(1)) <= paper_count:
            return match.group(0)
        removed_invalid += 1
        return ""

    resolved = _DIRECT_PAPER_CITE.sub(drop_bad_direct, protected_answer)
    resolved = _CITATION_GROUP.sub(replace, resolved)
    # Collapse gaps left by removed cites, but keep leading indentation
    # (nested Markdown lists).
    resolved = re.sub(r"(?<=\S)[ \t]{2,}", " ", resolved)
    resolved = re.sub(r"(?<=\S)[ \t]+([.,!?;:])", r"\1", resolved)
    resolved = _restore(resolved, protected)
    resolved = _attach_citations_to_sentences(resolved)
    return resolved, _count_uncited(resolved), removed_invalid
