import pytest

from citations import build_context, resolve_citations


@pytest.fixture
def id_map():
    return {"E1": "No. 2, p. 5", "E2": "No. 3, p. 1"}


def test_build_context_labels_and_map():
    context, mapping = build_context(
        [
            {"source": "a.pdf", "page": 5, "paper_no": 2, "text": "First passage"},
            {"source": "b.pdf", "page": None, "paper_no": None, "text": "Second passage"},
        ]
    )
    assert context == "[E1] No. 2 · a.pdf · p. 5\nFirst passage\n\n---\n\n[E2] b.pdf\nSecond passage"
    assert mapping == {"E1": "No. 2, p. 5", "E2": "b.pdf"}


@pytest.mark.parametrize(
    ("citation", "expected"),
    [
        ("[E1]", "[No. 2, p. 5]"),
        ("[E1, E2]", "[No. 2, p. 5; No. 3, p. 1]"),
        ("[E1][E2]", "[No. 2, p. 5; No. 3, p. 1]"),
        ("[E1,E2]", "[No. 2, p. 5; No. 3, p. 1]"),
        ("[E1, E1]", "[No. 2, p. 5]"),
        ("[S2]", "[No. 2]"),
    ],
)
def test_resolves_citation_forms(id_map, citation, expected):
    answer, uncited, invalid = resolve_citations(
        f"This sentence has enough words to be counted {citation}.", id_map, paper_count=3
    )
    assert expected in answer
    assert invalid == 0 and uncited == 0


def test_removes_invalid_references_and_tidies_punctuation(id_map):
    answer, _, invalid = resolve_citations("A sufficiently long sentence cites [E99, S0].", id_map, 3)
    assert answer == "A sufficiently long sentence cites."
    assert invalid == 2


def test_removes_out_of_range_summary_reference(id_map):
    answer, _, invalid = resolve_citations("A sufficiently long sentence cites [S4].", id_map, 3)
    assert "[S4]" not in answer and invalid == 1


def test_decimal_and_abbreviation_do_not_split_sentences(id_map):
    answer = "Smith et al. found 0.95 accuracy in a sufficiently large sample."
    resolved, uncited, _ = resolve_citations(answer, id_map, 3)
    assert resolved == answer and uncited == 1


def test_uncited_sentence_count_and_heading_ignored(id_map):
    answer = (
        "#### Findings\n"
        "This sentence contains enough words to count as uncited prose. "
        "Another complete sentence has a source [E1]."
    )
    assert resolve_citations(answer, id_map, 3)[1] == 1


def test_citation_after_full_stop_attaches_to_sentence(id_map):
    answer, uncited, _ = resolve_citations(
        "The random forest model gave the best results. [E1]", id_map, 3
    )
    assert answer == "The random forest model gave the best results [No. 2, p. 5]."
    assert uncited == 0


def test_bullet_items_are_counted_separately(id_map):
    answer = (
        "- This first bullet has enough words to count [E1]\n"
        "- This second bullet has enough words to count"
    )
    assert resolve_citations(answer, id_map, 3)[1] == 1


def test_fixed_refusal_is_not_counted(id_map):
    assert resolve_citations(
        "I cannot answer that question because the papers do not contain it.", id_map, 3
    )[1] == 0


def test_latex_and_markdown_link_are_untouched(id_map):
    answer = "Use $x_{[1]}$ and [this link](https://example.test/[E99]) in context."
    resolved, _, invalid = resolve_citations(answer, id_map, 3)
    assert resolved == answer and invalid == 0


def test_made_up_direct_paper_cite_is_removed(id_map):
    answer, uncited, invalid = resolve_citations(
        "This sentence cites a paper that does not exist [No. 9].", id_map, 3
    )
    assert "[No. 9]" not in answer and invalid == 1 and uncited == 1


def test_cite_as_subject_is_not_moved(id_map):
    answer, _, _ = resolve_citations("The first study ended. [S2] describes the follow-up.", id_map, 3)
    assert answer == "The first study ended. [No. 2] describes the follow-up."


def test_nested_list_indentation_and_code_kept(id_map):
    answer = "- Outer point with plenty of words here [E1]\n    - Inner point with plenty of words here [E2]\n`a  b [E1]`"
    resolved, _, _ = resolve_citations(answer, id_map, 3)
    assert "\n    - Inner" in resolved and "`a  b [E1]`" in resolved


def test_filename_with_spaces_counts_as_cited():
    answer, uncited, _ = resolve_citations(
        "This finding comes from a file without a paper number [E1].", {"E1": "My Study.pdf, p. 5"}, 3
    )
    assert "[My Study.pdf, p. 5]" in answer and uncited == 0
