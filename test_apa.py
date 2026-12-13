import io

import pytest
from docx import Document

from apa import (
    _apa_author,
    _apa_author_list,
    _apa_in_text,
    _apa_reference,
    _apa_sorted_rows,
    _apa_to_docx,
    _known_value,
    _normalise_doi,
    _plain_apa_reference,
)


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("Victor Chang", "Chang, V."),
        ("Sharmila K. Wagh", "Wagh, S. K."),
        ("Angela Yi Wen Chong", "Chong, A. Y. W."),
        ("Jean-Paul Sartre", "Sartre, J.-P."),
        ("Kingma, D. P.", "Kingma, D. P."),
        ("Kingma, Diederik P.", "Kingma, D. P."),
        ("Dr. Victor Chang", "Chang, V."),
        ("Prof. Anuradha Thorat", "Thorat, A."),
        ("Prof Sharmila K. Wagh", "Wagh, S. K."),
        ("Assoc. Prof. Sharmila K. Wagh", "Wagh, S. K."),
        ("Ir. Victor Chang", "Chang, V."),
        ("Ts. Victor Chang", "Chang, V."),
        ("S.H. Gawande", "Gawande, S. H."),
        ("UNESCO", "UNESCO"),
    ],
)
def test_apa_author(name, expected):
    assert _apa_author(name) == expected


def test_author_list_lengths():
    assert _apa_author_list("Victor Chang") == "Chang, V."
    assert _apa_author_list("Victor Chang; Angela Yi Wen Chong") == "Chang, V., & Chong, A. Y. W."
    assert (
        _apa_author_list("Victor Chang; Angela Yi Wen Chong; Sharmila K. Wagh")
        == "Chang, V., Chong, A. Y. W., & Wagh, S. K."
    )
    authors = "; ".join(f"Given{i} Surname{i}" for i in range(21))
    first_19 = ", ".join(f"Surname{i}, G." for i in range(19))
    assert _apa_author_list(authors) == f"{first_19}, . . . Surname20, G."


def test_real_matrix_authors():
    # Comma-separated, as the LLM writes them in the matrix.
    row = {
        "Authors": "Angela Yi Wen Chong, Khai Wah Khaw, Wai Chung Yeong, Wen Xu Chuah",
        "Year": "2023",
        "Title": "Customer Churn Prediction of Telecom Company Using Machine Learning Algorithms",
        "Journal": "Journal of Soft Computing and Data Mining",
        "Volume": "4",
        "Issue": "2",
        "Pages": "1-22",
    }
    assert _apa_reference(row) == (
        "Chong, A. Y. W., Khaw, K. W., Yeong, W. C., & Chuah, W. X. (2023). "
        "Customer Churn Prediction of Telecom Company Using Machine Learning Algorithms. "
        "*Journal of Soft Computing and Data Mining*, *4*(2), 1–22."
    )
    assert _apa_in_text(row) == "(Chong et al., 2023)"


def test_reference_full():
    row = {
        "Authors": "Victor Chang; Angela Yi Wen Chong",
        "Year": "2024",
        "Title": "A Study of Healthcare AI",
        "Journal": "Journal of Artificial Intelligence",
        "Volume": "12",
        "Issue": "3",
        "Pages": "1-22",
        "DOI": "https://doi.org/10.3390/a17060231",
    }
    assert _apa_reference(row) == (
        "Chang, V., & Chong, A. Y. W. (2024). A Study of Healthcare AI. "
        "*Journal of Artificial Intelligence*, *12*(3), 1–22. "
        "https://doi.org/10.3390/a17060231"
    )


def test_reference_without_doi_issue_or_volume():
    row = {"Authors": "Victor Chang", "Year": "2023", "Title": "A Study",
           "Journal": "Journal of Testing", "Pages": "5-9"}
    assert _apa_reference(row) == "Chang, V. (2023). A Study. *Journal of Testing*, 5–9."


def test_reference_title_ending_in_question_mark():
    row = {"Authors": "Victor Chang", "Year": "2024", "Title": "Does X work?",
           "Journal": "Journal of Testing", "Volume": "12", "Issue": "3"}
    assert _apa_reference(row) == "Chang, V. (2024). Does X work? *Journal of Testing*, *12*(3)."


def test_reference_without_author_article():
    row = {"Authors": "unknown", "Year": "2024", "Title": "A Study of Healthcare AI",
           "Journal": "Journal of AI", "Volume": "12", "Issue": "3", "Pages": "1-22"}
    assert _apa_reference(row) == "A Study of Healthcare AI. (2024). *Journal of AI*, *12*(3), 1–22."


def test_reference_without_author_standalone():
    row = {"Authors": "", "Year": "2024", "Title": "An Unpublished Report", "Journal": ""}
    assert _apa_reference(row) == "*An Unpublished Report*. (2024)."


def test_reference_without_journal_with_doi():
    row = {"Authors": "Victor Chang", "Year": "2024", "Title": "An Unpublished Report",
           "Journal": "unknown", "DOI": "10.1234/example"}
    assert _apa_reference(row) == (
        "Chang, V. (2024). *An Unpublished Report*. https://doi.org/10.1234/example"
    )


def test_reference_missing_title_and_year():
    assert _apa_reference({"Authors": "Victor Chang", "Year": "", "Title": "", "Journal": "J"}) == (
        "Chang, V. (n.d.). [Untitled]. *J*."
    )


def test_title_starting_with_missing_is_kept():
    row = {"Authors": "Victor Chang", "Year": "2020", "Title": "Missing data imputation", "Journal": ""}
    assert "Missing data imputation" in _apa_reference(row)


@pytest.mark.parametrize(
    ("row", "expected"),
    [
        ({"Authors": "Victor Chang; Angela Hall", "Year": "2024"}, "(Chang & Hall, 2024)"),
        ({"Authors": "Victor Chang, Karl Hall", "Year": "2024"}, "(Chang & Hall, 2024)"),
        ({"Authors": "Victor Chang", "Year": "2024"}, "(Chang, 2024)"),
        ({"Authors": "Victor Chang; Angela Hall; Sharmila Wagh", "Year": "2024"}, "(Chang et al., 2024)"),
        ({"Authors": "Victor Chang", "Year": "unknown"}, "(Chang, n.d.)"),
        ({"Authors": "", "Year": "", "Title": "A Study of Edge Computing"}, "(“A Study of Edge,” n.d.)"),
    ],
)
def test_in_text(row, expected):
    assert _apa_in_text(row) == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("https://doi.org/10.3390/a17060231", "10.3390/a17060231"),
        ("doi:10.3390/a17060231", "10.3390/a17060231"),
        (" 10.3390/a17060231. ", "10.3390/a17060231"),
    ],
)
def test_doi_normalisation(value, expected):
    assert _normalise_doi(value) == expected


def test_known_value_missing_markers():
    assert _known_value({"f": float("nan")}, "f") == ""
    assert _known_value({"f": None}, "f") == ""
    assert _known_value({"f": "unknown (no text)"}, "f") == ""
    assert _known_value({"f": "Not stated by the authors."}, "f") == ""
    assert _known_value({"f": "12"}, "f") == "12"


def test_sorted_alphabetically_by_surname():
    rows = [{"Authors": "Zed Young", "Year": "2020"}, {"Authors": "Amy Brown", "Year": "2021"}]
    assert [r["Authors"] for r in _apa_sorted_rows(rows)] == ["Amy Brown", "Zed Young"]


def test_plain_reference_and_docx():
    row = {"Authors": "Victor Chang", "Year": "2024", "Title": "Does X work?",
           "Journal": "Journal of Testing", "Volume": "12", "Issue": "3",
           "Pages": "1-22", "DOI": "10.1234/example"}
    plain = _plain_apa_reference(row)
    assert "*" not in plain
    data = _apa_to_docx([row])
    assert data.startswith(b"PK")
    paragraph = Document(io.BytesIO(data)).paragraphs[1]
    assert paragraph.text == plain
    italic = "".join(r.text for r in paragraph.runs if r.italic)
    assert italic == "Journal of Testing12"


@pytest.mark.parametrize(
    ("journal", "expected"),
    [
        (
            "Journal of Soft Computing and Data Mining (JSCDM), Vol. 4 No. 2, pp. 1-22, "
            "Universiti Tun Hussein Onn Malaysia Publisher",
            "*Journal of Soft Computing and Data Mining (JSCDM)*, *4*(2), 1–22.",
        ),
        (
            "International Journal of Scientific Research in Science and Technology (IJSRST), "
            "Volume 11, Issue 2, pp. 28-31",
            "*International Journal of Scientific Research in Science and Technology (IJSRST)*, "
            "*11*(2), 28–31.",
        ),
        (
            "International Journal of Intelligent Systems and Applications in Engineering "
            "(IJISAE), 12(2), 644–653",
            "*International Journal of Intelligent Systems and Applications in Engineering "
            "(IJISAE)*, *12*(2), 644–653.",
        ),
        ("Algorithms (MDPI)", "*Algorithms (MDPI)*."),
        ("Results in Control and Optimization", "*Results in Control and Optimization*."),
    ],
)
def test_details_packed_into_journal_are_split(journal, expected):
    row = {"Authors": "Victor Chang", "Year": "2024", "Title": "T", "Journal": journal}
    assert _apa_reference(row) == f"Chang, V. (2024). T. {expected}"


def test_separate_volume_wins_over_journal_text():
    row = {"Authors": "Victor Chang", "Year": "2024", "Title": "T",
           "Journal": "J, Vol. 9 No. 9, pp. 9-9", "Volume": "4"}
    assert _apa_reference(row) == "Chang, V. (2024). T. *J, Vol. 9 No. 9, pp. 9-9*, *4*."
