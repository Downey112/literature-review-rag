"""
own_columns.py
--------------
Extra matrix columns a visitor chooses: ready-made ones, or a name they type.
The AI fills them from each paper under the same rules as the fixed columns
(a word-for-word quote behind every statement, checked by grounding.py).
"""

import re

MAX_OWN_COLUMNS = 6
MAX_NAME_LENGTH = 60
NOT_IN_PAPER = "Not found in the paper."
MY_NOTES = "My notes"  # the visitor fills this one in; the AI never does

# Column name -> what the AI is told to look for.
READY_MADE = {
    "Aim": "the aim, objective or research question of the study",
    "Theory": "the theory, model or framework the study is based on",
    "Variables": "the variables that were studied and the role of each, for example "
    "independent, dependent, mediating or moderating",
    "Sample": "who or what was studied, how many, and how they were chosen",
    "Country or setting": "the country, region, industry or organisation the data comes from",
    "Data analysis": "the statistical tests, software or qualitative method used on the data",
    "Recommendations": "what the authors recommend for practice, policy or teaching",
    "Dataset": "the datasets that were used, with their size",
    "Model": "the models or algorithms that were built or compared",
    "Evaluation metric": "how performance was measured, and against which baseline",
    "Population (PICO)": "the patients or population, with their condition",
    "Intervention (PICO)": "the treatment or intervention that was given",
    "Comparison (PICO)": "what the intervention was compared with, for example a placebo",
    "Outcome (PICO)": "the outcomes that were measured",
    MY_NOTES: "",
}


def clean_name(text) -> str:
    """A typed name as a column title: one short line without special signs."""
    name = "".join(c if c.isprintable() else " " for c in str(text))
    name = re.sub(r'["{}\[\]<>|\\`*#]', " ", name)
    # No leading = + - @ (a formula in Excel) or _ (used inside the app).
    return " ".join(name.split()).lstrip("=+-@_ ")[:MAX_NAME_LENGTH].strip()


def usable(names, taken) -> tuple[list[str], list[str]]:
    """(column names to use, messages about the ones left out). taken are the
    columns the matrix already has."""
    used = {str(t).casefold() for t in taken}
    good, messages = [], []
    for typed in names:
        name = clean_name(typed)
        if not re.search(r"[^\W\d_]", name):
            continue
        if name.casefold() in used:
            messages.append(f"The matrix already has a “{name}” column.")
            continue
        used.add(name.casefold())
        good.append(name)
    return good[:MAX_OWN_COLUMNS], messages


def for_the_ai(names) -> list[str]:
    return [name for name in names if name != MY_NOTES]


def prompt_lines(names) -> str:
    """One line per column: '- "Theory": the theory, model or framework ...'."""
    return "\n".join(
        f'- "{name}": {READY_MADE.get(name) or f"what the paper says about: {name}"}'
        for name in for_the_ai(names)
    )
