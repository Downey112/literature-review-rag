"""
entail.py
---------
"Does this statement follow from that sentence?", answered by a small language
model that runs inside the app. No AI key, no cost, and nothing leaves the app.

The rules in grounding.py know about numbers, hedges and causal words, but they
can't know that "maize" is not "soybean", or that "it is still unclear" and
"it is not known" mean the same. This model was trained on pairs of sentences
that do or don't follow from each other, so it fills that gap. grounding.py
asks it first and keeps its own rules as a veto. How well the two work together
is measured in benchmark/.

Model: cross-encoder/nli-deberta-v3-xsmall (Apache-2.0), the 87 MB version made
for ordinary processors (see onnx_models.py).
"""

import re
from functools import lru_cache

from onnx_models import model_inputs, open_model

REPO = "cross-encoder/nli-deberta-v3-xsmall"
REVISION = "a150876415327c80daeff35ca6f68f5ed8cf5c24"
FILES = {
    "onnx/model_quint8_avx2.onnx": "21b14751a95520953bfcc607ceeb617de7cbeaeb6d60f4c8966716c743985337",
    "tokenizer.json": "5124ef2ead1a10a717703bc436de7f353da76d6340e4587719b42b1693707964",
}
# The model's three answers, in its own order (the third is "neither").
CONTRADICTS, FOLLOWS = 0, 1
MAX_TOKENS = 384
MAX_CHARACTERS = 6000

# "The study found that X" claims no more than "X", but the source sentence
# doesn't say "the study found", so the model would call it unproven. The rules
# in grounding.py still see the whole sentence, with a "suggests" if it has one.
_WHO = (
    r"(?:the|this|these|their|our)\s+(?:present\s+|current\s+|same\s+)?"
    r"(?:study|paper|article|review|research|work|authors?|researchers?|source|"
    r"results?|findings?|survey|experiment|analysis|trial)(?:'s)?"
    r"(?:\s+(?:results?|findings?|authors?))?"
)
_SAYS = (
    r"(?:states?|stated|reports?|reported|finds?|found|shows?|showed|shown|notes?|"
    r"noted|concludes?|concluded|highlights?|highlighted|observes?|observed|says?|"
    r"said|indicates?|indicated|points?\s+out|pointed\s+out|explains?|explained|"
    r"describes?|described|reveals?|revealed|suggests?|suggested|argues?|argued|"
    r"believes?|believed)"
)
_LEAD_IN = re.compile(
    rf"^\s*(?:(?:{_WHO}|we|they|it)\s+(?:(?:also|further|then|clearly|notably)\s+)*{_SAYS}"
    r"(?:\s*,\s*however\s*,)?(?:\s+(?:that|how))?"
    r"|according\s+to\s+(?:the|this)\s+(?:paper|study|authors?|article|source|review|researchers?)\s*,)\s+",
    re.I,
)
_LINK_WORD = re.compile(
    r"^(?:however|moreover|furthermore|additionally|overall|therefore|thus|notably|"
    r"finally|similarly|in\s+addition|in\s+contrast)\s*,\s+",
    re.I,
)
_SIGNS = {
    "leq": "≤", "le": "≤", "geq": "≥", "ge": "≥", "neq": "≠", "ne": "≠", "approx": "≈",
    "sim": "~", "times": "×", "div": "÷", "cdot": "·", "pm": "±", "in": "∈", "to": "→",
    "infty": "∞", "sum": "∑", "prod": "∏", "ll": "≪", "gg": "≫", "lt": "<", "gt": ">",
    "not": "not", "text": "", "mathrm": "", "mathbf": "", "left": "", "right": "",
    "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "epsilon": "ε",
    "eta": "η", "theta": "θ", "lambda": "λ", "mu": "μ", "rho": "ρ",
    "sigma": "σ", "tau": "τ", "phi": "φ", "chi": "χ", "omega": "ω",
}


def plain_maths(text: str) -> str:
    """'$O(\\sqrt{T})$' -> 'O(√T)', the way a PDF prints it."""
    text = re.sub(r"\\sqrt\s*\{([^{}]*)\}", r"√\1", text)
    # An unknown command keeps its name: dropping it could hide a "not" or a "≥".
    text = re.sub(r"\\([A-Za-z]+)", lambda m: _SIGNS.get(m.group(1), f" {m.group(1)} "), text)
    text = text.replace("^{2}", "²").replace("^2", "²").replace("^{3}", "³").replace("^3", "³")
    return re.sub(r"[ \t]+", " ", re.sub(r"[${}_\\]", "", text))


def tidy(text: str) -> str:
    """One clean sentence. The model is picky: a stray space before the full
    stop, left behind by a removed citation, can turn a 'yes' into a 'no'."""
    text = re.sub(r"\(\s?pp?\.[^()]{0,40}\)", " ", str(text))
    text = re.sub(r"\[\d[\d, –-]{0,40}\]", " ", text)  # the paper's own [12], [3-5]
    text = re.sub(r"\s+([.,;:!?%)])", r"\1", " ".join(text.split()))
    return text if text.endswith((".", "!", "?")) else text.rstrip(" ,;:") + "."


def bare_statement(text: str) -> str:
    """The claim itself: no markdown, LaTeX, linking word or 'the study found that'."""
    text = tidy(plain_maths(re.sub(r"\*\*|__|`", "", str(text))))
    text = _LINK_WORD.sub("", text, count=1)
    shorter = _LINK_WORD.sub("", _LEAD_IN.sub("", text, count=1), count=1)
    if len(shorter.split()) >= 3:
        text = shorter
    return text[:1].upper() + text[1:]


class Judge:
    """judge(premise, statement) -> (how surely it follows, how surely the premise
    says the opposite), both from 0 to 1."""

    def __init__(self, session, tokenizer):
        self._session = session
        self._tokenizer = tokenizer
        # The app reruns often, and asks the same thing again each time.
        self._score = lru_cache(maxsize=4096)(self._ask)

    def _ask(self, premise: str, statement: str) -> tuple[float, float]:
        import numpy as np

        coded = [self._tokenizer.encode(premise, statement)]
        if coded[0].overflowing:
            return 0.0, 0.0  # too long to read whole, so nothing is proven
        logits = self._session.run(None, model_inputs(self._session, coded))[0][0]
        odds = np.exp(logits - logits.max())
        odds /= odds.sum()
        return float(odds[FOLLOWS]), float(odds[CONTRADICTS])

    def __call__(self, premise: str, statement: str) -> tuple[float, float]:
        if len(premise) + len(statement) > MAX_CHARACTERS:
            return 0.0, 0.0
        return self._score(tidy(premise), bare_statement(statement))


def unavailable(premise: str, statement: str) -> tuple[float, float]:
    """Stands in when the model can't be loaded: nothing is proven, so the app
    shows only the papers' own sentences."""
    del premise, statement
    return 0.0, 0.0


def load() -> Judge | None:
    """The model, or None if it can't be had."""
    try:
        session, tokenizer = open_model(REPO, REVISION, FILES)
        tokenizer.enable_truncation(MAX_TOKENS, strategy="longest_first")
        tokenizer.no_padding()
        return Judge(session, tokenizer)
    except Exception as exc:  # noqa: BLE001
        print(f"WARNING: the statement checker model is not available ({exc}).")
        return None
