"""Shared test tools: tiny PDFs, a pretend AI, and the app itself.

The app tests run the real streamlit_app.py with Streamlit's AppTest. Only what
needs the internet is replaced: the AI, and the two models the app downloads. No
key, network or browser is needed.
"""

import importlib
import json
import os
import re
from pathlib import Path

import dotenv
import langchain_openai
import pytest
import requests
import streamlit as st
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from streamlit.testing.v1 import AppTest

import embed
import entail

ROOT = Path(__file__).parent
SETTINGS = (
    "LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL", "DAILY_BUDGET_RM",
    "LLM_PRICE_IN_RM", "LLM_PRICE_OUT_RM", "MENDELEY_CLIENT_ID",
    "MENDELEY_CLIENT_SECRET", "MENDELEY_REDIRECT_URI", "ZOTERO_CLIENT_KEY",
    "ZOTERO_CLIENT_SECRET", "ZOTERO_REDIRECT_URI",
)


def make_pdf(*pages: list[str]) -> bytes:
    """A small, valid PDF: one list of text lines per page."""
    objects = [b"<< /Type /Catalog /Pages 2 0 R >>", b"",
               b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"]
    kids = []
    for lines in pages:
        shown = b"".join(
            b"(" + line.encode("cp1252").replace(b"\\", b"\\\\").replace(b"(", b"\\(").replace(b")", b"\\)")
            + b") Tj T*\n"
            for line in lines
        )
        stream = b"BT /F1 10 Tf 14 TL 50 780 Td\n" + shown + b"ET"
        objects.append(b"<< /Length %d >>\nstream\n%s\nendstream" % (len(stream), stream))
        objects.append(
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] "
            b"/Resources << /Font << /F1 3 0 R >> >> /Contents %d 0 R >>" % len(objects)
        )
        kids.append(b"%d 0 R" % len(objects))
    objects[1] = b"<< /Type /Pages /Count %d /Kids [%s] >>" % (len(kids), b" ".join(kids))

    out, offsets = bytearray(b"%PDF-1.4\n"), []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n%s\nendobj\n" % (number, body)
    start = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    out += b"".join(b"%010d 00000 n \n" % offset for offset in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF" % (len(objects) + 1, start)
    return bytes(out)


class Paper:
    """A made-up paper: its PDF, and what a well-behaved AI would extract."""

    def __init__(self, title, authors="Aina Rahman, Wei Chong", year="2024", **said):
        self.title, self.authors, self.year = title, authors, year
        self.said = {
            "Methodology": f"We surveyed 120 students about {title.lower()} in two public universities.",
            "Results": "Students who planned their week scored 8 points higher in the final test.",
            "Limitations": "Our sample covers only two universities in one state.",
            "Research Gap": "Future work should follow students for a full academic year.",
        }
        self.said.update(said)

    @property
    def file_name(self):
        return re.sub(r"[^a-z0-9]+", "_", self.title.lower())[:50] + ".pdf"

    def pdf(self):
        filler = "This page describes the setting of the study and the people who took part in it."
        return make_pdf(
            [self.title, self.authors, f"Journal of Student Learning, {self.year}", *[filler] * 8,
             self.said["Methodology"]],
            [*[filler] * 8, *(self.said[f] for f in ("Results", "Limitations", "Research Gap"))],
        )

    def extraction(self):
        reply = {
            "Title": self.title, "Authors": self.authors, "Year": self.year,
            "Journal": "Journal of Student Learning",
            "Volume": "", "Issue": "", "Pages": "", "DOI": "",
        }
        for field, sentence in self.said.items():
            reply[field] = [{"claim": sentence, "quote": sentence, "page": 1}]
        return reply


class FakeAI(BaseChatModel):
    """Stands in for ChatOpenAI. FakeAI.reply decides what each call returns."""

    api_key: str = ""
    model: str = ""
    base_url: str = ""
    temperature: float = 0.0
    max_tokens: int = 0
    max_retries: int = 0

    @property
    def _llm_type(self):
        return "fake"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        prompt = "\n".join(str(m.content) for m in messages)
        CALLS.append({"key": self.api_key, "prompt": prompt})
        answer = REPLY["with"](prompt)
        if isinstance(answer, Exception):
            raise answer
        text = answer if isinstance(answer, str) else json.dumps(answer)
        used = {"input_tokens": 10_000, "output_tokens": 1_000, "total_tokens": 11_000}
        message = AIMessage(content=text, usage_metadata=used)
        return ChatResult(generations=[ChatGeneration(message=message)])


def word_judge(premise, statement):
    """Stands in for the checker model: a statement follows from a sentence that
    has all its longer words."""
    words = {w.strip(".,").lower() for w in statement.split() if len(w) > 3}
    return (0.99 if words <= {w.strip(".,").lower() for w in premise.split()} else 0.0), 0.0


CALLS: list[dict] = []
REPLY: dict = {}


class App:
    """The running app, with short names for what the tests do to it."""

    def __init__(self):
        self.calls = CALLS
        self.at = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=90)

    def run(self):
        self.at.run()
        assert not self.at.exception, [e.value for e in self.at.exception]
        return self

    def papers(self, *papers):
        """Pretend AI that knows these papers and quotes them correctly."""
        def reply(prompt):
            if "--- PAPER TEXT START ---" in prompt:
                body = prompt.split("--- PAPER TEXT START ---")[1]
                return next(p.extraction() for p in papers if p.title in body)
            return "Students who planned their week scored 8 points higher in the final test [S1]."
        REPLY["with"] = reply
        return self

    def replies(self, function):
        REPLY["with"] = function
        return self

    def upload(self, *papers):
        box = next(b for b in self.at.file_uploader if "PDF" in b.label)
        box.set_value([(p.file_name, p.pdf(), "application/pdf") for p in papers])
        return self.run()

    def find(self, kind, label):
        found = [w for w in getattr(self.at, kind) if label in w.label]
        assert found, f"no {kind} labelled {label!r}; there are {[w.label for w in getattr(self.at, kind)]}"
        return found[0]

    def click(self, label):
        self.find("button", label).click()
        return self.run()

    def ask(self, question):
        self.at.chat_input[0].set_value(question)
        return self.run()

    @property
    def state(self):
        return self.at.session_state

    @property
    def titles(self):
        return [row["Title"] for row in self.state.extra_rows]

    def text(self, *kinds):
        """All text of these element kinds, joined."""
        kinds = kinds or ("markdown", "caption", "warning", "error", "info", "success")
        return "\n".join(str(e.value) for kind in kinds for e in getattr(self.at, kind))


@pytest.fixture
def app(monkeypatch):
    monkeypatch.setattr(dotenv, "load_dotenv", lambda *a, **k: False)
    monkeypatch.setattr(langchain_openai, "ChatOpenAI", FakeAI)
    monkeypatch.setattr(embed, "load", lambda: DeterministicFakeEmbedding(size=16))
    monkeypatch.setattr(entail, "load", lambda: word_judge)
    # The app reloads its modules on every run, which would undo the lines above.
    reload = importlib.reload
    monkeypatch.setattr(importlib, "reload", lambda m: m if m in (embed, entail) else reload(m))
    for name in SETTINGS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("LLM_API_KEY", "shared-key")
    st.cache_resource.clear()
    CALLS.clear()

    def no_internet(*args, **kwargs):
        raise requests.ConnectionError("tests have no internet")

    monkeypatch.setattr(requests, "get", no_internet)
    REPLY["with"] = lambda prompt: AssertionError("the test set no reply for the AI")
    yield App()
    st.cache_resource.clear()
    assert os.environ.get("LLM_API_KEY") == "shared-key"
