"""Streamlit Cloud starts a new version inside the old process: the app file is
new, but Python still holds the old modules. This must never break the live app."""

import importlib
import importlib.util
import sys
import types

import streamlit_app


def test_a_new_version_starts_on_top_of_old_modules(app, monkeypatch):
    # The "old version": every module of the app is in memory, but without any of
    # the names the new one needs. (embed and entail are replaced by the test kit.)
    for name in streamlit_app.APP_MODULES:
        if name not in ("embed", "entail"):
            old = types.ModuleType(name)
            old.__spec__ = importlib.util.find_spec(name)
            old.__file__ = old.__spec__.origin
            monkeypatch.setitem(sys.modules, name, old)
    app.run()
    assert "Literature review matrix" in app.at.title[0].value


def test_every_module_comes_after_the_ones_it_imports():
    order = streamlit_app.APP_MODULES
    for place, name in enumerate(order):
        module = importlib.import_module(name)
        needs = {v.__name__ for v in vars(module).values() if isinstance(v, types.ModuleType)}
        needs |= {getattr(v, "__module__", "") for v in vars(module).values()}
        for other in needs & set(order) - {name}:
            assert order.index(other) < place, f"{name} needs {other} first"
