"""Opens every dashboard page and uses its main button."""

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")


@pytest.fixture
def app(config, monkeypatch):
    monkeypatch.setattr("src.utils.config.load_config", lambda *a, **k: config)
    import streamlit as st

    st.cache_resource.clear()
    test = AppTest.from_file(APP, default_timeout=120).run()
    assert not test.exception
    return test


def visit(app, page):
    app.sidebar.radio[0].set_value(page).run()
    assert not app.exception and app.header[0].value == page


def press(app, label):
    next(b for b in app.button if b.label == label).click().run()
    assert not app.exception and not app.error


def test_every_section(app):
    assert app.header[0].value == "Dataset"
    assert "synthetic" in app.info[0].value
    press(app, "Prepare cleaned dataset")
    for page, button in (
        ("Embeddings", "Generate embeddings"),
        ("Clustering", "Run clustering"),
        ("Evaluation", "Compare all algorithms"),
        ("Themes", "Find themes"),
    ):
        visit(app, page)
        press(app, button)
    visit(app, "Search")
    app.text_input[0].set_value("fear")
    press(app, "Search")
    assert any("verses" in m.value for m in app.markdown)
    visit(app, "Books")
    press(app, "Generate book")
    assert app.session_state["books"].keys() == {"docx", "pdf"}
