"""Boots the real Streamlit app headlessly and visits every page."""
import os
import pytest
from streamlit.testing.v1 import AppTest

PAGES = ["Executive Dashboard", "Candidate Management", "Candidate Profile", "AI Retention Agent", "Retention Management",
         "Counter-Offer Simulator", "Model Analytics", "Data Management", "Settings"]


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    os.environ["HIREGUARD_DB"] = str(tmp_path_factory.mktemp("ui") / "ui.db")
    import importlib, config
    importlib.reload(config)
    return AppTest.from_file(str(__import__("pathlib").Path(__file__).resolve().parents[1] / "app.py"), default_timeout=240).run()


def test_startup_clean(app):
    assert not app.exception


@pytest.mark.parametrize("page", PAGES)
def test_every_page_renders(app, page):
    app.sidebar.radio[0].set_value(page).run()
    assert not app.exception, [e.value for e in app.exception]


def test_agent_chat_flow(app):
    app.sidebar.radio[0].set_value("AI Retention Agent").run()
    app.chat_input[0].set_value("Which candidates need immediate attention?").run()
    assert not app.exception
    assert any("High risk" in m.value for m in app.markdown)
