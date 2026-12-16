"""The Streamlit demo loads and answers with the rule-based lookup when no LLM key is set."""
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "demo" / "streamlit_app.py")


def test_demo_answers_without_an_llm(monkeypatch, index_built):
    for k in ("GROQ_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception
    at.chat_input[0].set_value("What is the cash price for a knee MRI at Parkland?").run()
    assert not at.exception
    text = " ".join(m.value for m in at.markdown)
    assert "$" in text and "Parkland" in text


def test_demo_browse_prices(index_built):
    at = AppTest.from_file(APP, default_timeout=120).run()
    at.text_input[0].set_value("knee MRI").run()
    assert not at.exception and len(at.dataframe) == 1
