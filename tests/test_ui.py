"""Headless check of the Streamlit UI with the offline stub LLM."""
import os

from streamlit.testing.v1 import AppTest

APP = os.path.join(os.path.dirname(__file__), "..", "src", "app.py")


def test_ui_clarify_then_answer_and_new_thread(monkeypatch):
    monkeypatch.setenv("HELPDESK_FAKE", "1")
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    at.chat_input[0].set_value("How do I print?").run()
    assert "on campus or from home" in at.chat_message[1].markdown[0].value
    at.chat_input[0].set_value("On campus.").run()
    assert "Source: P2" in at.chat_message[3].markdown[0].value
    first_thread = at.session_state.thread_id
    at.button[0].click().run()
    assert at.session_state.thread_id != first_thread
    assert at.session_state.history == []


def test_ui_langmem_cross_thread_preference(monkeypatch):
    monkeypatch.setenv("HELPDESK_FAKE", "1")
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    at.sidebar.text_input[0].set_value("alice-ui").run()
    at.chat_input[0].set_value("I usually print from home. How do I print?").run()
    assert "Source: P2" in at.chat_message[1].markdown[0].value
    # Start a new thread with the same user_id: LangMem should carry the printing preference across.
    at.button[0].click().run()
    assert at.session_state.history == []
    at.chat_input[0].set_value("How do I print?").run()
    assert "Source: P2" in at.chat_message[1].markdown[0].value
