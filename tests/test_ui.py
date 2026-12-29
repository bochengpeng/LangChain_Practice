"""Headless check of the Streamlit UI with the offline stub LLM."""
import os

from streamlit.testing.v1 import AppTest

APP = os.path.join(os.path.dirname(__file__), "..", "src", "app.py")


def test_ui_multi_turn_clarify_then_answer_and_new_thread(monkeypatch):
    monkeypatch.setenv("HELPDESK_FAKE", "1")
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    at.chat_input[0].set_value("How do I print?").run()
    assert "on campus or from home" in at.chat_message[1].markdown[0].value.lower()
    at.chat_input[0].set_value("On campus.").run()
    assert "standard a4" in at.chat_message[3].markdown[0].value.lower()
    at.chat_input[0].set_value("Standard A4.").run()
    assert "Source: P2" in at.chat_message[5].markdown[0].value
    first_thread = at.session_state.thread_id
    at.sidebar.button[0].click().run()
    assert at.session_state.thread_id != first_thread
    assert at.session_state.history == []


def test_ui_langmem_situational_cross_thread_preference(monkeypatch):
    monkeypatch.setenv("HELPDESK_FAKE", "1")
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    at.sidebar.text_input[0].set_value("alice-ui").run()
    at.chat_input[0].set_value(
        "For standard assignments I usually print A4 from home, and for posters I always use the Media Lab. "
        "How do I print my assignment?"
    ).run()
    assert "Source: P2" in at.chat_message[1].markdown[0].value
    # Start a new thread with the same user_id: matching situation should resolve directly to P2.
    at.sidebar.button[0].click().run()
    assert at.session_state.history == []
    at.chat_input[0].set_value("How do I print my assignment?").run()
    assert "Source: P2" in at.chat_message[1].markdown[0].value


def test_ui_common_questions_renders_all_and_clarifies_then_answers(monkeypatch):
    monkeypatch.setenv("HELPDESK_FAKE", "1")
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    for index in range(11):
        assert at.button(key=f"common_q_{index}") is not None
    assert "I print usually from home. How can I print?" == at.button(key="common_q_10").label
    assert all("try:" not in item.value.lower() for item in at.sidebar.markdown)

    # Click a clarify-triggering common question (CampusNet WiFi -> asks for OS/device).
    at.button(key="common_q_2").click().run()
    assert "How do I connect to CampusNet?" in at.chat_message[0].markdown[0].value
    assert "operating system" in at.chat_message[1].markdown[0].value.lower()

    # Human supplies the clarifying detail and receives a cited P3 answer.
    at.chat_input[0].set_value("On macOS.").run()
    assert "Source: P3" in at.chat_message[3].markdown[0].value


def test_ui_common_question_direct_answer(monkeypatch):
    monkeypatch.setenv("HELPDESK_FAKE", "1")
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    at.button(key="common_q_4").click().run()
    assert "How do I print a large-format A3 poster?" in at.chat_message[0].markdown[0].value
    assert "Source: P2" in at.chat_message[1].markdown[0].value


def test_ui_searchable_question_dropdown_and_ask(monkeypatch):
    monkeypatch.setenv("HELPDESK_FAKE", "1")
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    dropdown = at.selectbox(key="question_search_select")
    assert len(dropdown.options) == 29
    assert at.button(key="ask_selected_question").disabled is True

    question = "Can I get a Linux GPU workstation laptop for an AI project?"
    dropdown.select(question).run()
    assert at.button(key="ask_selected_question").disabled is False

    at.button(key="ask_selected_question").click().run()
    assert question in at.chat_message[0].markdown[0].value
    assert "Source: P4" in at.chat_message[1].markdown[0].value
    assert at.selectbox(key="question_search_select").value is None
