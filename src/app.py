"""Streamlit chat UI for the helpdesk assistant.

    streamlit run src/app.py
Set HELPDESK_FAKE=1 to use the offline stub LLM (UI check only, no API key needed).
"""
import os
import sys
import uuid
from pathlib import Path
from typing import Optional

import streamlit as st
from streamlit.runtime.scriptrunner import get_script_run_ctx

ROOT = Path(__file__).resolve().parent.parent

def relaunch_if_needed() -> None:
    if get_script_run_ctx(suppress_warning=True) is not None:
        return
    # Started with "python src/app.py" (e.g. the IDE Run button): relaunch under Streamlit.
    # Headless skips Streamlit's first-run email prompt, which hangs in IDE consoles.
    import subprocess
    import threading
    import webbrowser

    port = "8501"
    threading.Timer(4, webbrowser.open, args=[f"http://localhost:{port}"]).start()
    sys.exit(
        subprocess.call(
            [sys.executable, "-m", "streamlit", "run", str(Path(__file__).resolve()),
             "--server.headless", "true", "--server.port", port, "--browser.gatherUsageStats", "false"]
        )
    )


relaunch_if_needed()

sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from baseline import build_baseline, run_baseline  # noqa: E402
from graph import ask, build_graph  # noqa: E402
from memory import (  # noqa: E402
    DEFAULT_MEMORY_STORE_PATH,
    build_memory_store,
    clear_user_memories,
    load_user_memories,
)
from retrieval import build_retriever  # noqa: E402


@st.cache_resource
def load_systems():
    retriever = build_retriever()
    if os.getenv("HELPDESK_FAKE") == "1":
        from fakes import FakeLLM
        llm = FakeLLM()
        store = build_memory_store()
        return build_graph(llm=llm, retriever=retriever, store=store), build_baseline(llm=llm, retriever=retriever)
    store = build_memory_store(DEFAULT_MEMORY_STORE_PATH)
    # One shared graph/checkpointer/store; each session uses its own thread_id and optional user_id.
    return build_graph(retriever=retriever, store=store), build_baseline(retriever=retriever)


COMMON_QUESTIONS = (
    "How do I reset my campus password?",
    "How do I print?",
    "How do I connect to CampusNet?",
    "How long may I borrow a laptop?",
    "How do I print a large-format A3 poster?",
    "How do I connect a game console in the student dormitory?",
    "I can't log in.",
    "Which WiFi network should I use?",
    "I lost my MFA phone. How do I get back into my account?",
    "Can I renew my loan laptop?",
    "I print usually from home. How can I print?",
)

ALL_POTENTIAL_QUESTIONS = (
    # P1 - Account access
    "How do I reset my campus password?",
    "As an enrolled student, how do I reset my campus password?",
    "I am a guest researcher and need to reset my password.",
    "I am a staff member and cannot access my recovery email or CampusAuth.",
    "My account is locked after failed login attempts. How do I unlock it?",
    "I lost my MFA phone. How do I get back into my account?",
    "I cannot access my recovery email.",
    # P2 - Printing
    "How do I print?",
    "How do I print on campus?",
    "How do I print a standard A4 document on campus?",
    "How do I print a standard A4 document from home?",
    "I print usually from home. How can I print?",
    "How do I print a large-format A3 poster?",
    "How far in advance do I need to submit a poster for printing?",
    "What is my student printing quota and how is color billed?",
    # P3 - WiFi
    "I can't log in.",
    "Which WiFi network should I use?",
    "How do I connect to CampusNet?",
    "How do I connect to CampusNet on macOS?",
    "How do I connect to CampusNet on Linux or Chromebook?",
    "What should I do if my CampusNet WiFi login fails on Windows?",
    "How do I connect a game console in the student dormitory?",
    # P4 - Laptop loans
    "How long may I borrow a laptop?",
    "Where do I request a same-day study loan laptop?",
    "How do I reserve a 7-day extended project or exam-week laptop loan?",
    "Can I get a Linux GPU workstation laptop for an AI project?",
    "Can I renew my loan laptop?",
    # Out-of-scope / abstain examples
    "What are the library opening hours?",
    "Can you book a train ticket?",
)


def new_conversation() -> None:
    st.session_state.thread_id = f"ui-{uuid.uuid4().hex[:8]}"
    st.session_state.history = []


def render_common_questions() -> Optional[str]:
    st.markdown("**Common questions**")
    st.caption("Pick a quick question or search the full list below. Some questions will ask you to clarify a few details first.")
    selected: Optional[str] = None
    columns = st.columns(2)
    for index, question in enumerate(COMMON_QUESTIONS):
        if columns[index % 2].button(
            question,
            key=f"common_q_{index}",
            use_container_width=True,
        ):
            selected = question

    if st.session_state.pop("clear_question_search", False):
        st.session_state["question_search_select"] = None

    search_col, button_col = st.columns([5, 1], vertical_alignment="bottom")
    chosen = search_col.selectbox(
        "Search all potential questions",
        options=ALL_POTENTIAL_QUESTIONS,
        index=None,
        placeholder="Type to search all potential IT questions...",
        key="question_search_select",
    )
    if button_col.button(
        "Ask",
        key="ask_selected_question",
        use_container_width=True,
        disabled=chosen is None,
    ):
        selected = chosen
        st.session_state["clear_question_search"] = True
    return selected


def render_sidebar(graph) -> str:
    with st.sidebar:
        mode = st.radio("Assistant", ["LangGraph workflow", "LangChain baseline"])
        st.text_input(
            "User ID (LangMem)",
            key="user_id",
            help="Preferences are remembered across threads for the same User ID. Leave blank for thread-only mode.",
        )
        st.write(f"**Thread ID:** `{st.session_state.thread_id}`")
        if mode == "LangChain baseline":
            st.info("The baseline always retrieves and answers, and has no memory between turns.")
        st.button("New conversation", key="new_conversation", on_click=new_conversation)
        if mode == "LangGraph workflow":
            uid = st.session_state.user_id.strip()
            memories = load_user_memories(graph.store, uid)
            st.markdown("**Remembered preferences (LangMem)**")
            if not uid:
                st.caption("Disabled (blank User ID).")
            elif memories:
                for item in memories:
                    st.markdown(f"- {item}")
                if st.button("Clear user memories"):
                    clear_user_memories(graph.store, uid)
                    st.rerun()
            else:
                st.caption("None saved yet for this User ID.")
    return mode


def render_history() -> None:
    for item in st.session_state.history:
        with st.chat_message(item["role"]):
            st.write(item["text"])
            if item.get("meta"):
                st.caption(item["meta"])


def answer_prompt(graph, baseline, mode: str, prompt: str) -> dict:
    if mode == "LangGraph workflow":
        return ask(graph, prompt, st.session_state.thread_id, user_id=st.session_state.user_id)
    return run_baseline(baseline, prompt)


def handle_prompt(graph, baseline, mode: str, prompt: str) -> None:
    st.session_state.history.append({"role": "user", "text": prompt})
    with st.chat_message("user"):
        st.write(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                out = answer_prompt(graph, baseline, mode, prompt)
            except Exception as err:
                st.error(f"The Gemini API is temporarily unavailable ({err}). Please try again in a moment.")
                return
        sources = ", ".join(out["retrieved_sources"]) or "none"
        meta = f"route: {out['route']} · retrieved sources: {sources}"
        if mode == "LangGraph workflow" and st.session_state.user_id.strip():
            meta += f" · LangMem memories: {len(out.get('user_memories', []))}"
        st.write(out["answer"])
        st.caption(meta)

    st.session_state.history.append({"role": "assistant", "text": out["answer"], "meta": meta})
    st.rerun()


def main() -> None:
    st.set_page_config(page_title="Campus IT Helpdesk", page_icon="💬")
    st.title("Campus IT Helpdesk")
    st.caption("Fictional policies only: P1 Account access, P2 Printing, P3 WiFi, P4 Laptop loans.")

    if "thread_id" not in st.session_state:
        new_conversation()
    if "user_id" not in st.session_state:
        st.session_state.user_id = "student-1"

    try:
        graph, baseline = load_systems()
    except RuntimeError as err:
        st.error(str(err))
        st.stop()

    mode = render_sidebar(graph)
    selected_question = render_common_questions()
    render_history()

    typed_prompt = st.chat_input("Ask the helpdesk...")
    prompt = typed_prompt or selected_question
    if prompt:
        handle_prompt(graph, baseline, mode, prompt)


main()
