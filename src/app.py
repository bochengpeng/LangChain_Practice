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
from memory import clear_user_memories, load_user_memories  # noqa: E402
from retrieval import build_retriever  # noqa: E402


@st.cache_resource
def load_systems():
    if os.getenv("HELPDESK_FAKE") == "1":
        from fakes import FakeLLM
        llm = FakeLLM()
    else:
        from config import get_llm
        llm = get_llm()
    retriever = build_retriever()
    # One shared graph/checkpointer/store; each session uses its own thread_id and optional user_id.
    return build_graph(llm=llm, retriever=retriever), build_baseline(llm=llm, retriever=retriever)


COMMON_QUESTIONS = (
    "How do I reset my campus password?",
    "How do I print?",
    "How do I connect to CampusNet?",
    "How long may I borrow a laptop?",
    "How do I print a large-format A3 poster?",
    "How do I connect a game console in the student dormitory?",
)


def new_conversation() -> None:
    st.session_state.thread_id = f"ui-{uuid.uuid4().hex[:8]}"
    st.session_state.history = []


def render_common_questions() -> Optional[str]:
    st.markdown("**Common questions**")
    st.caption("Pick a question to send it right away. Some will ask you to clarify a few details first.")
    selected: Optional[str] = None
    columns = st.columns(2)
    for index, question in enumerate(COMMON_QUESTIONS):
        if columns[index % 2].button(
            question,
            key=f"common_q_{index}",
            use_container_width=True,
        ):
            selected = question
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
        st.markdown(
            "**Try:** `How do I print?` → `On campus.` → `Standard A4.` · "
            "`How do I borrow a laptop?` · `How do I connect to CampusNet?` · "
            "`For assignments I usually print A4 from home, and for posters I use the Media Lab.` → "
            "**New conversation** → `How do I print my assignment?`"
        )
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
            out = answer_prompt(graph, baseline, mode, prompt)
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
