"""Streamlit chat UI for the helpdesk assistant.

    streamlit run src/app.py
Set HELPDESK_FAKE=1 to use the offline stub LLM (UI check only, no API key needed).
"""
import os
import sys
import uuid
from pathlib import Path

import streamlit as st
from streamlit.runtime.scriptrunner import get_script_run_ctx

ROOT = Path(__file__).resolve().parent.parent

if get_script_run_ctx(suppress_warning=True) is None:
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

sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from baseline import build_baseline, run_baseline  # noqa: E402
from graph import ask, build_graph  # noqa: E402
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
    # One shared graph/checkpointer; each browser session uses its own thread_id.
    return build_graph(llm=llm, retriever=retriever), build_baseline(llm=llm, retriever=retriever)


def new_conversation():
    st.session_state.thread_id = f"ui-{uuid.uuid4().hex[:8]}"
    st.session_state.history = []


st.set_page_config(page_title="Campus IT Helpdesk", page_icon="💬")
st.title("Campus IT Helpdesk")
st.caption("Fictional policies only: P1 Account access, P2 Printing, P3 WiFi, P4 Laptop loans.")

if "thread_id" not in st.session_state:
    new_conversation()

with st.sidebar:
    mode = st.radio("Assistant", ["LangGraph workflow", "LangChain baseline"])
    st.write(f"**Thread ID:** `{st.session_state.thread_id}`")
    if mode == "LangChain baseline":
        st.info("The baseline always retrieves and answers, and has no memory between turns.")
    st.button("New conversation", on_click=new_conversation)
    st.markdown("**Try:** `How do I print?` then `On campus.` · `Can you book a train ticket?`")

try:
    graph, baseline = load_systems()
except RuntimeError as err:
    st.error(str(err))
    st.stop()

for item in st.session_state.history:
    with st.chat_message(item["role"]):
        st.write(item["text"])
        if item.get("meta"):
            st.caption(item["meta"])

if prompt := st.chat_input("Ask the helpdesk..."):
    st.session_state.history.append({"role": "user", "text": prompt})
    with st.chat_message("user"):
        st.write(prompt)
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            if mode == "LangGraph workflow":
                out = ask(graph, prompt, st.session_state.thread_id)
            else:
                out = run_baseline(baseline, prompt)
        meta = f"route: {out['route']} · retrieved sources: {', '.join(out['retrieved_sources']) or 'none'}"
        st.write(out["answer"])
        st.caption(meta)
    st.session_state.history.append({"role": "assistant", "text": out["answer"], "meta": meta})
