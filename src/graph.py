"""Stage 3: LangGraph workflow with state, routing, clarification, retrieval, abstention and LangMem."""
import argparse
from functools import partial
import logging
import sys
import uuid
from typing import Annotated, Dict, List, Literal, Optional, TypedDict

from langchain_core.messages.ai import AIMessage
from langchain_core.messages.base import BaseMessage
from langchain_core.messages.human import HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.store.base import BaseStore
from pydantic import BaseModel, Field

from baseline import cited_sources
from config import get_fallback_llms, get_llm
from memory import (
    DEFAULT_MEMORY_STORE_PATH,
    build_memory_manager,
    build_memory_store,
    format_memories,
    format_memory_record,
    load_user_memories,
    load_user_memory_records,
    resolve_clarify_with_memories,
)
from prompts import CLASSIFY_PROMPT, GRAPH_ANSWER_PROMPT, POLICY_CATALOG
from retrieval import build_retriever, format_passages

log = logging.getLogger("helpdesk.graph")

ABSTAIN_MESSAGE = (
    "Sorry, the provided helpdesk policies (account access, printing, WiFi, laptop loans) "
    "do not cover that request."
)


class AgentState(TypedDict, total=False):
    messages: Annotated[List[BaseMessage], add_messages]  # whole conversation (short-term, per thread_id)
    user_memories: List[str]  # formatted long-term preferences recalled via LangMem (per user_id)
    user_memory_records: List[Dict[str, str]]  # structured preference records loaded before decisions
    current_question: str  # complete standalone question for this turn
    route: str  # clarify | retrieve | abstain (path taken this turn)
    missing_detail: Optional[str]
    clarifying_question: Optional[str]
    pending_question: Optional[str]  # unresolved question kept across turns by clarify
    retrieved_sources: List[str]
    retrieved_passages: str
    final_answer: str


class Classification(BaseModel):
    """Structured output so the router can read the decision."""

    route: Literal["clarify", "retrieve", "abstain"]
    missing_detail: Optional[str] = Field(
        default=None, description="Only for clarify: the missing detail, e.g. 'printing location'."
    )
    standalone_question: str = Field(description="Complete self-contained version of the question.")
    clarifying_question: Optional[str] = Field(
        default=None,
        description="Only for clarify: one short question asking for the missing detail, "
        "e.g. 'Are you printing on campus or from home?'",
    )


def _history(messages: List[BaseMessage], keep: int = 6) -> str:
    lines = []
    for m in messages[-keep:]:
        role = "Student" if isinstance(m, HumanMessage) else "Assistant"
        lines.append(f"{role}: {m.content}")
    return "\n".join(lines) or "(none)"


def _user_id(config: Optional[RunnableConfig]) -> Optional[str]:
    if not config:
        return None
    raw = config.get("configurable", {}).get("user_id")
    return raw.strip() if isinstance(raw, str) and raw.strip() else None


def load_memories(state: AgentState, config: RunnableConfig, *, store: BaseStore) -> AgentState:
    """Always load LangMem user preferences before any routing or answering decision."""
    uid = _user_id(config)
    records = load_user_memory_records(store, uid)
    memories = [format_memory_record(record) for record in records]
    log.info("load_memories user=%s memories=%d", uid or "anonymous", len(memories))
    return {
        "user_memory_records": records,
        "user_memories": memories,
    }


def classify(state: AgentState, *, classifier) -> AgentState:
    message = state["messages"][-1].content
    prior = state["messages"][:-1]
    memories = state.get("user_memories", [])
    records = state.get("user_memory_records", [])
    result: Classification = classifier.invoke(
        {
            "catalog": POLICY_CATALOG,
            "user_memories": format_memories(memories),
            "history": _history(prior),
            "pending_question": state.get("pending_question") or "(none)",
            "missing_detail": state.get("missing_detail") or "(none)",
            "message": message,
        }
    )
    route = result.route
    standalone_question = result.standalone_question or message
    missing = None
    clarifying_question = None
    if route == "clarify":
        resolved = resolve_clarify_with_memories(standalone_question, records)
        if resolved:
            log.info("classify memory_guard route=clarify->retrieve question=%r", resolved)
            route = "retrieve"
            standalone_question = resolved
        else:
            missing = result.missing_detail or "more details about your request"
            clarifying_question = result.clarifying_question
    log.info(
        "classify route=%s missing=%s memories=%d question=%r",
        route, missing, len(memories), standalone_question,
    )
    # Per-turn fields are reset here so state from the previous turn cannot leak into this one.
    return {
        "user_memories": memories,
        "route": route,
        "missing_detail": missing,
        "clarifying_question": clarifying_question,
        "current_question": standalone_question,
        "retrieved_sources": [],
        "retrieved_passages": "",
        "final_answer": "",
    }


def clarify(state: AgentState) -> AgentState:
    text = state.get("clarifying_question") or (
        f"To help you, I need one more detail: {state['missing_detail']}. Could you tell me?"
    )
    return {
        "pending_question": state["current_question"],  # remembered for the next turn
        "final_answer": text,
        "messages": [AIMessage(content=text)],
    }


def retrieve(state: AgentState, retriever) -> AgentState:
    docs = retriever.invoke(state["current_question"])
    sources = sorted({d.metadata["source"] for d in docs})
    log.info("retrieve sources=%s", sources)
    return {
        "retrieved_sources": sources,
        "retrieved_passages": format_passages(docs),
        "pending_question": None,  # the question is now being handled
        "missing_detail": None,
    }


def answer(state: AgentState, answerer) -> AgentState:
    text = answerer.invoke(
        {
            "user_memories": format_memories(state.get("user_memories", [])),
            "passages": state["retrieved_passages"],
            "question": state["current_question"],
        }
    ).strip()
    if text.upper().startswith("NOT_COVERED") or not cited_sources(text):
        # Validation: no supported, cited answer means we abstain instead of guessing.
        log.info("answer validation failed -> abstain (%r)", text[:60])
        return {
            "route": "abstain",
            "final_answer": ABSTAIN_MESSAGE,
            "messages": [AIMessage(content=ABSTAIN_MESSAGE)],
        }
    return {"final_answer": text, "messages": [AIMessage(content=text)]}


def abstain(state: AgentState) -> AgentState:
    return {
        "route": "abstain",
        "pending_question": None,
        "final_answer": ABSTAIN_MESSAGE,
        "messages": [AIMessage(content=ABSTAIN_MESSAGE)],
    }


def remember(
    state: AgentState,
    config: RunnableConfig,
    *,
    store: BaseStore,
    memory_manager,
    fallback_memory_managers=None,
) -> AgentState:
    """Use LangMem to extract or update durable user preferences in the LangGraph store."""
    uid = _user_id(config)
    if not uid:
        return {}
    recent = state["messages"][-4:]
    managers = [memory_manager, *(fallback_memory_managers or [])]
    for manager in managers:
        try:
            manager.invoke({"messages": recent}, config=config)
            break
        except Exception as exc:
            log.warning("LangMem memory update attempt failed for user=%s: %s", uid, exc)
    updated = load_user_memories(store, uid)
    log.info("remember user=%s memories=%d", uid, len(updated))
    return {"user_memories": updated}


def after_classify(state: AgentState) -> str:
    return state["route"]


def after_retrieve(state: AgentState) -> str:
    if state["retrieved_sources"]:
        return "answer"
    return "abstain"


def build_graph(llm=None, retriever=None, checkpointer=None, store=None, memory_manager=None, fallback_llms=None):
    if llm is None:
        llm = get_llm()
        if fallback_llms is None:
            fallback_llms = get_fallback_llms()
    else:
        fallback_llms = fallback_llms or []
    retriever = retriever or build_retriever()
    store = store or build_memory_store()
    memory_manager = memory_manager or build_memory_manager(llm, store)
    fallback_memory_managers = [build_memory_manager(fb, store) for fb in fallback_llms]

    classifier = CLASSIFY_PROMPT | llm.with_structured_output(Classification)
    answerer = GRAPH_ANSWER_PROMPT | llm | StrOutputParser()
    if fallback_llms:
        classifier = classifier.with_fallbacks(
            [CLASSIFY_PROMPT | fb.with_structured_output(Classification) for fb in fallback_llms]
        )
        answerer = answerer.with_fallbacks(
            [GRAPH_ANSWER_PROMPT | fb | StrOutputParser() for fb in fallback_llms]
        )

    workflow = StateGraph(AgentState)
    workflow.add_node("load_memories", load_memories)
    workflow.add_node("classify", partial(classify, classifier=classifier))
    workflow.add_node("clarify", clarify)
    workflow.add_node("retrieve", partial(retrieve, retriever=retriever))
    workflow.add_node("answer", partial(answer, answerer=answerer))
    workflow.add_node("abstain", abstain)
    workflow.add_node(
        "remember",
        partial(remember, memory_manager=memory_manager, fallback_memory_managers=fallback_memory_managers),
    )
    workflow.add_edge(START, "load_memories")
    workflow.add_edge("load_memories", "classify")
    workflow.add_conditional_edges(
        "classify", after_classify, {"clarify": "clarify", "retrieve": "retrieve", "abstain": "abstain"}
    )
    workflow.add_conditional_edges("retrieve", after_retrieve, {"answer": "answer", "abstain": "abstain"})
    workflow.add_edge("clarify", "remember")
    workflow.add_edge("answer", "remember")
    workflow.add_edge("abstain", "remember")
    workflow.add_edge("remember", END)

    return workflow.compile(checkpointer=checkpointer or MemorySaver(), store=store)


def ask(graph, text: str, thread_id: str, user_id: Optional[str] = None) -> Dict:
    """Send one user turn into a conversation thread and return the turn's outcome."""
    configurable: Dict[str, str] = {"thread_id": thread_id}
    if user_id and user_id.strip():
        configurable["user_id"] = user_id.strip()
    state = graph.invoke(
        {"messages": [HumanMessage(content=text)]},
        config={"configurable": configurable},
    )
    return {
        "route": state["route"],
        "answer": state["final_answer"],
        "retrieved_sources": state.get("retrieved_sources", []),
        "current_question": state.get("current_question", ""),
        "user_memories": state.get("user_memories", []),
    }


def run_cli() -> None:
    parser = argparse.ArgumentParser(description="Interactive Campus IT Helpdesk (LangGraph + LangMem).")
    parser.add_argument("--user", default=None, help="Optional user_id to enable cross-thread LangMem memory.")
    parser.add_argument("question", nargs="*", help="Optional initial question.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="[%(name)s] %(message)s")
    store = build_memory_store(DEFAULT_MEMORY_STORE_PATH) if args.user else build_memory_store()
    graph = build_graph(store=store)
    thread = f"cli-{uuid.uuid4().hex[:8]}"
    user_label = f", user {args.user}" if args.user else ", anonymous (no LangMem)"
    print(f"Campus helpdesk (thread {thread}{user_label}). Type /new for a new thread, empty line to quit.")
    first = " ".join(args.question)
    while True:
        text = first or input("> ").strip()
        first = ""
        if not text:
            break
        if text == "/new":
            thread = f"cli-{uuid.uuid4().hex[:8]}"
            print(f"Started new thread {thread} (user={args.user or 'anonymous'}).\n")
            continue
        out = ask(graph, text, thread, user_id=args.user)
        mem_info = f" memories={len(out['user_memories'])}" if args.user else ""
        print(f"[route={out['route']} sources={out['retrieved_sources']}{mem_info}]\n{out['answer']}\n")


if __name__ == "__main__":
    run_cli()
