"""Stage 3: LangGraph workflow with state, routing, clarification, retrieval and abstention."""
import logging
import sys
import uuid
from typing import Annotated, Dict, List, Literal, Optional, TypedDict

from langchain_core.messages.ai import AIMessage
from langchain_core.messages.base import BaseMessage
from langchain_core.messages.human import HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

from baseline import cited_sources
from config import get_llm
from prompts import CLASSIFY_PROMPT, GRAPH_ANSWER_PROMPT, POLICY_CATALOG
from retrieval import build_retriever, format_passages

log = logging.getLogger("helpdesk.graph")

ABSTAIN_MESSAGE = (
    "Sorry, the provided helpdesk policies (account access, printing, WiFi, laptop loans) "
    "do not cover that request."
)


class AgentState(TypedDict, total=False):
    messages: Annotated[List[BaseMessage], add_messages]  # whole conversation
    current_question: str   # complete standalone question for this turn
    route: str              # clarify | retrieve | abstain (path taken this turn)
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


def build_graph(llm=None, retriever=None, checkpointer=None):
    llm = llm or get_llm()
    retriever = retriever or build_retriever()
    classifier = CLASSIFY_PROMPT | llm.with_structured_output(Classification)
    answerer = GRAPH_ANSWER_PROMPT | llm | StrOutputParser()

    def classify(state: AgentState) -> AgentState:
        message = state["messages"][-1].content
        prior = state["messages"][:-1]
        result: Classification = classifier.invoke(
            {
                "catalog": POLICY_CATALOG,
                "history": _history(prior),
                "pending_question": state.get("pending_question") or "(none)",
                "missing_detail": state.get("missing_detail") or "(none)",
                "message": message,
            }
        )
        # Explicit validation: a clarify route must say what is missing.
        route = result.route
        missing = result.missing_detail
        if route == "clarify" and not missing:
            missing = "more details about your request"
        log.info("classify route=%s missing=%s question=%r", route, missing, result.standalone_question)
        # Per-turn fields are reset here so state from the previous turn cannot leak into this one.
        return {
            "route": route,
            "missing_detail": missing if route == "clarify" else None,
            "clarifying_question": result.clarifying_question if route == "clarify" else None,
            "current_question": result.standalone_question or message,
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

    def retrieve(state: AgentState) -> AgentState:
        docs = retriever.invoke(state["current_question"])
        sources = sorted({d.metadata["source"] for d in docs})
        log.info("retrieve sources=%s", sources)
        return {
            "retrieved_sources": sources,
            "retrieved_passages": format_passages(docs),
            "pending_question": None,  # the question is now being handled
            "missing_detail": None,
        }

    def answer(state: AgentState) -> AgentState:
        text = answerer.invoke(
            {"passages": state["retrieved_passages"], "question": state["current_question"]}
        ).strip()
        if text.upper().startswith("NOT_COVERED") or not cited_sources(text):
            # Validation: no supported, cited answer means we abstain instead of guessing.
            log.info("answer validation failed -> abstain (%r)", text[:60])
            return {"route": "abstain", "final_answer": ABSTAIN_MESSAGE,
                    "messages": [AIMessage(content=ABSTAIN_MESSAGE)]}
        return {"final_answer": text, "messages": [AIMessage(content=text)]}

    def abstain(state: AgentState) -> AgentState:
        return {
            "route": "abstain",
            "pending_question": None,
            "final_answer": ABSTAIN_MESSAGE,
            "messages": [AIMessage(content=ABSTAIN_MESSAGE)],
        }

    def after_classify(state: AgentState) -> str:
        return state["route"]

    def after_retrieve(state: AgentState) -> str:
        return "answer" if state["retrieved_sources"] else "abstain"

    g = StateGraph(AgentState)
    g.add_node("classify", classify)
    g.add_node("clarify", clarify)
    g.add_node("retrieve", retrieve)
    g.add_node("answer", answer)
    g.add_node("abstain", abstain)
    g.add_edge(START, "classify")
    g.add_conditional_edges(
        "classify", after_classify, {"clarify": "clarify", "retrieve": "retrieve", "abstain": "abstain"}
    )
    g.add_conditional_edges("retrieve", after_retrieve, {"answer": "answer", "abstain": "abstain"})
    g.add_edge("clarify", END)
    g.add_edge("answer", END)
    g.add_edge("abstain", END)
    return g.compile(checkpointer=checkpointer or MemorySaver())


def ask(graph, text: str, thread_id: str) -> Dict:
    """Send one user turn into a conversation thread and return the turn's outcome."""
    state = graph.invoke(
        {"messages": [HumanMessage(content=text)]},
        config={"configurable": {"thread_id": thread_id}},
    )
    return {
        "route": state["route"],
        "answer": state["final_answer"],
        "retrieved_sources": state.get("retrieved_sources", []),
        "current_question": state.get("current_question", ""),
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="[%(name)s] %(message)s")
    graph = build_graph()
    thread = f"cli-{uuid.uuid4().hex[:8]}"
    print(f"Campus helpdesk (thread {thread}). Empty line to quit.")
    first = " ".join(sys.argv[1:])
    while True:
        text = first or input("> ").strip()
        first = ""
        if not text:
            break
        out = ask(graph, text, thread)
        print(f"[route={out['route']} sources={out['retrieved_sources']}]\n{out['answer']}\n")
