"""Offline tests of graph wiring, conditional edges, thread persistence and isolation (fake LLM)."""
import pytest

from fakes import FakeLLM
from graph import ABSTAIN_MESSAGE, ask, build_graph
from retrieval import build_retriever


@pytest.fixture()
def graph():
    return build_graph(llm=FakeLLM(), retriever=build_retriever())


def test_retrieve_route_cites_source(graph):
    out = ask(graph, "How do I reset my campus password?", "t1")
    assert out["route"] == "retrieve"
    assert out["retrieved_sources"] == ["P1"]
    assert "Source: P1" in out["answer"]


def test_clarify_then_resume_same_thread(graph):
    first = ask(graph, "How do I print?", "t1")
    assert first["route"] == "clarify"
    assert "campus or from home" in first["answer"]
    second = ask(graph, "On campus.", "t1")
    assert second["route"] == "retrieve"
    assert second["retrieved_sources"] == ["P2"]
    assert "print" in second["current_question"].lower()


def test_other_thread_does_not_inherit_context(graph):
    ask(graph, "How do I print?", "thread-A")
    other = ask(graph, "On campus.", "thread-B")
    # Without the stored printing question there is nothing printing-related to retrieve.
    assert other["retrieved_sources"] != ["P2"] or "print" not in other["current_question"].lower()
    assert other["route"] in ("abstain", "clarify")


def test_classifier_abstain(graph):
    out = ask(graph, "Can you book a train ticket?", "t1")
    assert out["route"] == "abstain"
    assert out["answer"] == ABSTAIN_MESSAGE


def test_empty_retrieval_leads_to_abstain(graph):
    out = ask(graph, "Tell me about zebras", "t1")  # fake classifier says retrieve; retriever finds nothing
    assert out["retrieved_sources"] == []
    assert out["route"] == "abstain"


def test_pending_question_cleared_after_answer(graph):
    ask(graph, "How do I print?", "t1")
    ask(graph, "On campus.", "t1")
    state = graph.get_state({"configurable": {"thread_id": "t1"}}).values
    assert state["pending_question"] is None
