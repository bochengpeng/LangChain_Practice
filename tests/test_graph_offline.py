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


def test_langmem_remembers_preference_across_threads(graph):
    first = ask(graph, "I usually print from home. How do I print?", "alice-1", user_id="alice")
    assert first["route"] == "retrieve"
    assert any("from home" in m.lower() for m in first["user_memories"])

    # Brand-new thread for the same user_id recalls the saved preference without asking again.
    second = ask(graph, "How do I print?", "alice-2", user_id="alice")
    assert second["route"] == "retrieve"
    assert second["retrieved_sources"] == ["P2"]
    assert "from home" in second["current_question"].lower()


def test_langmem_isolates_different_users(graph):
    ask(graph, "I usually print from home. How do I print?", "alice-1", user_id="alice")

    bob = ask(graph, "How do I print?", "bob-1", user_id="bob")
    assert bob["route"] == "clarify"
    assert bob["user_memories"] == []

    anon = ask(graph, "How do I print?", "anon-1")
    assert anon["route"] == "clarify"
    assert anon["user_memories"] == []


def test_langmem_updates_and_clears_preference(graph):
    from memory import clear_user_memories, load_user_memories

    ask(graph, "I usually print from home. How do I print?", "alice-1", user_id="alice")
    ask(graph, "I always print on campus now. How do I print?", "alice-2", user_id="alice")

    recalled = ask(graph, "How do I print?", "alice-3", user_id="alice")
    assert recalled["route"] == "retrieve"
    assert "on campus" in recalled["current_question"].lower()

    removed = clear_user_memories(graph.store, "alice")
    assert removed >= 1
    assert load_user_memories(graph.store, "alice") == []
    after_clear = ask(graph, "How do I print?", "alice-4", user_id="alice")
    assert after_clear["route"] == "clarify"


def test_build_memory_manager_uses_real_langmem():
    from langchain_google_genai import ChatGoogleGenerativeAI
    from langmem.knowledge.extraction import MemoryStoreManager

    from memory import build_memory_manager, build_memory_store

    store = build_memory_store()
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite", google_api_key="test-dummy-key", temperature=0)
    manager = build_memory_manager(llm, store)
    assert isinstance(manager, MemoryStoreManager)
    assert manager.namespace({"configurable": {"user_id": "alice"}}) == ("helpdesk", "alice", "memories")
