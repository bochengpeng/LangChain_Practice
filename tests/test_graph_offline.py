"""Offline tests of graph wiring, multi-turn clarification, conditional policies,
thread isolation, and situational LangMem (fake LLM)."""
import pytest

from fakes import FakeLLM
from graph import ABSTAIN_MESSAGE, ask, build_graph
from retrieval import build_retriever, load_policy_chunks


@pytest.fixture()
def graph():
    return build_graph(llm=FakeLLM(), retriever=build_retriever())


def test_policy_chunks_cover_all_four_policies_without_library_hours():
    chunks = load_policy_chunks()
    sources = {c.metadata["source"] for c in chunks}
    assert sources == {"P1", "P2", "P3", "P4"}
    assert len(chunks) >= 20
    p4_text = "\n".join(c.page_content.lower() for c in chunks if c.metadata["source"] == "P4")
    assert "opening hours" not in p4_text


def test_retrieve_route_cites_source_when_role_specified(graph):
    out = ask(graph, "As an enrolled student, how do I reset my campus password?", "t1")
    assert out["route"] == "retrieve"
    assert "P1" in out["retrieved_sources"]
    assert "Source: P1" in out["answer"]


def test_clarify_triggers_across_all_four_policies(graph):
    p1 = ask(graph, "How do I reset my campus password?", "c-p1")
    assert p1["route"] == "clarify"
    assert "student" in p1["answer"].lower()

    p2 = ask(graph, "How do I print?", "c-p2")
    assert p2["route"] == "clarify"
    assert "a4" in p2["answer"].lower() or "poster" in p2["answer"].lower()

    p3 = ask(graph, "How do I connect to CampusNet?", "c-p3")
    assert p3["route"] == "clarify"
    assert "operating system" in p3["answer"].lower() or "device" in p3["answer"].lower()

    p4 = ask(graph, "How long may I borrow a laptop?", "c-p4")
    assert p4["route"] == "clarify"
    assert "study" in p4["answer"].lower() or "project" in p4["answer"].lower()


def test_multi_turn_clarify_then_resume_same_thread(graph):
    first = ask(graph, "How do I print?", "t1")
    assert first["route"] == "clarify"

    # Partial answer: supplies location but still needs print job type (A4 vs. A3/poster).
    second = ask(graph, "On campus.", "t1")
    assert second["route"] == "clarify"
    assert "a4" in second["answer"].lower() or "poster" in second["answer"].lower()

    # Second follow-up supplies print job type and completes retrieval.
    third = ask(graph, "Standard A4.", "t1")
    assert third["route"] == "retrieve"
    assert "P2" in third["retrieved_sources"]
    assert "print" in third["current_question"].lower()
    assert "on campus" in third["current_question"].lower()


def test_other_thread_does_not_inherit_context(graph):
    ask(graph, "How do I print?", "thread-A")
    other = ask(graph, "On campus.", "thread-B")
    assert other["retrieved_sources"] != ["P2"] or "print" not in other["current_question"].lower()
    assert other["route"] in ("abstain", "clarify")


def test_classifier_abstain_and_library_hours_trap(graph):
    train = ask(graph, "Can you book a train ticket?", "t1")
    assert train["route"] == "abstain"
    assert train["answer"] == ABSTAIN_MESSAGE

    hours = ask(graph, "What are the library opening hours?", "t2")
    assert hours["route"] == "abstain"
    assert hours["answer"] == ABSTAIN_MESSAGE


def test_empty_retrieval_leads_to_abstain(graph):
    out = ask(graph, "Tell me about zebras", "t1")
    assert out["retrieved_sources"] == []
    assert out["route"] == "abstain"


def test_pending_question_cleared_after_answer(graph):
    ask(graph, "How do I print?", "t1")
    ask(graph, "On campus.", "t1")
    ask(graph, "Standard A4.", "t1")
    state = graph.get_state({"configurable": {"thread_id": "t1"}}).values
    assert state["pending_question"] is None


def test_langmem_remembers_situational_preferences_and_disambiguates(graph):
    first = ask(
        graph,
        "For standard assignments I usually print A4 from home, and for posters I always use the Media Lab. "
        "How do I print my assignment?",
        "alice-1",
        user_id="alice",
    )
    assert first["route"] == "retrieve"
    assert any("when: standard assignments" in m.lower() for m in first["user_memories"])
    assert any("when: poster printing" in m.lower() for m in first["user_memories"])

    # Matching situation in a new thread auto-resolves without asking again.
    assignment = ask(graph, "How do I print my assignment?", "alice-2", user_id="alice")
    assert assignment["route"] == "retrieve"
    assert "P2" in assignment["retrieved_sources"]
    assert "from home" in assignment["current_question"].lower()

    # Different matching situation in another thread retrieves poster rules.
    poster = ask(graph, "How do I print a poster?", "alice-3", user_id="alice")
    assert poster["route"] == "retrieve"
    assert "P2" in poster["retrieved_sources"]
    assert "media lab" in poster["current_question"].lower()

    # Ambiguous generic question when two situational preferences exist must clarify which situation applies.
    ambiguous = ask(graph, "How do I print?", "alice-4", user_id="alice")
    assert ambiguous["route"] == "clarify"
    assert "assignment" in ambiguous["answer"].lower() and "poster" in ambiguous["answer"].lower()


def test_langmem_one_off_override_does_not_overwrite_durable_preference(graph):
    ask(graph, "I usually print from home. How do I print?", "eva-1", user_id="eva")

    # One-off override today on campus should not overwrite Eva's durable "from home" preference.
    override = ask(
        graph,
        "Normally I print from home, but today only I need to print a standard A4 document on campus.",
        "eva-2",
        user_id="eva",
    )
    assert override["route"] == "retrieve"
    assert "on campus" in override["current_question"].lower()

    # Next thread still remembers Eva's durable "from home" default.
    later = ask(graph, "How do I print?", "eva-3", user_id="eva")
    assert later["route"] == "retrieve"
    assert "from home" in later["current_question"].lower()


def test_langmem_remembers_wifi_device_across_threads(graph):
    first = ask(graph, "I always use macOS on campus WiFi. How do I connect to CampusNet?", "sam-1", user_id="sam")
    assert first["route"] == "retrieve"
    assert any("wifi_device" in m.lower() for m in first["user_memories"])

    second = ask(graph, "How do I connect to CampusNet?", "sam-2", user_id="sam")
    assert second["route"] == "retrieve"
    assert "P3" in second["retrieved_sources"]
    assert "macos" in second["current_question"].lower()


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
