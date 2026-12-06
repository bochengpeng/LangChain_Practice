"""Deterministic stand-in for the LLM so graph wiring, state and thread isolation can be tested offline.

It tests the workflow plumbing only; answer quality is measured with the real model in run_cases.py.
"""
import re

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableLambda

from graph import Classification
from memory import UserPreference, namespace_for_user


def _text(prompt_value) -> str:
    if hasattr(prompt_value, "to_string"):
        return prompt_value.to_string()
    return str(prompt_value)


def _memories_block(text: str) -> str:
    match = re.search(
        r"Remembered student preferences \(from earlier sessions\):\n(.*?)\n\nRecent conversation:",
        text,
        flags=re.DOTALL,
    )
    return match.group(1).lower() if match else ""


def _classify(prompt_value) -> Classification:
    text = _text(prompt_value)
    message = re.search(r"Latest message: (.*)", text).group(1).lower()
    pending = re.search(r"Pending unresolved question: (.*)", text).group(1)
    has_pending = pending.strip() != "(none)"
    memories = _memories_block(text)

    if any(w in message for w in ("train", "opening hours", "tuition")):
        return Classification(route="abstain", standalone_question=message)
    if has_pending and ("campus" in message or "home" in message):
        return Classification(route="retrieve", standalone_question=f"{pending} ({message})")
    if "print" in message and "campus" not in message and "home" not in message:
        if "from home" in memories:
            return Classification(route="retrieve", standalone_question=f"{message} (from home)")
        if "on campus" in memories:
            return Classification(route="retrieve", standalone_question=f"{message} (on campus)")
        return Classification(
            route="clarify",
            missing_detail="printing location",
            clarifying_question="Are you printing on campus or from home?",
            standalone_question=message,
        )
    return Classification(route="retrieve", standalone_question=message)


def _answer(prompt_value) -> AIMessage:
    text = _text(prompt_value)
    ids = re.findall(r"\[(P\d+) ", text)
    if not ids:
        return AIMessage(content="NOT_COVERED")
    return AIMessage(content=f"Stub answer. Source: {ids[0]}")


class FakeMemoryStoreManager:
    """Deterministic offline stand-in for langmem.create_memory_store_manager."""

    def __init__(self, store):
        self.store = store

    def invoke(self, payload: dict, config=None, **_kwargs):
        user_id = (config or {}).get("configurable", {}).get("user_id")
        if not user_id:
            return []
        human_texts = [
            m.content.lower()
            for m in payload.get("messages", [])
            if isinstance(m, HumanMessage)
        ]
        if not human_texts:
            return []
        latest = human_texts[-1]
        durable_cue = any(w in latest for w in ("usually", "always", "normally", "prefer", "remember", "now"))
        if not durable_cue:
            return []

        ns = namespace_for_user(user_id)
        saved = []
        if "print" in latest and "home" in latest:
            pref = UserPreference(category="printing_location", detail="Usually prints from home")
            record = {"kind": "UserPreference", "content": pref.model_dump()}
            self.store.put(ns, "printing_location", record)
            saved.append(record)
        elif "print" in latest and "campus" in latest:
            pref = UserPreference(category="printing_location", detail="Usually prints on campus")
            record = {"kind": "UserPreference", "content": pref.model_dump()}
            self.store.put(ns, "printing_location", record)
            saved.append(record)

        if any(w in latest for w in ("bullet", "concise", "short")):
            pref = UserPreference(category="response_style", detail="Prefers concise bullet-point answers")
            record = {"kind": "UserPreference", "content": pref.model_dump()}
            self.store.put(ns, "response_style", record)
            saved.append(record)

        return saved


class FakeLLM(RunnableLambda):
    def __init__(self):
        super().__init__(_answer)

    def with_structured_output(self, schema, **kwargs):
        return RunnableLambda(_classify)

    def create_memory_manager(self, store):
        return FakeMemoryStoreManager(store)
