"""Deterministic stand-in for the LLM so graph wiring, state and thread isolation can be tested offline.

It tests the workflow plumbing only; answer quality is measured with the real model in run_cases.py.
"""
import re

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from graph import Classification


def _text(prompt_value) -> str:
    return prompt_value.to_string() if hasattr(prompt_value, "to_string") else str(prompt_value)


def _classify(prompt_value) -> Classification:
    text = _text(prompt_value)
    message = re.search(r"Latest message: (.*)", text).group(1).lower()
    pending = re.search(r"Pending unresolved question: (.*)", text).group(1)
    has_pending = pending.strip() != "(none)"
    if any(w in message for w in ("train", "opening hours", "tuition")):
        return Classification(route="abstain", standalone_question=message)
    if has_pending and ("campus" in message or "home" in message):
        return Classification(route="retrieve", standalone_question=f"{pending} ({message})")
    if "print" in message and "campus" not in message and "home" not in message:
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


class FakeLLM(RunnableLambda):
    def __init__(self):
        super().__init__(_answer)

    def with_structured_output(self, schema, **kwargs):
        return RunnableLambda(_classify)
