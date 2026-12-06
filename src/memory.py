"""Long-term user memory using LangMem and LangGraph's BaseStore.

Short-term memory (MemorySaver) persists conversation state within one thread_id.
Long-term memory (LangMem + InMemoryStore) extracts durable, non-sensitive student
preferences (such as usual printing location or preferred answer style) and stores
them under a user-scoped namespace so later threads for the same user_id can recall
them without leaking context to other users or anonymous threads.
"""
from typing import List, Literal, Optional, Tuple

from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore
from langmem import create_memory_store_manager
from pydantic import BaseModel, Field

MEMORY_NAMESPACE_TEMPLATE: Tuple[str, ...] = ("helpdesk", "{user_id}", "memories")

MEMORY_INSTRUCTIONS = (
    "Extract only durable, non-sensitive student helpdesk preferences or recurring context "
    "that the student explicitly states (for example: whether they usually print on campus "
    "or from home, whether they prefer concise bullet-point answers, or what device/OS they use).\n"
    "Rules:\n"
    "- Update or replace an existing preference if the student changes it.\n"
    "- Do NOT store one-off questions, answers to a single clarifying question unless stated as "
    "a general habit/preference, helpdesk policy facts (P1-P4), passwords, email addresses, "
    "or any personal/sensitive data.\n"
    "- If the turn contains no durable preference, make no memory changes."
)


class UserPreference(BaseModel):
    """A durable, non-sensitive student preference remembered across sessions."""

    category: Literal["printing_location", "response_style", "device_context", "other"] = Field(
        description="Preference category, e.g. 'printing_location' or 'response_style'."
    )
    detail: str = Field(
        description="Short factual statement of the preference, e.g. 'Usually prints from home'."
    )


def namespace_for_user(user_id: str) -> Tuple[str, ...]:
    """Resolve the LangGraph Store namespace for a specific user."""
    return ("helpdesk", user_id, "memories")


def build_memory_store() -> InMemoryStore:
    """Create the LangGraph long-term memory store used by LangMem."""
    return InMemoryStore()


def build_memory_manager(llm, store: BaseStore):
    """Build a LangMem MemoryStoreManager backed by the LangGraph store.

    Real LangChain chat models use langmem.create_memory_store_manager directly.
    Offline test doubles (FakeLLM) can supply their own deterministic manager
    targeting the exact same store and UserPreference record format.
    """
    if hasattr(llm, "create_memory_manager"):
        return llm.create_memory_manager(store)
    return create_memory_store_manager(
        llm,
        schemas=[UserPreference],
        instructions=MEMORY_INSTRUCTIONS,
        namespace=MEMORY_NAMESPACE_TEMPLATE,
        store=store,
        enable_inserts=True,
        enable_deletes=True,
    )


def _format_record(value: dict) -> str:
    content = value.get("content", value) if isinstance(value, dict) else value
    if isinstance(content, dict):
        category = content.get("category")
        detail = content.get("detail")
        if category and detail:
            return f"[{category}] {detail}"
        if detail:
            return str(detail)
    return str(content)


def load_user_memories(store: Optional[BaseStore], user_id: Optional[str]) -> List[str]:
    """Read all stored LangMem preferences for a user_id (empty if anonymous)."""
    if not store or not user_id:
        return []
    items = store.search(namespace_for_user(user_id), limit=20)
    return [_format_record(item.value) for item in items]


def clear_user_memories(store: Optional[BaseStore], user_id: Optional[str]) -> int:
    """Delete all stored memories for a user_id and return how many were removed."""
    if not store or not user_id:
        return 0
    ns = namespace_for_user(user_id)
    items = list(store.search(ns, limit=100))
    for item in items:
        store.delete(ns, item.key)
    return len(items)


def format_memories(memories: List[str]) -> str:
    """Format remembered preferences for injection into prompts."""
    if not memories:
        return "(none)"
    return "\n".join(f"- {item}" for item in memories)
