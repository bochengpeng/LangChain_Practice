"""Long-term user memory using LangMem and LangGraph's BaseStore.

Short-term memory (MemorySaver) persists conversation state within one thread_id.
Long-term memory (LangMem + BaseStore) extracts durable, non-sensitive user
preferences (such as usual printing location, device OS, role, or preferred answer
style) and stores them under a user-scoped namespace so later threads for the same
user_id can recall them without leaking context to other users or anonymous threads.
"""
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
from typing import Dict, List, Literal, Optional, Tuple

from langgraph.store.base import BaseStore, Item
from langgraph.store.memory import InMemoryStore
from langmem import create_memory_store_manager
from pydantic import BaseModel, Field

from config import ROOT

log = logging.getLogger("helpdesk.memory")

DEFAULT_MEMORY_STORE_PATH: Path = ROOT / ".langmem_store.json"
MEMORY_NAMESPACE_TEMPLATE: Tuple[str, ...] = ("helpdesk", "{user_id}", "memories")

MEMORY_INSTRUCTIONS = (
    "Extract only durable, non-sensitive campus IT preferences or recurring context "
    "that the user explicitly states (for example: their role such as enrolled student, "
    "remote exchange student, staff, or guest; preferred account verification method; "
    "usual printing location or format; device/OS used for campus WiFi or dorms; "
    "preferred laptop loan tier/OS; or preferred answer style).\n"
    "Rules:\n"
    "- Default 'situation' to 'general' whenever the user states a broad preference without "
    "naming a specific sub-situation (for example: 'I usually print standard A4 from home' -> "
    "situation='general'; 'I use macOS' -> situation='general'; 'I am an enrolled student' -> "
    "situation='general').\n"
    "- ONLY set a specific 'situation' (such as 'standard assignments', 'poster printing', "
    "'dorm smart devices', 'same-day study loan', or 'AI or coding project loan') when the user "
    "explicitly qualifies WHEN that preference applies (for example: 'for posters I always use "
    "the Media Lab' -> situation='poster printing').\n"
    "- Keep separate records in the same category when they apply to DIFFERENT explicit situations.\n"
    "- Update or replace an existing preference when the user changes their preference for the SAME situation.\n"
    "- Do NOT overwrite a durable preference when the user describes a one-off exception "
    "(e.g. 'today only', 'just this once', 'normally X but right now Y').\n"
    "- Do NOT store one-off questions, bare one-word answers to a clarifying question (such as "
    "'On campus.' with no habit/identity statement), helpdesk policy facts (P1-P4), passwords, "
    "email addresses, or any personal/sensitive data.\n"
    "- If the turn contains no new or changed durable preference, make NO changes and keep all existing memories."
)


class UserPreference(BaseModel):
    """A durable, non-sensitive user preference remembered across sessions."""

    category: Literal[
        "account_role",
        "account_verification",
        "printing_preference",
        "wifi_device",
        "laptop_loan_preference",
        "response_style",
        "other",
    ] = Field(
        description="Preference category matching a campus IT domain or response style."
    )
    situation: str = Field(
        default="general",
        description=(
            "Use 'general' unless the user explicitly names a narrower condition such as "
            "'standard assignments', 'poster printing', 'dorm smart devices', "
            "'same-day study loan', or 'AI or coding project loan'."
        ),
    )
    detail: str = Field(
        description="Short factual statement of the preference in that situation."
    )


class JsonFileStore(InMemoryStore):
    """InMemoryStore backed by a local JSON file so memories survive app restarts."""

    def __init__(self, path: Path):
        super().__init__()
        self.path = Path(path)
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            records = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            log.warning("Could not load saved memories from %s: %s", self.path, exc)
            return
        if not isinstance(records, list):
            return
        now = datetime.now(timezone.utc)
        for entry in records:
            namespace = tuple(entry.get("namespace", ()))
            key = entry.get("key")
            value = entry.get("value")
            if not namespace or not isinstance(key, str) or not isinstance(value, dict):
                continue
            self._data[namespace][key] = Item(
                value=dict(value),
                key=key,
                namespace=namespace,
                created_at=now,
                updated_at=now,
            )

    def _save(self) -> None:
        records = []
        for namespace, bucket in self._data.items():
            for key, item in bucket.items():
                records.append(
                    {
                        "namespace": list(namespace),
                        "key": key,
                        "value": item.value,
                    }
                )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
        tmp_path.replace(self.path)

    def _apply_put_ops(self, put_ops) -> None:
        super()._apply_put_ops(put_ops)
        if put_ops:
            self._save()


def namespace_for_user(user_id: str) -> Tuple[str, ...]:
    """Resolve the LangGraph Store namespace for a specific user."""
    return ("helpdesk", user_id, "memories")


def build_memory_store(path: Optional[Path] = None) -> InMemoryStore:
    """Create the LangGraph long-term memory store used by LangMem.

    When path is provided, memories are persisted to that local JSON file so they
    survive restarts. When path is None (default), a fresh in-memory store is used.
    """
    if path is not None:
        return JsonFileStore(path)
    return InMemoryStore()


def build_memory_manager(llm, store: BaseStore):
    """Build a LangMem MemoryStoreManager backed by the LangGraph store.

    Real LangChain chat models use langmem.create_memory_store_manager directly
    with enable_deletes=False so routine turns in new threads cannot accidentally
    delete existing preferences (updates and explicit clearing remain supported).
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
        enable_deletes=False,
    )


def _record_to_dict(value: dict) -> Optional[Dict[str, str]]:
    content = value.get("content", value) if isinstance(value, dict) else value
    if not isinstance(content, dict):
        return None
    category = str(content.get("category") or "other").strip()
    situation = str(content.get("situation") or "general").strip() or "general"
    detail = str(content.get("detail") or "").strip()
    if not detail:
        return None
    return {"category": category, "situation": situation, "detail": detail}


def format_memory_record(record: Dict[str, str]) -> str:
    """Format a structured preference record for prompt injection and UI display."""
    category = record.get("category", "")
    situation = (record.get("situation") or "").strip()
    detail = record.get("detail", "")
    if category and detail:
        if situation and situation.lower() != "general":
            return f"[{category} | when: {situation}] {detail}"
        return f"[{category}] {detail}"
    return str(detail)


def _format_record(value: dict) -> str:
    parsed = _record_to_dict(value)
    if parsed is not None:
        return format_memory_record(parsed)
    content = value.get("content", value) if isinstance(value, dict) else value
    return str(content)


def load_user_memory_records(store: Optional[BaseStore], user_id: Optional[str]) -> List[Dict[str, str]]:
    """Read structured LangMem preference records for a user_id (empty if anonymous)."""
    if not store or not user_id:
        return []
    items = store.search(namespace_for_user(user_id), limit=20)
    records: List[Dict[str, str]] = []
    for item in items:
        parsed = _record_to_dict(item.value)
        if parsed is not None:
            records.append(parsed)
    return records


def load_user_memories(store: Optional[BaseStore], user_id: Optional[str]) -> List[str]:
    """Read all stored LangMem preferences for a user_id (empty if anonymous)."""
    return [format_memory_record(record) for record in load_user_memory_records(store, user_id)]


def _contains_any(text: str, words: Tuple[str, ...]) -> bool:
    return any(word in text for word in words)


_OVERRIDE_CUES: Tuple[str, ...] = (
    "today only",
    "just this once",
    "for today",
    "just today",
    "right now",
    "this time",
)

_SITUATION_STOPWORDS = frozenset(
    {"a", "an", "and", "for", "from", "in", "my", "of", "on", "or", "the", "to", "with", "standard", "printing"}
)


def _is_explicit_override_or_narrow(question_low: str, category: str) -> bool:
    if _contains_any(question_low, _OVERRIDE_CUES):
        return True
    if category == "printing_preference":
        return _contains_any(question_low, ("poster", "a3", "large-format", "large format", "plotter", "quota", "billing", "on campus", "from home"))
    if category == "account_role":
        return _contains_any(question_low, ("student", "staff", "faculty", "guest", "visiting", "researcher", "exchange"))
    if category == "wifi_device":
        return _contains_any(question_low, ("windows", "macos", "macbook", "ios", "iphone", "ipad", "android", "linux", "chromebook", "dorm", "console", "smart tv"))
    if category == "laptop_loan_preference":
        return _contains_any(question_low, ("same-day", "same day", "1-day", "1 day", "one day", "7-day", "7 day", "extended", "project", "exam", "gpu", "workstation", "3-day", "3 day", "linux"))
    return False


def _situation_matches_question(situation: str, question_low: str) -> bool:
    words = [w for w in situation.lower().replace("/", " ").split() if len(w) >= 3 and w not in _SITUATION_STOPWORDS]
    if not words:
        return False
    return any(word.rstrip("s") in question_low for word in words)


def _matching_preference(
    records: List[Dict[str, str]],
    category: str,
    question_low: str,
) -> Optional[Dict[str, str]]:
    candidates = [r for r in records if r.get("category") == category]
    if not candidates:
        return None
    if _is_explicit_override_or_narrow(question_low, category):
        return None

    specific_matches = [
        r for r in candidates
        if r.get("situation", "general").lower() != "general"
        and _situation_matches_question(r.get("situation", ""), question_low)
    ]
    if len(specific_matches) == 1:
        return specific_matches[0]
    if len(specific_matches) > 1:
        return None

    distinct_situations = {r.get("situation", "general").lower() for r in candidates}
    if len(distinct_situations) >= 2:
        return None

    only = candidates[0]
    if only.get("situation", "general").lower() == "general":
        return only
    return None


def _printing_preference_is_complete(detail_low: str) -> bool:
    has_format = _contains_any(detail_low, ("a4", "standard", "poster", "a3", "media lab", "plotter"))
    has_location = _contains_any(detail_low, ("from home", "on campus", "web print", "media lab", "plotter"))
    return has_format and has_location


def _wifi_preference_is_complete(detail_low: str) -> bool:
    return _contains_any(detail_low, ("windows", "macos", "macbook", "ios", "iphone", "ipad", "android", "linux", "chromebook", "dorm", "console", "smart tv"))


def _loan_preference_is_complete(detail_low: str) -> bool:
    return _contains_any(detail_low, ("1-day", "1 day", "one day", "same-day", "same day", "study", "7-day", "7 day", "extended", "project", "exam", "3-day", "3 day", "gpu", "workstation", "linux"))


def resolve_clarify_with_memories(question: str, records: List[Dict[str, str]]) -> Optional[str]:
    """Deterministically apply a non-conflicting remembered preference when the LLM still chose clarify.

    Returns an enriched standalone question if a single unambiguous preference supplies the
    missing deciding detail for the question's domain, or None to keep clarifying.
    """
    if not question or not records:
        return None
    q_low = question.lower().strip()

    # Cross-domain or goal-less ambiguity: always let the assistant ask the user.
    if _contains_any(q_low, ("can't log in", "cannot log in", "cant log in")) and not _contains_any(
        q_low, ("wifi", "wi-fi", "campusnet", "account", "password", "portal")
    ):
        return None
    if "recovery email" in q_low and not _contains_any(q_low, ("reset", "password", "update", "change", "mfa")):
        return None

    # P2: Printing
    if _contains_any(q_low, ("print", "printer")):
        pref = _matching_preference(records, "printing_preference", q_low)
        if pref and _printing_preference_is_complete(pref["detail"].lower()):
            return f"{question} (Remembered preference: {pref['detail']})"
        return None

    # P3: WiFi network choice or CampusNet OS setup
    if _contains_any(q_low, ("wifi", "wi-fi", "campusnet")):
        if _contains_any(q_low, ("which wifi", "which network", "what wifi", "what network")):
            role_pref = _matching_preference(records, "account_role", q_low)
            if role_pref:
                return f"{question} (Remembered preference: {role_pref['detail']})"
            return None
        wifi_pref = _matching_preference(records, "wifi_device", q_low)
        if wifi_pref and _wifi_preference_is_complete(wifi_pref["detail"].lower()):
            return f"{question} (Remembered preference: {wifi_pref['detail']})"
        return None

    # P4: Laptop loans (never override the library opening hours trap)
    if _contains_any(q_low, ("laptop", "borrow", "loan")) and "opening hours" not in q_low:
        loan_pref = _matching_preference(records, "laptop_loan_preference", q_low)
        if loan_pref and _loan_preference_is_complete(loan_pref["detail"].lower()):
            return f"{question} (Remembered preference: {loan_pref['detail']})"
        return None

    # P1: Password reset role
    if "password" in q_low and "reset" in q_low:
        role_pref = _matching_preference(records, "account_role", q_low)
        if role_pref:
            return f"{question} (Remembered preference: {role_pref['detail']})"
        return None

    return None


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
