"""Deterministic stand-in for the LLM so graph wiring, state, multi-turn clarification,
thread isolation, and situational LangMem can be tested offline.

It tests the workflow plumbing only; answer quality is measured with the real model in run_cases.py.
"""
import re
from typing import Dict, List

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
        r"Remembered (?:user|student) preferences \(from earlier sessions\):\n(.*?)\n\nRecent conversation:",
        text,
        flags=re.DOTALL,
    )
    return match.group(1) if match else ""


def _history_block(text: str) -> str:
    match = re.search(
        r"Recent conversation:\n(.*?)\n\nPending unresolved question:",
        text,
        flags=re.DOTALL,
    )
    return match.group(1).lower() if match else ""


def _parse_memories(text: str) -> List[Dict[str, str]]:
    block = _memories_block(text)
    parsed: List[Dict[str, str]] = []
    for raw_line in block.splitlines():
        line = raw_line.strip()
        if not line.startswith("- "):
            continue
        item = line[2:].strip()
        match = re.match(r"\[([^|\]]+?)(?:\s*\|\s*when:\s*([^\]]+))?\]\s*(.+)", item)
        if not match:
            continue
        parsed.append(
            {
                "category": match.group(1).strip().lower(),
                "situation": (match.group(2) or "general").strip().lower(),
                "detail": match.group(3).strip().lower(),
            }
        )
    return parsed


def _memories_for_category(memories: List[Dict[str, str]], category: str) -> List[Dict[str, str]]:
    return [m for m in memories if m["category"] == category]


def _has_any(text: str, keywords) -> bool:
    return any(word in text for word in keywords)


def _is_one_off_override(text: str) -> bool:
    return _has_any(
        text,
        ("today only", "just this once", "for today", "just today", "but today", "normally", "usually"),
    ) and _has_any(text, ("today", "right now", "this once", "this time"))


def _classify_printing(combined: str, memories: List[Dict[str, str]]) -> Classification:
    if _has_any(combined, ("quota", "billing", "billed", "credit")):
        return Classification(route="retrieve", standalone_question=combined)
    print_prefs = _memories_for_category(memories, "printing_preference")
    is_poster = _has_any(combined, ("poster", "a3", "large-format", "large format", "diagram", "plotter"))
    is_standard = _has_any(combined, ("a4", "standard", "black and white", "black-and-white", "b&w", "color"))
    is_assignment = _has_any(combined, ("assignment", "essay", "homework", "coursework", "paper"))
    has_campus = "on campus" in combined or "campus printer" in combined or combined.strip() == "campus"
    has_home = "from home" in combined or "at home" in combined or "off campus" in combined
    has_location = has_campus or has_home
    has_deadline_q = _has_any(combined, ("how early", "deadline", "how far in advance", "when do i need to submit"))

    if is_poster:
        if has_deadline_q and not _has_any(combined, ("exam", "regular")):
            return Classification(
                route="clarify",
                missing_detail="whether this is during a regular study week or exam week",
                clarifying_question="Are you submitting the poster during a regular study week or exam week?",
                standalone_question=combined,
            )
        return Classification(route="retrieve", standalone_question=f"{combined} (large-format A3 poster Media Lab)")

    # Explicit one-off override or fully specified standard A4 request.
    if has_location and (is_standard or is_assignment):
        return Classification(route="retrieve", standalone_question=combined)

    # Specific assignment/coursework request: check matching situational preference.
    if is_assignment:
        for pref in print_prefs:
            if _has_any(pref["situation"], ("assignment", "coursework", "standard", "general")):
                return Classification(
                    route="retrieve",
                    standalone_question=f"{combined} ({pref['detail']})",
                )
        if not has_location:
            return Classification(
                route="clarify",
                missing_detail="printing location (on campus or from home)",
                clarifying_question="Are you printing your standard A4 assignment on campus or from home?",
                standalone_question=combined,
            )
        return Classification(route="retrieve", standalone_question=combined)

    # Location is known (e.g., "How do I print on campus?"), but job type is missing.
    if has_location and not is_standard:
        if not _is_one_off_override(combined):
            for pref in print_prefs:
                if pref["situation"] == "general" and _has_any(pref["detail"], ("a4", "standard")):
                    return Classification(
                        route="retrieve",
                        standalone_question=f"{combined} (standard A4)",
                    )
        return Classification(
            route="clarify",
            missing_detail="print job type (standard A4 or large-format A3/poster)",
            clarifying_question="Are you printing a standard A4 document or a large-format A3/poster?",
            standalone_question=combined,
        )

    # Standard A4 is known, but location is missing.
    if is_standard and not has_location:
        for pref in print_prefs:
            if _has_any(pref["situation"], ("assignment", "standard", "general")):
                if "from home" in pref["detail"]:
                    return Classification(route="retrieve", standalone_question=f"{combined} (standard A4 from home)")
                if "on campus" in pref["detail"]:
                    return Classification(route="retrieve", standalone_question=f"{combined} (standard A4 on campus)")
        return Classification(
            route="clarify",
            missing_detail="printing location (on campus or from home)",
            clarifying_question="Are you printing on campus or from home?",
            standalone_question=combined,
        )

    # Neither location nor job type was stated: consult situational memories.
    distinct_situations = {p["situation"] for p in print_prefs}
    if len(distinct_situations) >= 2:
        return Classification(
            route="clarify",
            missing_detail="which printing situation applies (standard assignment or poster/A3)",
            clarifying_question="Are you printing a standard assignment or a large-format A3/poster?",
            standalone_question=combined,
        )
    if len(print_prefs) == 1:
        pref = print_prefs[0]
        if pref["situation"] == "general":
            return Classification(
                route="retrieve",
                standalone_question=f"{combined} ({pref['detail']})",
            )
        return Classification(
            route="clarify",
            missing_detail="whether this matches your usual printing situation or another print type",
            clarifying_question=(
                f"Is this for {pref['situation']}, or a different print type (standard A4 vs. A3/poster)?"
            ),
            standalone_question=combined,
        )

    return Classification(
        route="clarify",
        missing_detail="printing location (on campus or from home) and print job type (standard A4 or A3/poster)",
        clarifying_question="Are you printing on campus or from home, and is it a standard A4 document or an A3/poster?",
        standalone_question=combined,
    )


def _classify_wifi(combined: str, memories: List[Dict[str, str]]) -> Classification:
    role_prefs = _memories_for_category(memories, "account_role")
    device_prefs = _memories_for_category(memories, "wifi_device")

    if _has_any(combined, ("console", "smart tv", "media stick", "dorm", "dormitory")):
        return Classification(route="retrieve", standalone_question=f"{combined} (dormitory smart device CampusDorm-WiFi)")

    asking_network = _has_any(combined, ("which wifi", "which network", "what wifi", "what network"))
    has_role = _has_any(combined, ("student", "staff", "faculty", "visitor", "guest", "visiting", "academic", "eduroam"))
    if asking_network:
        if has_role:
            return Classification(route="retrieve", standalone_question=combined)
        if role_prefs:
            return Classification(
                route="retrieve",
                standalone_question=f"{combined} ({role_prefs[0]['detail']})",
            )
        return Classification(
            route="clarify",
            missing_detail="user affiliation (enrolled student/staff, external visitor, or visiting academic)",
            clarifying_question="Are you an enrolled student or staff member, an external visitor, or a visiting academic?",
            standalone_question=combined,
        )

    has_os = _has_any(
        combined,
        ("windows", "macos", "macbook", "mac", "ios", "iphone", "ipad", "android", "linux", "chromebook"),
    )
    if has_os:
        return Classification(route="retrieve", standalone_question=combined)

    if len(device_prefs) == 1:
        return Classification(
            route="retrieve",
            standalone_question=f"{combined} ({device_prefs[0]['detail']})",
        )
    if len(device_prefs) >= 2:
        return Classification(
            route="clarify",
            missing_detail="which device you are connecting to WiFi",
            clarifying_question="Which of your devices are you connecting to CampusNet WiFi?",
            standalone_question=combined,
        )

    return Classification(
        route="clarify",
        missing_detail="device operating system (Windows, macOS/iOS, Android, Linux/Chromebook, or dorm smart device)",
        clarifying_question=(
            "Which device or operating system are you using (Windows, macOS/iOS, Android, Linux/Chromebook, or a dorm smart device)?"
        ),
        standalone_question=combined,
    )


def _classify_laptop_loan(combined: str, memories: List[Dict[str, str]]) -> Classification:
    loan_prefs = _memories_for_category(memories, "laptop_loan_preference")
    has_same_day = _has_any(combined, ("same-day", "same day", "1-day", "1 day", "one day", "study loan", "daily study"))
    has_extended = _has_any(combined, ("7-day", "7 day", "extended", "project", "exam"))
    has_gpu = _has_any(combined, ("gpu", "workstation", "linux", "3-day", "3 day", "cuda", "ai ", "cad"))

    if has_same_day or has_extended or has_gpu:
        return Classification(route="retrieve", standalone_question=combined)

    # Check if a single general memory resolves the loan tier; otherwise clarify.
    if len(loan_prefs) == 1 and loan_prefs[0]["situation"] == "general":
        return Classification(
            route="retrieve",
            standalone_question=f"{combined} ({loan_prefs[0]['detail']})",
        )
    if len(loan_prefs) >= 2:
        return Classification(
            route="clarify",
            missing_detail="which laptop loan situation applies (same-day study, 7-day project/exam, or 3-day GPU)",
            clarifying_question="Is this for a same-day study loan, a 7-day project/exam loan, or a 3-day GPU workstation loan?",
            standalone_question=combined,
        )

    return Classification(
        route="clarify",
        missing_detail="laptop loan tier (same-day 1-day study, 7-day project/exam, or 3-day GPU workstation)",
        clarifying_question=(
            "Which laptop loan do you need: a same-day 1-day study loan, a 7-day project/exam-week loan, or a 3-day GPU workstation?"
        ),
        standalone_question=combined,
    )


def _classify_account(combined: str, memories: List[Dict[str, str]]) -> Classification:
    role_prefs = _memories_for_category(memories, "account_role")

    if "recovery email" in combined and not _has_any(combined, ("reset", "password", "update", "change", "mfa")):
        return Classification(
            route="clarify",
            missing_detail="what you are trying to do with your account",
            clarifying_question="Are you trying to reset your password or update your recovery email?",
            standalone_question=combined,
        )

    if _has_any(combined, ("lockout", "locked out", "locked")):
        return Classification(route="retrieve", standalone_question=combined)

    if _has_any(combined, ("mfa", "two-factor", "authenticator", "2fa")):
        has_backup_info = _has_any(combined, ("backup", "code", "on campus", "remote", "exchange"))
        if has_backup_info:
            return Classification(route="retrieve", standalone_question=combined)
        return Classification(
            route="clarify",
            missing_detail="whether you have backup recovery codes and whether you are on campus or remote",
            clarifying_question="Do you still have your backup recovery codes, and are you on campus or remote?",
            standalone_question=combined,
        )

    has_role = _has_any(combined, ("student", "staff", "faculty", "guest", "visiting", "researcher"))
    if "password" in combined and "reset" in combined:
        if has_role:
            return Classification(route="retrieve", standalone_question=combined)
        if role_prefs:
            return Classification(
                route="retrieve",
                standalone_question=f"{combined} ({role_prefs[0]['detail']})",
            )
        return Classification(
            route="clarify",
            missing_detail="account role (enrolled student, staff/faculty, or guest/visiting researcher)",
            clarifying_question="Is this password reset for an enrolled student, staff/faculty, or guest/visiting account?",
            standalone_question=combined,
        )

    return Classification(route="retrieve", standalone_question=combined)


def _classify(prompt_value) -> Classification:
    text = _text(prompt_value)
    message = re.search(r"Latest message: (.*)", text).group(1).strip()
    low_msg = message.lower()
    pending = re.search(r"Pending unresolved question: (.*)", text).group(1).strip()
    has_pending = pending != "(none)"
    memories = _parse_memories(text)
    history = _history_block(text)

    if _has_any(low_msg, ("train", "opening hours", "tuition", "grade", "refund")):
        return Classification(route="abstain", standalone_question=message)

    combined = f"{pending} ({message})" if has_pending else message
    if not has_pending and "recovery email" in low_msg and _has_any(history, ("password", "reset")):
        combined = f"student password reset ({message})"
    low_combined = combined.lower()

    if _has_any(low_combined, ("can't log in", "cannot log in", "cant log in")) and not _has_any(
        low_combined, ("wifi", "wi-fi", "campusnet", "account", "password", "portal")
    ):
        return Classification(
            route="clarify",
            missing_detail="what service you cannot log in to (campus account or CampusNet WiFi)",
            clarifying_question="Are you having trouble logging in to your campus account or CampusNet WiFi?",
            standalone_question=combined,
        )

    if _has_any(low_combined, ("print", "printer", "poster", "plotter", "a3", "a4")):
        return _classify_printing(low_combined, memories)

    if _has_any(low_combined, ("wifi", "wi-fi", "campusnet", "eduroam", "campusguest", "dorm")):
        return _classify_wifi(low_combined, memories)

    if _has_any(low_combined, ("laptop", "borrow", "loan", "macbook", "workstation", "gpu")):
        return _classify_laptop_loan(low_combined, memories)

    if _has_any(low_combined, ("password", "recovery email", "mfa", "authenticator", "lockout", "locked", "account")):
        return _classify_account(low_combined, memories)

    return Classification(route="retrieve", standalone_question=combined)


def _answer(prompt_value) -> AIMessage:
    text = _text(prompt_value)
    ids = re.findall(r"\[(P\d+) ", text)
    if not ids:
        return AIMessage(content="NOT_COVERED")
    return AIMessage(content=f"Stub answer. Source: {ids[0]}")


def _put_preference(store, ns, key: str, category: str, situation: str, detail: str) -> Dict:
    pref = UserPreference(category=category, situation=situation, detail=detail)
    record = {"kind": "UserPreference", "content": pref.model_dump()}
    store.put(ns, key, record)
    return record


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
        if _is_one_off_override(latest):
            return []

        durable_cue = _has_any(
            latest,
            ("usually", "always", "normally", "prefer", "remember", "now", "i am a ", "i'm a "),
        )
        if not durable_cue:
            return []

        ns = namespace_for_user(user_id)
        saved: List[Dict] = []

        # Printing situational preferences
        if _has_any(latest, ("assignment", "coursework")) and "from home" in latest:
            saved.append(
                _put_preference(
                    self.store,
                    ns,
                    "printing_preference:standard assignments",
                    "printing_preference",
                    "standard assignments",
                    "Usually prints standard A4 from home via the web print portal",
                )
            )
        elif _has_any(latest, ("assignment", "coursework")) and "on campus" in latest:
            saved.append(
                _put_preference(
                    self.store,
                    ns,
                    "printing_preference:standard assignments",
                    "printing_preference",
                    "standard assignments",
                    "Usually prints standard A4 on campus",
                )
            )
        elif "print" in latest and "from home" in latest:
            saved.append(
                _put_preference(
                    self.store,
                    ns,
                    "printing_preference:general",
                    "printing_preference",
                    "general",
                    "Usually prints standard A4 from home",
                )
            )
        elif "print" in latest and "on campus" in latest:
            saved.append(
                _put_preference(
                    self.store,
                    ns,
                    "printing_preference:general",
                    "printing_preference",
                    "general",
                    "Usually prints standard A4 on campus",
                )
            )

        if _has_any(latest, ("poster", "a3")) and _has_any(latest, ("media lab", "plotter", "building c")):
            saved.append(
                _put_preference(
                    self.store,
                    ns,
                    "printing_preference:poster printing",
                    "printing_preference",
                    "poster printing",
                    "Uses the Media Lab A3 plotter in Building C",
                )
            )

        # WiFi OS preferences
        if _has_any(latest, ("macos", "macbook")) and _has_any(latest, ("wifi", "wi-fi", "campusnet", "laptop")):
            saved.append(
                _put_preference(
                    self.store,
                    ns,
                    "wifi_device:daily laptop",
                    "wifi_device",
                    "daily laptop WiFi",
                    "Uses macOS on CampusNet",
                )
            )
        elif "linux" in latest and _has_any(latest, ("wifi", "wi-fi", "campusnet")):
            saved.append(
                _put_preference(
                    self.store,
                    ns,
                    "wifi_device:linux laptop",
                    "wifi_device",
                    "daily laptop WiFi",
                    "Uses Linux on CampusNet",
                )
            )

        # Laptop loan preferences
        if _has_any(latest, ("gpu", "ai", "coding")) and _has_any(latest, ("loan", "borrow", "workstation", "linux")):
            saved.append(
                _put_preference(
                    self.store,
                    ns,
                    "laptop_loan_preference:ai project",
                    "laptop_loan_preference",
                    "AI or coding project loan",
                    "Prefers a 3-day Linux GPU workstation from Building D",
                )
            )
        elif _has_any(latest, ("study", "same-day", "same day")) and _has_any(latest, ("loan", "borrow", "laptop")):
            saved.append(
                _put_preference(
                    self.store,
                    ns,
                    "laptop_loan_preference:same-day study",
                    "laptop_loan_preference",
                    "same-day study loan",
                    "Prefers a 1-day study loan from the Main Library Desk",
                )
            )

        # Account role preference
        if _has_any(latest, ("enrolled student", "i am a student", "i'm a student")):
            saved.append(
                _put_preference(
                    self.store,
                    ns,
                    "account_role:general",
                    "account_role",
                    "general",
                    "Enrolled student",
                )
            )

        # Response style preference
        if _has_any(latest, ("bullet", "concise", "short")):
            saved.append(
                _put_preference(
                    self.store,
                    ns,
                    "response_style:general",
                    "response_style",
                    "general",
                    "Prefers concise bullet-point answers",
                )
            )

        return saved


class FakeLLM(RunnableLambda):
    def __init__(self):
        super().__init__(_answer)

    def with_structured_output(self, schema, **kwargs):
        return RunnableLambda(_classify)

    def create_memory_manager(self, store):
        return FakeMemoryStoreManager(store)
