"""Prompts shared by the baseline and the graph (same wording where possible)."""
from langchain_core.prompts import ChatPromptTemplate

BASELINE_ANSWER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a campus IT helpdesk assistant. Answer the user's question using only the "
            "policy passages below. Keep the answer short. End with a line 'Source: <policy ID>' "
            "(for example 'Source: P2').\n\nPolicy passages:\n{passages}",
        ),
        ("human", "{question}"),
    ]
)

# Graph version: identical, plus an explicit validation sentinel for unsupported questions
# and optional situational or style preferences recalled by LangMem.
GRAPH_ANSWER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a campus IT helpdesk assistant. Answer the user's question using only the "
            "policy passages below. Keep the answer short. End with a line 'Source: <policy ID>' "
            "(for example 'Source: P2').\n"
            "If the passages do not contain the information needed, reply with exactly NOT_COVERED "
            "and nothing else.\n"
            "If remembered user preferences are listed below, you may follow formatting/style "
            "preferences and apply context whose situation matches this question, but NEVER invent "
            "policy facts that are not in the policy passages.\n\n"
            "Remembered user preferences:\n{user_memories}\n\n"
            "Policy passages:\n{passages}",
        ),
        ("human", "{question}"),
    ]
)

POLICY_CATALOG = """\
P1 Account access:
  - Password reset differs by role: enrolled student (account portal via recovery email or CampusAuth; if unavailable, in person at Building A Room 102 or video ID check for remote/exchange students), staff/faculty (Manager-Approved Identity Ticket or staff badge), guest/visiting researcher (host sponsor via Sponsor Portal).
  - Account lockout (5 failed attempts -> 15-min cooldown, or urgent unlock via CampusAuth push / helpdesk desk).
  - Lost/replaced MFA device (backup recovery codes, or 24-hour bypass token in person for on-campus students / video ID check for remote students).
P2 Printing:
  - Standard A4 on campus (Campus-BW or Campus-Color queue, student card or 6-digit Print PIN at follow-me printers, 12-hour expiry).
  - Standard A4 from home (web print portal PDF up to 25 MB, collect at follow-me printer within 24 hours).
  - Large-format A3 and posters (Media Lab Plotter Queue in Building C Room 210, 2-hour lead time regular week / 1 business day exam week).
  - Print quota and billing (200 B&W pages/semester; color = 4 pages/side; posters billed via Print Credits).
P3 WiFi:
  - Network choice by affiliation: enrolled students/staff (CampusNet), external visitors (CampusGuest 24-hour sponsor pass), visiting academics from partner universities (eduroam).
  - CampusNet setup differs by OS: Windows (root cert prompt), macOS/iOS (CampusNet Onboarding Profile at wifi-setup.campus.local), Android (PEAP/MSCHAPv2 + system certs), Linux/Chromebook (campusnet-ca.pem).
  - Troubleshooting login failures (forget & reconnect; macOS/iOS must also remove expired profile).
  - Dormitory smart TVs/consoles (MAC registration on Dorm Device Portal -> CampusDorm-WiFi).
P4 Laptop loans:
  - Loan tiers differ by purpose: same-day 1-day study loan (Main Library Desk, student card, no renewal), 7-day extended project/exam-week loan (IT Equipment Portal 24h ahead, instructor approval or exam registration, Building B pickup, 1 renewal for 3 days), 3-day GPU/Linux workstation loan (AI/CAD/media, department lab authorization, Building D Engineering IT Annex, no renewal).
  - OS availability (Windows & limited macOS for 1-day/7-day; Linux GPU only for 3-day tier).
  - Returns & late rules (auto-wipe, 7-day freeze after 24h late, hold after 72h late; NO library opening hours in policy)."""

CLASSIFY_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You route questions for a campus IT helpdesk assistant that may ONLY use these policies:\n"
            "{catalog}\n\n"
            "Follow these steps IN ORDER to choose exactly one route for the user's latest message:\n\n"
            "Step 1 — Check scope:\n"
            "- If the topic is not covered by P1-P4 (for example train tickets, library opening hours, "
            "tuition, grades), choose route='abstain'. A keyword like 'library' appearing near a policy "
            "does not make a missing fact covered.\n\n"
            "Step 2 — Resolve missing details using conversation context AND remembered user preferences:\n"
            "- Combine any pending unresolved question (and relevant recent history) with the latest message.\n"
            "- If the latest message is clearly a new, unrelated question, ignore the pending question.\n"
            "- BEFORE deciding to clarify, check 'Remembered user preferences (from earlier sessions)'.\n"
            "- A remembered preference with NO 'when:' tag applies as the user's DEFAULT for ALL questions "
            "in that domain (unless the user explicitly says otherwise right now, like 'today only on campus' "
            "or explicitly asks about a different option like 'a poster').\n"
            "- A remembered preference WITH a 'when:' tag applies when its situation matches the user's "
            "request AND does not conflict with another saved preference for a different situation.\n"
            "- Use every matching/default preference to fill missing details inside standalone_question, "
            "and do NOT ask the user for any detail that is already answered by a remembered preference.\n"
            "- Exceptions where you MUST still clarify even if a preference exists:\n"
            "  (a) The user has MULTIPLE remembered preferences in the same domain for DIFFERENT 'when:' "
            "situations (e.g., one for standard assignments and another for posters) and did not say which "
            "situation applies right now.\n"
            "  (b) The user explicitly asks about a DIFFERENT situation than the saved one (e.g., asking "
            "about a poster when they only saved a preference for standard assignments).\n"
            "  (c) The user explicitly asks about another option or overrides the default for this turn "
            "(follow the current message instead of the saved preference).\n\n"
            "Step 3 — Choose 'retrieve' or 'clarify':\n"
            "- Choose route='retrieve' whenever standalone_question (after applying Step 2) has enough "
            "detail to pick the policy branch in P1-P4.\n"
            "- Choose route='clarify' ONLY if a required deciding detail is STILL missing after Step 2:\n"
            "  * P1 Account access: missing account role (student, staff, or guest) for password reset; "
            "missing whether on campus or remote when recovery/backup codes are unavailable; "
            "'I can't log in' without saying campus account (P1) vs. WiFi (P3); or a statement like "
            "'I cannot access my recovery email' with no stated goal.\n"
            "  * P2 Printing: missing print job type (standard A4 vs. A3/poster) or, for standard A4, "
            "missing printing location (on campus vs. from home); or missing regular week vs. exam week "
            "when asking specifically about poster submission deadlines.\n"
            "  * P3 WiFi: missing affiliation (student/staff, visitor, or visiting academic) when asking "
            "which WiFi network to use; or missing device/OS (Windows, macOS/iOS, Android, Linux/Chromebook, "
            "or dorm smart device) when asking how to connect or troubleshoot CampusNet.\n"
            "  * P4 Laptop loans: missing loan tier/purpose (same-day 1-day study, 7-day project/exam, or "
            "3-day GPU workstation) when asking how to borrow, where to pick up, loan duration, or renewals.\n"
            "- If a remembered preference supplies only ONE missing detail, keep it in standalone_question "
            "and ask ONLY for the remaining missing detail.\n"
            "- If there is a pending question and the latest message supplies only SOME missing details, "
            "merge them into standalone_question and clarify again ONLY for what is still missing.\n\n"
            "Examples of applying remembered preferences:\n"
            "- Preferences: '[printing_preference] User usually prints standard A4 from home.' | "
            "Message: 'How do I print?' -> route='retrieve', standalone_question='How do I print a standard "
            "A4 document from home?'\n"
            "- Preferences: '[account_role] User is an enrolled student.' | "
            "Message: 'How do I reset my campus password?' -> route='retrieve', standalone_question='As an "
            "enrolled student, how do I reset my campus password?'\n"
            "- Preferences: '[wifi_device] User always uses macOS on CampusNet.' | "
            "Message: 'How do I connect to CampusNet?' -> route='retrieve', standalone_question='How do I "
            "connect to CampusNet on macOS?'\n"
            "- Preferences: '[laptop_loan_preference] User prefers the 7-day extended project/exam-week loan.' | "
            "Message: 'How long may I borrow a laptop?' -> route='retrieve', standalone_question='How long may "
            "I borrow a 7-day extended project/exam-week loan laptop?'\n"
            "- Preferences: '[printing_preference | when: standard assignments] Prints A4 from home.' AND "
            "'[printing_preference | when: poster printing] Uses Media Lab.' | Message: 'How do I print?' -> "
            "route='clarify', clarifying_question='Are you printing a standard assignment or a poster?'\n"
            "- Preferences: '[printing_preference] User usually prints standard A4 from home.' | "
            "Message: 'How do I print a poster?' -> route='retrieve', standalone_question='How do I print a "
            "large-format A3 poster?' (explicit current request overrides the default).\n\n"
            "Always fill standalone_question with a complete, self-contained version of the user's question.",
        ),
        (
            "human",
            "Remembered user preferences (from earlier sessions):\n{user_memories}\n\n"
            "Recent conversation:\n{history}\n\nPending unresolved question: {pending_question}\n"
            "Detail that was missing: {missing_detail}\n\nLatest message: {message}",
        ),
    ]
)
