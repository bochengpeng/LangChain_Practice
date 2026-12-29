# How LangChain, LangGraph, and LangMem Are Used in the Campus IT Helpdesk

## Project context

This project is a fictional **Campus IT Helpdesk Assistant** that answers user
questions strictly from four synthetic policy documents in `data/`:

- **P1 - Account access** (`data/P1_account_access.md`) — student, staff, and guest password resets; lockouts; lost MFA devices; verification methods.
- **P2 - Printing** (`data/P2_printing.md`) — standard A4 on campus vs. from home; large-format A3/poster printing at the Media Lab; print quota and billing.
- **P3 - WiFi** (`data/P3_wifi.md`) — CampusNet vs. CampusGuest vs. eduroam; OS-specific setup (Windows, macOS/iOS, Android, Linux/Chromebook); troubleshooting; dormitory smart devices.
- **P4 - Laptop loans** (`data/P4_laptop_loans.md`) — 1-day study loans, 7-day project/exam loans, and 3-day Linux GPU workstation loans; OS availability; renewals and late rules (intentionally omitting library opening hours as a retrieval trap).

Because each policy branches on details such as user role, print job type,
device OS, or loan tier, a broad question such as:

> How do I print?

cannot be answered reliably in one shot. The assistant must **ask clarifying
questions** when key details are missing, **retrieve and cite** the supporting
policy (`Source: Pn`), **abstain** when a topic is outside `P1`–`P4`, and
**remember situational user preferences** across separate conversations when a
user ID is provided.

To demonstrate the value of stateful orchestration, the project compares a
fixed, stateless **LangChain baseline** against a stateful **LangGraph + LangMem
workflow**.

---

## What LangChain does

LangChain handles the **document retrieval, prompt construction, model calls,
and output parsing** across both the baseline and the graph nodes:

1. **Document loading and splitting (`src/retrieval.py`):**
   `MarkdownHeaderTextSplitter` splits `data/P1`–`P4` by `##` headers into 21
   focused LangChain `Document` chunks, attaching `source` (`P1`–`P4`), `title`,
   and `file` metadata to each chunk.
2. **Retrieval (`src/retrieval.py`):**
   `PolicyRetriever` subclasses LangChain's `BaseRetriever` and uses BM25
   keyword search (`k=4`, `min_score=0.5`) with simple stemming and stemmed
   generic words so off-topic queries and isolated fragments return no passages.
3. **Model configuration (`src/config.py`):**
   `get_llm()` creates a `ChatGoogleGenerativeAI` chat model (defaulting to
   `gemini-3.5-flash-lite`) using `GOOGLE_API_KEY` from `.env`.
4. **Prompt templates (`src/prompts.py`):**
   `ChatPromptTemplate` defines `BASELINE_ANSWER_PROMPT`, `GRAPH_ANSWER_PROMPT`,
   and `CLASSIFY_PROMPT` (which embeds `POLICY_CATALOG`, remembered situational
   preferences, recent history, and any pending unresolved question).
5. **Structured routing and output parsing (`src/graph.py`, `src/baseline.py`):**
   - `CLASSIFY_PROMPT | llm.with_structured_output(Classification)` parses the
     router's decision into a Pydantic `Classification` schema with `route`
     (`clarify`, `retrieve`, or `abstain`), `missing_detail`,
     `standalone_question`, and `clarifying_question`.
   - `GRAPH_ANSWER_PROMPT | llm | StrOutputParser()` (and the baseline's
     `RunnableLambda` + `BASELINE_ANSWER_PROMPT | llm | StrOutputParser()`)
     converts model responses into clean text ending with `Source: Pn` (or
     `NOT_COVERED`).

LangChain does **not** manage multi-turn conversation state or decide whether to
clarify, retrieve, or abstain on its own—in `src/baseline.py`, the fixed chain
always retrieves and answers with no memory between turns.

Main LangChain files:

- `src/config.py`
- `src/retrieval.py`
- `src/prompts.py`
- `src/baseline.py`

---

## What LangGraph does

LangGraph provides the **stateful control flow and short-term thread memory**
around the LangChain components using `StateGraph(AgentState)`.

The graph has **six nodes**:

1. **`classify`** — loads the user's long-term memories (if `user_id` is set),
   formats recent chat history, combines any `pending_question` with the latest
   message, and calls the structured classifier to choose a route.
2. **`clarify`** — asks a focused clarifying question and saves the unresolved
   (or partially merged) question in `pending_question` for the next turn.
3. **`retrieve`** — queries `PolicyRetriever` (`k=4`), stores `retrieved_sources`
   and `retrieved_passages`, and clears `pending_question` and `missing_detail`.
4. **`answer`** — sends the retrieved passages and matched preferences to the
   answer chain and checks that the reply is neither `NOT_COVERED` nor missing a
   valid `Source: Pn` citation; otherwise it converts the turn into `abstain`.
5. **`abstain`** — returns the fixed `ABSTAIN_MESSAGE` stating that `P1`–`P4`
   do not cover the request.
6. **`remember`** — runs after `clarify`, `answer`, or `abstain` to extract or
   update durable user preferences through LangMem when a `user_id` is present.

Two conditional edges steer execution:

- **`after_classify`** routes from `classify` to `clarify`, `retrieve`, or
  `abstain`.
- **`after_retrieve`** routes from `retrieve` to `answer` (when passages were
  found) or `abstain` (when retrieval returned nothing).

The workflow paths are:

```text
START -> classify
          ├── clarify  -----------------------------------------> remember -> END
          ├── abstain  -----------------------------------------> remember -> END
          └── retrieve -> (passages found?)
                            ├── yes -> answer (valid citation?)
                            │            ├── yes ---------------> remember -> END
                            │            └── no (abstain) ------> remember -> END
                            └── no  -> abstain -----------------> remember -> END
```

`AgentState` tracks all working data for a conversation thread:

- `messages` (appended via `add_messages`)
- `user_memories`
- `current_question`
- `route`
- `missing_detail` and `clarifying_question`
- `pending_question`
- `retrieved_sources` and `retrieved_passages`
- `final_answer`

**Short-term memory (per thread):** Compiling the graph with `MemorySaver()`
persists `AgentState` by `thread_id`. Follow-up replies in the same thread
continue an unresolved question (including multi-turn clarification such as
`"How do I print?"` → `"On campus."` → `"Standard A4."`), while a different
`thread_id` starts completely isolated.

Main LangGraph files:

- `src/graph.py`
- `src/app.py`
- `src/demo.py`

---

## What LangMem does (long-term situational memory)

LangMem (`src/memory.py`) works on top of LangGraph's `InMemoryStore` to
remember **durable, situational preferences across separate threads** for the
same `user_id`:

- Uses `langmem.create_memory_store_manager` with the Pydantic `UserPreference`
  schema:
  - `category`: `account_role`, `account_verification`, `printing_preference`,
    `wifi_device`, `laptop_loan_preference`, `response_style`, or `other`
  - `situation`: the condition when the preference applies (for example,
    `"standard assignments"`, `"poster printing"`, `"daily laptop WiFi"`,
    `"AI or coding project loan"`, or `"general"`)
  - `detail`: short factual preference statement
- Stores records under the user-scoped namespace
  `("helpdesk", user_id, "memories")` and formats them into prompts as
  `[category | when: <situation>] <detail>`.
- In the `remember` node (`src/graph.py`), passes the last 4 messages (two
  exchanges) so LangMem sees both a clarifying question and the user's answer.
- Keeps separate records for different situations in the same category, updates
  a record only when the preference for the *same* situation changes, ignores
  one-off exceptions (such as `"today only"`), and keeps different `user_id`
  values and anonymous threads (`user_id=None`) strictly isolated.

Main LangMem file:

- `src/memory.py`

---

## Grounding, UI, and testing

- **Grounded safety checks:** Out-of-scope requests (such as train tickets or
  tuition refunds) and retrieval traps (such as library opening hours) end in
  `abstain` via either `classify`, empty BM25 retrieval, or `answer` citation
  validation.
- **Interfaces:**
  - CLI (`python src/graph.py [--user <id>]`) with `/new` to start a new thread.
  - Scripted demonstrations (`python src/demo.py`) covering multi-turn
    clarification, abstention, and cross-thread situational LangMem recall.
  - Streamlit web UI (`streamlit run src/app.py`) with a **LangGraph workflow**
    vs. **LangChain baseline** toggle, `User ID (LangMem)` and `Thread ID`
    controls, remembered-preferences viewer and clear button, **10 quick-pick
    common question buttons**, and a **searchable dropdown of 28 potential
    questions** paired with an **Ask** button.
- **Offline tests and evaluation:**
  - `tests/fakes.py` supplies a deterministic offline `FakeLLM` and
    `FakeMemoryStoreManager` for fast plumbing tests without API calls.
  - `tests/test_graph_offline.py` and `tests/test_ui.py` run **19 automated
    `pytest` checks** covering all four policies, multi-turn clarification,
    thread isolation, situational LangMem recall/overrides, and the Streamlit UI.
  - `tests/cases.json` and `tests/run_cases.py` compare Baseline vs. Graph on
    **24 evaluation cases** plus thread-isolation and situational LangMem checks.

---

## Why these libraries are used together

| Library | Responsibility in this project |
| --- | --- |
| **LangChain** | Load/split policy Markdown, retrieve passages via BM25, build prompts, call Gemini, and parse structured routes or cited answers |
| **LangGraph** | Orchestrate the 6-node workflow, conditional routing, multi-turn clarification state, citation validation, and per-thread `MemorySaver` / `InMemoryStore` |
| **LangMem** | Extract, update, and recall situational `UserPreference` memories across threads for each `user_id` |

Keeping these roles separate makes the helpdesk predictable and auditable: the
model handles language understanding and phrasing, while Python code controls
policy retrieval, routing transitions, citation enforcement, and memory scope.

---

## Complete example

Consider a student (`user_id="alice"`) across two separate conversations:

1. **Thread 1:** Alice says, *"For standard assignments I usually print A4 from
   home, and for posters I always use the Media Lab. How do I print my
   assignment?"*
   - LangGraph `classify` routes to `retrieve` (`P2`).
   - LangChain's `PolicyRetriever` fetches the P2 web print portal section, and
     `answer` responds with `Source: P2`.
   - LangGraph `remember` calls LangMem, which stores two separate situational
     memories for `alice`: one `when: standard assignments` and one
     `when: poster printing`.
2. **Thread 2 (brand-new `thread_id`, same `user_id="alice"`):** Alice asks,
   *"How do I print my assignment?"*
   - `classify` loads Alice's memories, matches `when: standard assignments`,
     skips clarification, and routes straight to `retrieve` → `answer` (`Source: P2`).
3. **Thread 3 (same `user_id="alice"`):** Alice asks simply, *"How do I print?"*
   - Because Alice has two different saved printing situations, `classify`
     routes to `clarify` and asks whether she is printing a standard assignment
     or a poster.
4. **Another user (`user_id="bob"`):** Bob asks *"How do I print?"*
   - Bob sees none of Alice's memories and goes through standard multi-turn
     clarification (`"On campus."` → `"Standard A4."` → `Source: P2`).

In one sentence: **LangChain retrieves policy evidence and talks to Gemini,
LangGraph controls the stateful clarify–retrieve–answer–abstain workflow, and
LangMem remembers each user's situational preferences across conversations.**
