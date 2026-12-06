# Campus IT Helpdesk Assistant (LangChain + LangGraph practice)

Practice project for Applied AI, Path 2. A fictional campus IT helpdesk assistant answers **only** from four
synthetic policy files (`data/P1`–`P4`). It asks for missing details, cites the supporting policy ID, and
says so when the policies do not contain an answer. A fixed LangChain **baseline** is compared with a
stateful **LangGraph** workflow on the same 16 test cases. No real student or institutional data is used.

## Stage 1 – Design

**Users:** students asking a first-line IT helpdesk (passwords, printing, WiFi, laptop loans).

**Assumptions**
- The four policies are the only source of truth; the facts in them are not changed after evaluation starts.
- One user question per turn; a conversation is identified by a `thread_id`.
- English only; command-line interface.

**Three routes**

| Route | When | Result |
|---|---|---|
| `clarify` | The topic is covered but a detail that decides the answer is missing | Ask one short question, remember the unresolved question |
| `retrieve` | The question is clear and about P1–P4 | Retrieve passages, answer, show `Source: Pn` |
| `abstain` | Topic not covered by P1–P4, or retrieval is empty/irrelevant, or the answer is unsupported | Say the policies do not cover it |

**What counts as "missing information"** (the detail changes which policy text applies):
- Printing without a location → needs *on campus or from home* ("How do I print?" clarifies; "How do I print on campus?" does not).
- "I can't log in" without saying to what (campus account = P1, WiFi = P3).
- A statement with no stated goal ("I cannot access my recovery email" in a new conversation).

**Outside the documents:** anything not stated in P1–P4, e.g. train tickets, tuition, and library opening hours
(P4 mentions "the library desk" but has no hours – a deliberate retrieval trap).

**State** (`AgentState` in `src/graph.py`): `messages`, `current_question`, `route`, `missing_detail`,
`clarifying_question`, `pending_question`, `retrieved_sources`, `retrieved_passages`, `final_answer`.
Per-turn fields are reset in `classify`; `pending_question` is set by `clarify` and cleared by
`retrieve`/`abstain`. Diagram: [`docs/workflow.md`](docs/workflow.md).

## Stage 2 – Baseline (`src/baseline.py`)

`PolicyRetriever` (BM25 over per-section chunks, source ID in metadata) → prompt → Gemini → `StrOutputParser`.
Always retrieves and answers; stateless. Its "route" in the results is *inferred from the answer text*
(cites a source → answered; "not covered" wording → abstain; ends with "?" → clarify), because it has no router.

## Stage 3 – Graph (`src/graph.py`) & LangMem (`src/memory.py`)

`StateGraph` with `classify → clarify | retrieve | abstain`, `retrieve → answer | abstain`,
`answer → abstain` when the model replies `NOT_COVERED` or gives no `Source:` line, and a final `remember` node.
- **Short-term memory:** `MemorySaver` persists per-thread state (`messages`, `pending_question`, etc.) by `thread_id`.
- **Long-term memory (LangMem):** `InMemoryStore` + `langmem.create_memory_store_manager` (`src/memory.py`) extracts and
  updates durable, non-sensitive student preferences (`UserPreference`, e.g. usual printing location or answer style)
  under `("helpdesk", user_id, "memories")` when a `user_id` is supplied. Later threads for the same `user_id` recall
  those preferences, while different users and anonymous threads (`user_id=None`, used in the 16-case evaluation) stay
  strictly isolated.

LangChain components inside nodes: retriever (`retrieve`), `ChatPromptTemplate` (all LLM nodes),
`with_structured_output(Classification)` (routing), `StrOutputParser` (answer). Route and source IDs are logged
(`INFO` logger `helpdesk.graph`) and recorded in the results CSV.

Retrieval note: BM25 is used (no embedding model needed, fully deterministic). A small suffix stemmer and a list
of generic words (`campus`, `student`, …) keep "On campus." from matching every policy.

## Setup and running

```powershell
pip install -r requirements.txt
copy .env.example .env      # then put your key in GOOGLE_API_KEY
python src/baseline.py "How do I print on campus?"
python src/graph.py                         # interactive, thread-only (anonymous)
python src/graph.py --user alice            # interactive with LangMem (/new starts a new thread)
streamlit run src/app.py                    # optional web chat UI (User ID + LangMem sidebar)
python src/demo.py                          # demonstrations -> results/demo_*.txt (includes LangMem demo)
python tests/run_cases.py --label v1 --delay 4   # all 16 cases, both systems -> results/
python -m pytest tests -q                   # offline graph/thread/LangMem/UI tests (no API key)
```

`.env` is git-ignored. `python tests/run_cases.py --fake` runs the harness with a stub LLM; its numbers are a
plumbing check only and must not be reported.

**Versions** (Python 3.13.2): langchain 1.4.10, langchain-core 1.8.5, langchain-community 0.4.2,
langchain-google-genai 4.5.0, langgraph 1.2.20, langmem 0.0.30, rank-bm25 0.2.2. Model: Gemini `gemini-3.5-flash-lite`
(`GEMINI_MODEL`, temperature 0 requested; `gemini-3.5-flash-lite` ignores it, so repeat runs can differ slightly). Update this line if you change the model.

## Stage 4 – Evaluation

Cases are in `tests/cases.json` (10 starter + 6 own: T11, T12 answerable; T13 ambiguous; T14 outside; T15, T16
follow-ups). Follow-up cases list their preceding turns in `setup`, replayed in the same thread. T2 is run as a
**new conversation** (expected: clarify); the with-context variant is T16.

How measures are computed (`tests/run_cases.py`):
- **Route accuracy** – actual route = expected route, ÷ 16.
- **Answer correctness** – answerable cases (expected `retrieve`, 10) whose answer contains all key facts (keyword
  groups in `cases.json`), has the right route and a supporting citation, ÷ 10.
- **Source support** – answered cases whose cited IDs are all in the case's expected sources, ÷ answered cases.
- **Unjustified answers** – answered cases without supporting citation, including answers where abstain/clarify was expected.
- **Follow-up success** – follow-up cases (T6, T15, T16) with the expected route and a correct answer, ÷ 3.

Thread isolation (extra check in `run_cases.py` and `tests/test_graph_offline.py`): thread A asks "How do I print?",
thread B then says "On campus." and must not receive printing content.

### Results

> **TODO after running with a real key:** paste the table printed by `run_cases.py` (v1), list failed cases
> from `results/comparison_v1.csv`, then fill the failure analysis and the before/after below.

| Measure | Baseline | Graph |
|---|---|---|
| Route accuracy | _/16 | _/16 |
| Answer correctness | _/10 | _/10 |
| Source support | _/_ | _/_ |
| Unjustified answers | _ | _ |
| Follow-up success | _/3 | _/3 |

### Failure analysis (at least three)

| Case | System | Expected → actual | Cause | Fix idea |
|---|---|---|---|---|
| _ | _ | _ | _ | _ |

### Improvement and rerun

Change: _one change to graph or prompt_. Rerun: `python tests/run_cases.py --label v2`. Before/after counts: _ ; what
improved: _ ; what got worse: _ .

## Demonstrations

`python src/demo.py` writes `results/demo_clarify_then_answer.txt` ("How do I print?" → clarify → "On campus." → P2)
and `results/demo_abstain.txt` (train ticket → abstain).

## Reflection (write in your own words)

_What I learned · why I chose this design · where it failed · what I changed · what I would test next._

## Transfer to the team project (write from real project work)

| Item | Your entry |
|---|---|
| Project need | _ |
| Idea reused (clarify / grounding / abstain) | _ |
| What I personally changed | _ |
| Test result | _ |
| What the team learned | _ |

This separate demo is practice evidence, not a deployed team result.
