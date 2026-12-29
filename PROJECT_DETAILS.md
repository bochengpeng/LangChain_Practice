# Campus IT Helpdesk Assistant

## 1. Project purpose

This project is a practice implementation of a fictional campus IT helpdesk assistant using **LangChain** and **LangGraph**.

The assistant answers questions only from four synthetic campus policies:

- **P1 - Account access**
- **P2 - Printing**
- **P3 - WiFi**
- **P4 - Laptop loans**

The project demonstrates the difference between:

1. A fixed LangChain retrieval chain called the **baseline**.
2. A stateful LangGraph workflow that can classify, clarify, retrieve, answer and abstain.

No real student data, institutional data, passwords or campus systems are used.

## 2. Project structure

```text
data/
  P1_account_access.md
  P2_printing.md
  P3_wifi.md
  P4_laptop_loans.md

src/
  app.py          Streamlit web interface
  baseline.py     Fixed LangChain baseline chain
  config.py       Environment variables and Gemini model configuration
  demo.py         Demonstration conversations (including LangMem cross-thread demo)
  graph.py        LangGraph workflow and conversation state
  memory.py       LangMem long-term preference memory and LangGraph Store helpers
  prompts.py      Prompts used by the baseline and graph
  retrieval.py    Policy loading and BM25 retrieval

tests/
  cases.json              Sixteen evaluation cases
  conftest.py             Test import configuration
  fakes.py                Offline fake model for tests
  run_cases.py            Evaluation runner and metrics
  test_graph_offline.py   Offline graph and thread tests
  test_ui.py              Headless Streamlit UI test

docs/
  workflow.md       Mermaid workflow diagrams and component explanation

README.md           Assignment instructions, design and evaluation template
PROJECT_DETAILS.md  This project guide
requirements.txt    Python dependencies
.env.example        Configuration template without secrets
.env                Local configuration; never commit this file
```

## 3. Policy data and retrieval

The policy files are Markdown documents with a visible policy ID and title. `src/retrieval.py` loads the files, splits them into sections and stores the policy ID in each LangChain `Document`:

```python
metadata={"source": "P2", "title": "Printing", "file": "P2_printing.md"}
```

The project uses **BM25** retrieval. BM25 is a keyword-based search method, so it does not require an embedding model or vector database.

The retrieval flow is:

```text
User question
    ↓
Tokenization and simple stemming
    ↓
BM25 search over policy sections
    ↓
Relevant Document objects with source metadata
```

For example:

```text
How do I print on campus?
    → P2 Printing
    → Sign in at a campus printer with the student card
    → Choose the queued job
```

Questions with no relevant policy result in an empty retrieval result. The graph treats this as a reason to abstain.

## 4. Baseline mode

The baseline is the simplest LangChain implementation. It is intentionally limited so it can be compared with the graph.

```text
Question
  ↓
BM25 retriever
  ↓
Prompt with retrieved passages
  ↓
Gemini
  ↓
StrOutputParser
  ↓
Answer
```

The implementation is in `src/baseline.py`. The chain is created with:

```python
chain = build_baseline()
result = run_baseline(chain, question)
```

The baseline:

- Always attempts retrieval and answering.
- Uses the same policy files and retriever as the graph.
- Includes retrieved passages in the model prompt.
- Asks the model to cite a policy ID.
- Does not explicitly classify the question.
- Does not have a clarification route.
- Does not have conversation memory.
- May answer unsupported questions instead of abstaining.

For example, the baseline may retrieve P4 for `What are the library opening hours?` because P4 mentions the library desk, even though P4 contains no opening hours. This is a deliberate retrieval limitation used in the evaluation.

## 5. LangGraph mode

The graph is implemented in `src/graph.py` using `StateGraph`.

The workflow is:

```text
User message
    ↓
classify
    ├── clarify  → ask for missing information
    ├── retrieve → search the policy files
    │                 ├── answer → cite a policy source
    │                 └── abstain → no useful passages
    └── abstain → request is outside the policies
```

### Graph nodes

#### `classify`

The classifier uses Gemini structured output and returns:

- `route`: `clarify`, `retrieve` or `abstain`
- `missing_detail`: the required missing information
- `standalone_question`: a complete version of the question
- `clarifying_question`: the question to ask the user

Examples:

| Input | Route |
|---|---|
| `How do I print?` | `clarify` |
| `How do I print on campus?` | `retrieve` |
| `Can you book a train ticket?` | `abstain` |

#### `clarify`

The node asks for a missing detail and stores the unresolved question in `pending_question`.

Example:

```text
Student: How do I print?
Assistant: Are you printing on campus or from home?
```

#### `retrieve`

The node calls the shared BM25 retriever, records the retrieved source IDs and stores the passages in the graph state.

#### `answer`

The node sends the question and retrieved passages to Gemini. It validates that the answer includes a `Source: Pn` citation.

If the model returns `NOT_COVERED` or does not provide a citation, the graph changes the result to `abstain` instead of returning an unsupported answer.

#### `abstain`

The node returns:

```text
Sorry, the provided helpdesk policies (account access, printing, WiFi, laptop loans) do not cover that request.
```

## 6. Conversation state, thread IDs, and LangMem

The graph state is defined by `AgentState` in `src/graph.py`:

```text
messages
user_memories
current_question
route
missing_detail
clarifying_question
pending_question
retrieved_sources
retrieved_passages
final_answer
```

Two complementary memory layers are used:

1. **Short-term memory (`MemorySaver`, per `thread_id`):** stores workflow state within one conversation thread so a follow-up message completes the previous question:

```text
Student: How do I print?
Assistant: Are you printing on campus or from home?

Student: On campus.
Assistant: Sign in at a campus printer with the student card, then choose the queued job.
Source: P2 Printing
```

A different `thread_id` does not inherit the previous conversation. This prevents one user's unresolved question from leaking into another user's conversation.

2. **Long-term memory (`LangMem` + `JsonFileStore` / `InMemoryStore`, per `user_id`):** implemented in `src/memory.py` using `langmem.create_memory_store_manager` (`enable_deletes=False`) with the situational `UserPreference` schema (`category`, `situation`, `detail`) and namespace `("helpdesk", "{user_id}", "memories")`. Interactive Streamlit and `--user` CLI sessions persist records to `.langmem_store.json`. When a `user_id` is supplied:
   - `load_memories` runs first on every turn (before `classify`) to load structured preference records into `AgentState`.
   - `classify` injects those preferences into `CLASSIFY_PROMPT`, and a deterministic Python guard (`resolve_clarify_with_memories`) upgrades `clarify` to `retrieve` whenever a non-conflicting saved preference supplies the missing detail (while still clarifying for conflicting situations, explicit overrides, or anonymous users). `answer` also receives them for context and response-style preferences while never inventing policy facts.
   - `remember` runs after `clarify`, `answer`, or `abstain` (inspecting the last two exchanges) to extract or update durable, non-sensitive situational preferences without accidentally deleting existing memories or overwriting defaults on one-off overrides.
   - A new thread (or restarted session) for the same `user_id` recalls those preferences, while different `user_id` values and anonymous threads (`user_id=None`) stay strictly isolated.

## 7. Streamlit user interface

The UI is implemented in `src/app.py` using Streamlit. Streamlit generates the web page dynamically from Python code; no separate HTML file is needed.

Run it with:

```powershell
streamlit run src/app.py
```

The project also supports:

```powershell
python src/app.py
```

The script relaunches itself under Streamlit when started directly.

The UI provides:

- A **Common questions** section with 11 clickable quick-pick buttons and a searchable dropdown of 29 potential questions (covering `P1`–`P4` clarification branches, direct policy queries, and out-of-scope examples).
- A chat input.
- A choice between `LangGraph workflow` and `LangChain baseline`.
- A generated thread ID.
- A `New conversation` button.
- The selected route for every answer.
- Retrieved source IDs for every answer.

The Streamlit session stores the visible chat history, while the LangGraph checkpointer stores workflow state by thread ID.

## 8. Configuration

Create a local `.env` file from `.env.example`:

```powershell
copy .env.example .env
```

Set the values in `.env`:

```dotenv
GOOGLE_API_KEY=your-real-key
GEMINI_MODEL=gemini-3.5-flash-lite
```

`src/config.py` loads `.env` and creates the Gemini model. `.env` is ignored by Git because it can contain a secret. `.env.example` contains placeholders only and is safe to commit.

Install dependencies with:

```powershell
pip install -r requirements.txt
```

## 9. Running the project

### Command-line graph

```powershell
python src/graph.py
```

### Baseline command

```powershell
python src/baseline.py "How do I reset my campus password?"
```

### Streamlit UI

```powershell
streamlit run src/app.py
```

The UI is normally available at:

```text
http://localhost:8501
```

### Demonstrations

```powershell
python src/demo.py
```

This demonstrates:

1. An ambiguous printing question followed by clarification.
2. An unsupported train-ticket question followed by abstention.

## 10. Testing and evaluation

Run the offline tests with:

```powershell
python -m pytest tests -q
```

These tests use a fake model and do not require a Google API key. They test:

- Graph retrieval.
- Clarification.
- Follow-up continuation.
- Thread isolation.
- Abstention.
- Empty retrieval handling.
- Streamlit UI behavior.

The complete evaluation contains sixteen cases in `tests/cases.json`. It compares the baseline and graph on:

- Route accuracy.
- Answer correctness.
- Source support.
- Unjustified answers.
- Follow-up success.

Run the real-model evaluation with:

```powershell
python tests/run_cases.py --label v1 --delay 4
```

The `--delay` option spaces out API requests and can help avoid rate limits. The output is stored in `results/`.

The offline fake runner is only for checking the evaluation plumbing:

```powershell
python tests/run_cases.py --fake
```

Its results must not be presented as real model performance.

## 11. Design decisions

### Why BM25?

The assignment requires retrieval but does not require a vector database. BM25 is deterministic, easy to inspect and does not require downloading an embedding model.

### Why use both a baseline and a graph?

The baseline shows a normal fixed retrieval chain. The graph adds explicit decision-making and memory. Running both on the same cases demonstrates whether routing and state improve behavior.

### Why abstain?

The assistant must not invent helpdesk policy. If the documents do not contain the answer, returning a clear limitation is safer than producing a plausible but unsupported response.

### Why show source IDs?

Source IDs make the answer traceable. They also allow evaluation to check whether the answer is supported by the correct policy.

## 12. Known limitations

- BM25 is keyword-based and can retrieve a related policy without containing the requested fact.
- Gemini output can vary between runs, especially when the selected model uses fixed sampling behavior.
- The project has no production authentication or user database.
- `MemorySaver` stores state in process memory; restarting the app removes conversation state.
- The assistant supports only the four fictional policies.
- The team-project transfer and personal reflection must be completed by the student using real project evidence.

## 13. Main learning outcome

The project demonstrates that:

- LangChain can load documents, retrieve passages, build prompts and parse model output.
- LangGraph can maintain state, route between nodes and resume a conversation using a thread ID.
- Retrieval alone does not guarantee a supported answer.
- Explicit clarification and abstention improve reliability for ambiguous and unsupported questions.
