# How LangChain, LangGraph, and LangMem Work in the Campus IT Helpdesk

## The big picture

This project is a practice **Campus IT Helpdesk Assistant**. It answers questions using **only** four fictional campus IT policy files. When a question is missing important details, it asks the user to clarify. When a question is outside the policies, it honestly says so instead of guessing. When a user signs in with a User ID, it also remembers their habits for future chats.

If you remember only three ideas, remember these:

| Tool | Plain-language role | Everyday analogy |
| --- | --- | --- |
| **LangChain** | Searches the policy files, prepares the prompt, and talks to Gemini | The **researcher** who finds the right pages and drafts the answer |
| **LangGraph** | Controls the step-by-step flow and keeps track of the current chat | The **flowchart and clipboard** that decides what happens next |
| **LangMem** | Saves and recalls a user's lasting preferences across separate chats | The **personal notebook** that remembers how you usually do things |

---

## What policies the helpdesk knows

Every policy has different rules depending on the user's situation, which is why the assistant often needs to ask a quick follow-up question before answering:

| Policy | Topic | Details that change the answer |
| --- | --- | --- |
| **P1** | Account access (`data/P1_account_access.md`) | Role (student, staff, or guest), problem type (password reset, lockout, lost MFA phone), and whether you are on campus or remote |
| **P2** | Printing (`data/P2_printing.md`) | Print type (standard A4 vs. A3 poster), location (on campus vs. from home), and regular week vs. exam week for posters |
| **P3** | WiFi (`data/P3_wifi.md`) | Who you are (student/staff, visitor, visiting academic) and your device (Windows, macOS/iOS, Android, Linux/Chromebook, or dorm game console/TV) |
| **P4** | Laptop loans (`data/P4_laptop_loans.md`) | Loan type (1-day study, 7-day project/exam, or 3-day Linux GPU workstation) and OS choice *(deliberately has no library opening hours)* |

For example, if someone simply asks *"How do I print?"*, the right answer depends on whether they are printing a normal A4 paper or a poster, and whether they are on campus or at home.

---

## How one message moves through the assistant

```mermaid
flowchart TD
    U(["User sends a message"]) --> LM["1. Load memories: Always check saved preferences first"]
    LM --> C["2. Classify: Check question, chat history, and saved preferences"]
    C -->|"Missing key details"| CL["3. Clarify: Ask a short follow-up question"]
    C -->|"Outside the 4 policies"| AB["6. Abstain: Say the policies do not cover it"]
    C -->|"Clear and covered"| R["4. Retrieve: Search P1-P4 for matching sections"]
    R -->|"Nothing relevant found"| AB
    R -->|"Matching sections found"| A["5. Answer: Reply using only those sections + Source: Pn"]
    A -->|"Unsupported or no citation"| AB
    CL --> RM["7. Remember: Save or update lasting preferences"]
    A --> RM
    AB --> RM
    RM --> END(["Send reply to user"])
```

---

## What LangChain does

LangChain handles the **reading, searching, and AI conversation** pieces:

| Step | What it does in plain words | File |
| --- | --- | --- |
| **Split policies** | Breaks the 4 Markdown policy files into 21 small sections, keeping each policy ID (`P1`–`P4`) attached | `src/retrieval.py` |
| **Search policies** | Uses keyword search (BM25) to pick up to 4 sections that match the question, or returns nothing if the topic is off-base | `src/retrieval.py` |
| **Connect to Gemini** | Loads your API key from `.env` and connects to the Gemini model | `src/config.py` |
| **Build prompts** | Fills clean templates with the policy catalog, retrieved sections, chat history, and saved preferences | `src/prompts.py` |
| **Read structured results** | Turns Gemini's routing decision into clean fields (which path to take, what detail is missing, and what to ask) | `src/graph.py` |

### The simple Baseline (for comparison)

`src/baseline.py` uses **only LangChain** in a straight line:

```mermaid
flowchart LR
    Q(["Question"]) --> S["Search policies"] --> G["Ask Gemini"] --> R(["Reply"])
```

The baseline has **no routing and no memory**. It always searches and tries to answer—even when a question is vague or outside the policies—so you can clearly see how much better the LangGraph workflow behaves on the same test questions.

---

## What LangGraph does

LangGraph runs the **decision-making workflow** in `src/graph.py`. Instead of blindly answering every message, it walks through **seven** small steps while carrying a shared clipboard of chat details:

| Step (Node) | Plain-language job |
| --- | --- |
| **`load_memories`** | Runs **first on every turn** to load saved preferences for the current User ID before any decision is made |
| **`classify`** | Reads your message, recent chat, any waiting question, and your saved preferences (with a built-in Python safety check so clear saved defaults are never ignored), then picks one path: **clarify**, **retrieve**, or **abstain** |
| **`clarify`** | Asks for the missing detail and holds onto your unfinished question so the next message can finish it (even across 2+ follow-up turns) |
| **`retrieve`** | Searches the 4 policy files for the matching sections and clears the waiting question |
| **`answer`** | Writes a short answer based only on the found sections and checks that it cites a real policy (`Source: P1`–`P4`); if not, it refuses to guess |
| **`abstain`** | Replies with a clear message saying the four helpdesk policies do not cover that request |
| **`remember`** | Runs at the end of every turn to update long-term preferences if a User ID is active |

### Short-term memory (keeping one chat together)

Each conversation gets its own **Thread ID**. LangGraph saves the chat history and any unfinished question under that Thread ID:

- **Same chat (same Thread ID):** Saying *"On campus."* after *"How do I print?"* continues the printing question.
- **New chat (different Thread ID):** Starts fresh, so one person's unfinished question never leaks into another chat.

---

## What LangMem does (long-term situational memory)

Short-term memory only lasts inside **one** chat. **LangMem** (`src/memory.py`) gives the assistant **long-term memory across separate chats** whenever you enter a **User ID** (such as `alice`).

```mermaid
flowchart LR
    T1["Chat 1 (Alice): Shares a habit"] --> LM["LangMem saves preference under Alice's User ID"]
    LM --> ST[("Alice's Memory Store (.langmem_store.json)")]
    ST --> T2["Chat 2 or after restart (Alice): Assistant recalls habit first"]
    ST -. "Not shared (different User ID)" .-> T3["Chat 1 (Bob): Starts clean with no shared memory"]
```

What makes this memory **situational** is that every saved note records three simple things:
- **Topic** (for example: printing, WiFi device, laptop loan, role, or answer style)
- **When it applies** (defaults to **general** unless you state a narrower condition, like *for standard assignments* vs. *for posters*)
- **Preference** (for example: *prints A4 from home* vs. *uses the Media Lab*)

Two built-in safety rules keep long-term memory reliable:
- **Saved to disk for live sessions:** Streamlit and `--user` terminal sessions save preferences locally in `.langmem_store.json` (ignored by Git), so your preferences survive restarting the app until you click **Clear user memories**.
- **Never accidentally wiped:** Normal questions in new chats can add or update preferences, but automatic deletion is turned off so an everyday question never erases what the assistant already knows about you.

| What LangMem remembers | What LangMem ignores |
| --- | --- |
| Lasting habits (*"For assignments I usually print from home"*) | One-time exceptions (*"Normally from home, but today only on campus"*) |
| Separate habits for different situations (assignments *and* posters) | Bare one-off answers to a clarifying question |
| Updated habits when you change your mind for the same situation | Policy rules, passwords, emails, or personal data |
| Only saved when a **User ID** is set | Anything in anonymous mode (blank User ID) |

---

## Baseline vs. LangGraph + LangMem at a glance

| Capability | LangChain Baseline | LangGraph + LangMem |
| --- | :---: | :---: |
| Searches policies and cites `Source: Pn` | Yes | Yes |
| Asks clarifying questions when details are missing | No | Yes (even multi-turn) |
| Remembers follow-up context inside one chat | No | Yes (per Thread ID) |
| Remembers situational preferences in new chats | No | Yes (always checked first, per User ID) |
| Keeps preferences after restarting the app | No | Yes (saved locally in `.langmem_store.json`) |
| Refuses unsupported questions (like library opening hours) | Often guesses | Yes (abstains safely) |

---

## How you run and test the project

| Mode | Command | What you get |
| --- | --- | --- |
| **Web app (Streamlit)** | `streamlit run src/app.py` | Chat UI with LangGraph vs. Baseline toggle, User ID, saved preferences viewer + clear button, **11 quick-pick buttons**, and a **searchable dropdown of 29 common questions** with an **Ask** button |
| **Terminal chat** | `python src/graph.py --user alice` | Interactive text chat (`/new` starts a new thread with the same user) |
| **Scripted demos** | `python src/demo.py` | Runs multi-turn clarification, abstention, and cross-thread memory demos |
| **Offline unit tests** | `python -m pytest tests -v` | Runs 24 fast offline checks using a practice dummy AI (`tests/fakes.py`)—no API key needed |
| **Full evaluation** | `python tests/run_cases.py --label v2 --delay 4` | Compares Baseline vs. Graph on 24 test cases plus thread-isolation and memory checks |

---

## Walk through a real example

Imagine **Alice** and **Bob** using the helpdesk:

1. **Alice (Chat 1):** *"For standard assignments I usually print A4 from home, and for posters I always use the Media Lab. How do I print my assignment?"*
   - The assistant finds the P2 home-printing steps, answers with `Source: P2`, and **LangMem** saves two separate notes for Alice: one for *assignments* and one for *posters*.
2. **Alice (Brand-new Chat 2):** *"How do I print my assignment?"*
   - Even in a new chat, the assistant checks Alice's notebook, sees her *assignments* habit, skips asking where she is printing, and gives the home-printing steps right away (`Source: P2`).
3. **Alice (Brand-new Chat 3):** *"How do I print?"*
   - Alice has *two* different printing habits saved and didn't say which one she needs today, so the assistant asks: *"Are you printing a standard assignment or a poster?"*
4. **Bob (Chat 1):** *"How do I print?"*
   - Bob never sees Alice's preferences. The assistant asks Bob for both his location and print type (`"On campus."` → `"Standard A4."` → `Source: P2`).

**In one sentence:** **LangChain** finds policy facts and talks to Gemini, **LangGraph** runs the smart flowchart that clarifies, checks citations, and refuses to guess, and **LangMem** remembers each user's habits for specific situations across chats.
