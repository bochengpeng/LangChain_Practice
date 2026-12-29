# LangChain, LangGraph, and LangMem — Student Study Guide

A plain-language study guide to the five DeepLearning.AI courses on LangChain, LangGraph, and LangMem. Use the **big-picture analogies** to remember what each tool is for, and trace the **short examples** to see how data moves step by step.

Updated 29 December 2026. Based on your course notes, lesson screenshots, public course outlines, official documentation, and real lessons from building the Campus IT Helpdesk project. All code examples are small, simplified learning examples rather than full course notebooks.

## Contents

1. [The big picture](#1-the-big-picture)
2. [What each course teaches](#2-what-each-course-teaches)
3. [Python basics and setup](#3-python-basics-and-setup)
4. [LangChain: prompts, models, and LCEL](#4-langchain-prompts-models-and-lcel)
5. [Pydantic, structured output, and tools](#5-pydantic-structured-output-and-tools)
6. [Documents, search, and RAG](#6-documents-search-and-rag)
7. [LangGraph: workflows and agents](#7-langgraph-workflows-and-agents)
8. [Memory and LangMem](#8-memory-and-langmem)
9. [Evaluation and debugging](#9-evaluation-and-debugging)
10. [Syntax cheat sheet and sources](#10-syntax-cheat-sheet-and-sources)

---

## 1. The big picture

If you only remember **three sentences** from this whole file, remember these:

- **LangChain = the building blocks.** It connects prompts, AI models, tools, and documents into clean steps (like snapping LEGO bricks together).
- **LangGraph = the flowchart + clipboard.** It controls which step runs next—including *if/else* branches, loops, and pauses for a human—while carrying a shared working state.
- **LangMem = the long-term notebook.** It helps an assistant remember user preferences, learn from past examples, and improve its own instructions over time.

| Part | Everyday analogy | What it actually does | Simple example |
|---|---|---|---|
| **Chat model (LLM)** | The brain | Reads text and writes a reply (or asks to run a tool) | Draft a reply to an email |
| **LangChain** | Assembly line | Connects a prompt, a model, and a parser into a chain | Put a policy into a prompt and ask the model |
| **LangGraph** | Flowchart with a clipboard | Decides what step comes next and tracks working data | Decide whether to ignore, flag, or reply to an email |
| **LangGraph Store** | Shared filing cabinet | Saves records that can be read in *other* chats later | Save a user's preferred meeting times |
| **LangMem** | Smart note-taker | Decides *what* to save, update, or search in that cabinet | Update the user's preference when it changes |

> **Remember:** These libraries work together. A single step (node) in **LangGraph** can run a **LangChain** chain, and **LangMem** saves its memories inside **LangGraph's store**. You can also build a LangGraph workflow using plain Python functions with no AI model at all.

Sources: [D1], [D6], [D10].

---

## 2. What each course teaches

Use this map to remember what each of the five courses adds to your toolkit.

### Course 1: LangChain for LLM Application Development

| Lesson | In plain English |
|---|---|
| Models, Prompts, and Parsers | Format a question cleanly, send it to the AI, and turn the answer into usable data |
| Memory | Keep track of earlier turns so the AI knows what you were just talking about |
| Chains | Hook steps together so the output of step 1 feeds straight into step 2 |
| Question and Answer | Answer questions using your own external documents |
| Evaluation | Test whether your app actually gives good answers instead of just guessing |
| Agents | Let the AI pick tools (like search or a calculator) to solve a task |

**Test yourself:** Explain out loud how a user's question becomes a prompt, what the model sends back, and how your code checks if the answer is good. See sections 4, 6, and 9. Source: [C1].

### Course 2: Functions, Tools, and Agents with LangChain

| Lesson | In plain English |
|---|---|
| OpenAI Function Calling | Instead of only replying with chat text, the AI can ask to call a named function with specific inputs |
| LCEL (`\|` pipe) | Chain steps together using the pipe symbol `\|` |
| Function Calling in LangChain | Describe Python functions so the AI knows when and how to ask for them |
| Tagging and Extraction | Label text (tagging) or pull out specific fields like names and dates (extraction) |
| Tools and Routing | Pick the right tool or path based on what the user asked |
| Conversational Agent | Combine tool use with chat history so follow-up questions work |

**Test yourself:** Explain the four separate steps of using a tool: *describe it → AI requests it → your code runs it → send the result back to the AI*. See sections 4 and 5. Source: [C2].

### Course 3: LangChain: Chat with Your Data

| Lesson | In plain English |
|---|---|
| Document Loading | Read text (plus source info like filename/page) from PDFs, web pages, or files |
| Document Splitting | Chop big documents into bite-sized chunks so search is accurate |
| Vectorstores and Embeddings | Turn text into numbers that capture meaning so you can search by idea, not just exact words |
| Retrieval | Pull out the handful of chunks that actually help answer the question |
| Question Answering | Hand those chunks to the AI so it answers from real evidence |
| Chat | Handle follow-up questions (like *"And on Saturday?"*) using chat history |

**Test yourself:** Explain how to show *which* passage backed up an answer, and what the app should say when the documents don't have the answer. See section 6. Source: [C3].

### Course 4: AI Agents in LangGraph

| Lesson | In plain English |
|---|---|
| Build an Agent from Scratch | Write the "think → run tool → look at result → repeat" loop yourself in Python |
| LangGraph Components | Turn that loop into clean **State**, **Nodes** (steps), and **Edges** (arrows) |
| Agentic Search Tools | Let the workflow search the web or docs whenever it needs more facts |
| Persistence and Streaming | Save progress so chats survive between turns, and watch updates live as steps run |
| Human in the Loop | Pause the workflow so a real person can approve or edit before continuing |
| Essay Writer | Build a multi-step writer that plans, researches, drafts, critiques, and revises |

**Test yourself:** Explain why a real workflow sometimes needs branches or loops, and what each node adds to the state. See section 7. Source: [C4].

### Course 5: Long-Term Agentic Memory with LangGraph

This course builds an email assistant one memory layer at a time:

| Stage | What gets added | Everyday example |
|---|---|---|
| Baseline | Basic email router | Decide whether to ignore, notify, or reply |
| Semantic memory | **Facts** about the user | *"Sam prefers afternoon meetings"* |
| Episodic memory | **Past examples** to imitate | *"Last time Sam told me to ignore this kind of newsletter"* |
| Procedural memory | **Rules** improved from feedback | *"Always ask Sam before confirming a meeting"* |

**Test yourself:** Explain *what* got saved, *how* the assistant finds it again later, and *how* it changes a future decision. See section 8. Source: [C5].

---

## 3. Python basics and setup

You will see these small Python patterns everywhere in LangChain and LangGraph code.

### Dictionaries and `lambda` (mini one-line functions)

A **dictionary** is like a labeled storage box: every value has a name (**key**).

```python
request = {"question": "When does the library close?"}
print(request["question"])
# Output: When does the library close?

# A one-line function ("lambda") that grabs the "question" value out of a dict
get_question = lambda x: x["question"]
print(get_question(request))
```

In `lambda x: x["question"]`:
- `x` is just a temporary nickname for whatever dictionary gets passed in.
- `x["question"]` grabs the value stored under the `"question"` label.

It does the exact same thing as writing a normal `def` function:

```python
def get_question(x):
    return x["question"]
```

| Python pattern | What it means in plain English |
|---|---|
| `x["question"]` | Grab `"question"` from `x` — crashes with `KeyError` if missing |
| `x.get("question")` | Grab `"question"` safely — gives `None` if missing |
| `x.get("question", "")` | Grab `"question"` safely — gives `""` (empty text) if missing |
| `messages[-1]` | Grab the **last** item in a list (the newest message) |
| `response.content` | Read the text inside an object's `content` field |
| `"{question}"` in a prompt | A blank slot that will be filled in later |
| `_helper_name` (starts with `_`) | A polite **"Staff Only"** sign: an internal helper used only inside this file |

### Classes, `def`, `__init__`, and `__call__`

- `def` creates a function. When a function lives inside a `class`, we call it a **method**, and `self` means *"this specific object."*
- `__init__` runs **once when you create** the object (setup).
- `__call__` runs **when you use the object like a function** with parentheses `()`.

```python
class Echo:
    def __init__(self, prefix="Reply"):
        self.prefix = prefix

    def __call__(self, message):
        return f"{self.prefix}: {message}"

assistant = Echo("Hello")   # runs __init__ (sets prefix to "Hello")
print(assistant("Sam"))     # runs __call__ -> Hello: Sam
```

> **Remember:** Creating `Echo("Hello")` sets it up (`__init__`). Calling `assistant("Sam")` actually runs it (`__call__`).

### Installing packages

Always use a virtual environment (`.venv`) so your project packages stay tidy and separate:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install langchain langchain-core langgraph pydantic
python -m pip install langchain-ollama
```

Add these when you reach the search/RAG and LangMem sections:

```powershell
python -m pip install langchain-community rank-bm25 langchain-text-splitters
python -m pip install langmem
```

> **Watch out:** Install names often use **hyphens** (`pip install langchain-ollama`), while Python `import` names use **underscores** (`import langchain_ollama`).

The examples below use `ChatOllama` (running a local model with Ollama). To run them live, Ollama needs to be running and the model downloaded. If you use a cloud provider like Gemini or OpenAI instead, you swap in that provider's package and API key (and make sure the model supports tool calling and structured output). For older course notebooks, keep their original package versions or check Section 10 for updated imports. [D1, D13]

---

## 4. LangChain: prompts, models, and LCEL

### Five core words to know cold

| Term | Plain meaning | Easy way to remember |
|---|---|---|
| **LLM** | A language model that predicts text from an input | The AI engine |
| **Token** | A small piece of text (roughly a word or part of a word) | How AI counts text length and cost |
| **Context window** | The max input + output the model can hold at once | The model's "desk space" for one call |
| **Parser** | Code that cleans up the model's reply into a string, list, or object | Unpacking the box the AI sends back |
| **Hallucination** | When the AI confidently makes up a fact that isn't supported | Guessing when it doesn't know |

> **Remember:** Because the context window ("desk space") is limited, long chats can fill it up. Your app chooses *which* rules, recent messages, documents, and memories to put on the desk for each call.

### Calling a chat model

```python
from langchain_ollama import ChatOllama

model = ChatOllama(model="qwen3:4b", temperature=0)
response = model.invoke("Explain what a library catalogue is.")
print(response.content)
```

- `model` is a Python wrapper that talks to the AI service.
- `.invoke(...)` sends one request and waits for the reply.
- `response` is usually an `AIMessage` object, and `response.content` holds the actual reply.
- `temperature=0` asks the model to be as steady and predictable as possible (less random wording), though it still doesn't guarantee a right answer. Some models (such as `gemini-3.5-flash-lite`) use fixed built-in settings and print a harmless warning that `temperature` was ignored—that is not an error, it just means answers can vary slightly between runs. [D2]

### Prompt templates and message roles

Instead of gluing strings together by hand, use `ChatPromptTemplate` with `{placeholders}`:

```python
from langchain_core.prompts import ChatPromptTemplate

prompt = ChatPromptTemplate.from_messages([
    ("system", "Explain ideas using plain language and one example."),
    ("human", "Explain {topic}."),
])

prepared = prompt.invoke({"topic": "embeddings"})
print(prepared.to_messages())
```

| Message role | Who is speaking? |
|---|---|
| **System message** | *Your app* — sets the rules, tone, and boundaries |
| **Human message** | *The user* — asks a question or gives a reply |
| **AI message** | *The model* — what the AI previously answered |
| **Tool message** | *Your tool code* — sends a function's result back to the AI |
| **`MessagesPlaceholder("history")`** | A slot where your app drops in a list of past messages |

> **Remember:** A prompt template only *formats* the text—it does not call the AI or magically remember history unless your app passes history into it. [D3]

### LCEL and the pipe operator (`|`)

**LCEL** (*LangChain Expression Language*) lets you connect steps left-to-right with `|`, just like a conveyor belt:

```python
from langchain_core.output_parsers import StrOutputParser

chain = prompt | model | StrOutputParser()
answer = chain.invoke({"topic": "embeddings"})
print(answer)
```

Trace what rides along the conveyor belt:

| Step | What goes in | What comes out |
|---|---|---|
| `prompt` | `{"topic": "embeddings"}` | Formatted system + human messages |
| `model` | Formatted messages | `AIMessage` object |
| `StrOutputParser()` | `AIMessage` object | Plain Python `str` (just the text) |

Every piece on that conveyor belt is called a **Runnable**—meaning it shares the same standard buttons (`invoke`, `batch`, `stream`, `ainvoke`). When you pipe runnables together, the whole chain is also a runnable! [D4]

### The four standard ways to run a chain

| Method | What it does | When to use it |
|---|---|---|
| `invoke(x)` | Runs **one** input and returns the full result | Most normal calls |
| `batch([x1, x2])` | Runs **several separate** inputs at once | Testing a list of questions (not a chat!) |
| `stream(x)` | Yields pieces of the answer **as they are generated** | Showing typing effect in a UI |
| `await ainvoke(x)` | Runs one input **asynchronously** | Web servers handling many users at once |

Example: `chain.batch([{"topic": "books"}, {"topic": "maps"}])` gives back two separate answers—they do **not** share conversation history with each other. [D4]

### Chain shapes: straight, side-by-side, or branching

| Shape | How data flows | Everyday example |
|---|---|---|
| **Sequential** | Step 1 → Step 2 → Step 3 | Summarize a review, then translate the summary |
| **Parallel** | One input goes to 2+ branches at the same time | Write a summary *and* score sentiment in parallel |
| **Routed** | A check picks *which* path to take | Send math questions to a calculator, others to docs |

> **Remember:** Use **LCEL** for clean, fixed pipelines. Switch to **LangGraph** when you need loops, multi-turn memory, or branching workflows that track state.

### Preparing multiple prompt slots with `RunnableParallel` (also called `RunnableMap`)

Sometimes a prompt needs **two** things—like `{context}` and `{question}`—from one user input. `RunnableParallel` builds both keys at once from the same input:

```python
from langchain_core.runnables import RunnableParallel

def lookup_context(question):
    return "The example library closes at 18:00."

inputs = RunnableParallel({
    "context": lambda x: lookup_context(x["question"]),
    "question": lambda x: x["question"],
})

prepared_input = inputs.invoke({"question": "When does the library close?"})
print(prepared_input)
```

What comes out is a neat dictionary ready for a prompt with `{context}` and `{question}`:

```json
{
  "context": "The example library closes at 18:00.",
  "question": "When does the library close?"
}
```

Now you can pipe it straight into your prompt: `inputs | qa_prompt | model | StrOutputParser()`. [D5]

### Attaching settings (`bind`) and backup plans (`with_fallbacks`)

- **`bind(...)`** locks in extra settings on a runnable (for example, `model.bind_tools([...])` tells the model which tools exist).
- **`with_fallbacks([backup_chain])`** is a safety net: if `primary_chain` crashes with an error (like a timeout or bad format), LangChain automatically tries `backup_chain`.
- **Important gotcha:** A fallback only triggers on an *error/exception*—not if the model calmly returns a wrong answer! And if you want parsing errors to trigger the fallback, put the parser *inside* `primary_chain`. [D2, D4, D5]

---

## 5. Pydantic, structured output, and tools

### Pydantic = a strict fill-in-the-blank form

Normally an AI returns messy free-form text. **Pydantic** lets you define an exact data shape (a **schema**) and automatically checks that the values match the rules.

```python
from pydantic import BaseModel, Field

class ArtistSearch(BaseModel):
    artist_name: str = Field(description="Name of the artist")
    n: int = Field(description="Number of songs", gt=0)

search = ArtistSearch(artist_name="Taylor Swift", n=3)
print(search.artist_name)    # Taylor Swift
print(search.model_dump())   # {'artist_name': 'Taylor Swift', 'n': 3}
```

| Syntax | Plain meaning |
|---|---|
| `BaseModel` | Gives your class Pydantic's automatic checking powers |
| `artist_name: str` | Must be text |
| `n: int` | Must be a whole number |
| `Field(description=...)` | Explains the field to both humans and AI models |
| `gt=0` | Rule: number must be **greater than 0** |
| `model_dump()` | Turns the object back into a normal Python dictionary |

> **Watch out:** By default, Pydantic tries to be helpful (e.g., turning `"3"` into `3`). A `description` only *explains* a field—actual rules like `gt=0` are what *enforce* constraints. [D7]

### Structured model output (`with_structured_output`)

Combine a chat model with a Pydantic class so the model fills out your exact form instead of replying with a paragraph:

```python
from typing import Literal
from pydantic import BaseModel, Field

class EmailLabel(BaseModel):
    category: Literal["meeting", "promotion", "other"]
    summary: str = Field(description="One sentence describing the email")

structured_model = model.with_structured_output(EmailLabel)
label = structured_model.invoke("Can we meet on Thursday afternoon?")
print(label.category)   # e.g. "meeting"
```

*(Uses `model` from Section 4.)*

> **Remember:** Structured output guarantees the **shape** (e.g., `category` is definitely one of those three words), **not** that the AI picked the *smartest* label. Always test accuracy too! [D8]

- **Tagging** = picking labels (category, tone, language).
- **Extraction** = pulling facts out of text (names, dates, order numbers). Both use structured output. [C2]

### Tools: the AI asks, *your code* runs

A **tool** is a normal Python function wrapped with `@tool` so the AI knows what it does and what inputs it needs.

```python
from langchain_core.tools import tool

@tool
def get_library_hours(branch: str) -> str:
    """Look up opening hours for an example library branch."""
    hours = {"central": "09:00 to 18:00", "west": "10:00 to 17:00"}
    return hours.get(branch.lower(), "Unknown branch")

print(get_library_hours.invoke({"branch": "central"}))
```

The function's **name**, **docstring**, and **type hints** (`branch: str`) are what the AI reads to decide when to use it. Next, you hand the tool menu to the model:

```python
model_with_tools = model.bind_tools([get_library_hours])
message = model_with_tools.invoke("When does the central branch close?")
print(message.tool_calls)
```

> **Remember the 4-step tool dance:**
> 1. **AI requests:** *"Please call `get_library_hours(branch='central')`."* (It does **not** run the function itself!)
> 2. **Your code executes:** Python actually runs `get_library_hours("central")` and gets `"09:00 to 18:00"`.
> 3. **Tool message returns:** Your app hands `"09:00 to 18:00"` back to the AI (tagged with the matching call ID).
> 4. **AI answers:** *"The central branch closes at 18:00."*

If you give the AI several tools, it can pick the right one—or skip tools completely if it doesn't need them. [D2]

### A ready-made agent (`create_agent`)

If you don't want to write that 4-step loop by hand, `create_agent` runs the tool loop for you *(uses `model` and `get_library_hours` from above; requires a tool-capable model)*:

```python
from langchain.agents import create_agent

agent = create_agent(
    model=model,
    tools=[get_library_hours],
    system_prompt="Use the library tool for opening hours.",
)

result = agent.invoke({
    "messages": [{"role": "user", "content": "When does central close?"}]
})
print(result["messages"][-1].content)
```

The agent handles calling the tool and forming the final answer. To remember across turns or sessions, you add state/memory (Sections 7 and 8). [D1]

---

## 6. Documents, search, and RAG

### RAG = an open-book exam for AI

**RAG** (*Retrieval-Augmented Generation*) means: instead of asking the AI to answer from memory (and risk guessing), your app **looks up the relevant pages first** and hands them to the AI with the question.

It happens in **two phases**:
1. **Prep time (ahead of time):** Load documents → split them into chunks → build a searchable index.
2. **Question time (when a user asks):** Search the index for the best chunks → paste those chunks into the prompt → ask the AI to answer using *only* that evidence. [D9]

| Term | Plain meaning |
|---|---|
| **Document** | Text (`page_content`) + info about where it came from (`metadata`, like filename/page) |
| **Loader** | Code that reads files (PDF, Markdown, web pages) into `Document` objects |
| **Chunk** | A small, searchable slice of a longer document |
| **Embedding** | A list of numbers representing the *meaning* of a piece of text |
| **Vector store** | A database that stores embeddings so you can search by meaning |
| **Retriever** | The "search engine" object that fetches top matching chunks for a question |
| **Context** | The passages you hand the AI for the current question |
| **Grounded answer** | An answer backed up by the passages (not made up!) |

### Loading and splitting documents

Always keep `metadata` (like `source`) attached so your app can cite where an answer came from.

```python
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

documents = [Document(
    page_content="The central library opens at 09:00 and closes at 18:00.",
    metadata={"source": "example_library_policy"},
)]

splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=40)
chunks = splitter.split_documents(documents)
print(chunks[0].page_content)
```

- `chunk_size=300` keeps each chunk around 300 characters long.
- `chunk_overlap=40` repeats a small bit of text at the boundary between neighbouring chunks so a sentence doesn't get awkwardly cut in half. [D11]
- **Tip for Markdown files:** If your documents already have clean headings (`##`), `MarkdownHeaderTextSplitter` splits by whole sections instead of slicing mid-sentence, keeping each policy topic neat and complete.

### Keyword search (BM25) vs. Meaning search (Embeddings)

| | BM25 (keyword search) | Embedding / Vector search |
|---|---|---|
| **How it matches** | Counts matching exact words (like a textbook index) | Compares *meaning* using number vectors |
| **Shines when...** | Searching exact codes, names, or IDs (e.g., `CampusNet`, `P2`) | User uses different words (*"lost login"* → *"account recovery"*) |
| **Weakness** | Misses synonyms if exact words don't match | Can pull similar-sounding topics that miss an exact code |
| **Setup needed** | Very lightweight (no embedding model needed) | Needs an embedding model + vector store |

> **Remember:** Neither method is automatically "better." **Hybrid search** combines both. Test on your own questions! [D9, D12]

Here is a tiny BM25 retriever *(reuses `chunks` from above)*:

```python
from langchain_community.retrievers import BM25Retriever

retriever = BM25Retriever.from_documents(
    chunks,
    preprocess_func=lambda text: text.lower().split(),
)
retriever.k = 2
matched_documents = retriever.invoke("library closing time")
```

- `k = 2` means *"give me up to 2 top chunks."*
- **Big gotcha #1:** Most retrievers will still hand back their "best guess" chunks even when *nothing* truly matches! Always check relevance (or let the AI say `"NOT_COVERED"`).
- **Big gotcha #2:** If you clean up words with a stemmer (for example turning `"campus"` into `"campu"`), apply that **same** stemmer to any ignored generic-word list too—otherwise `"campus"` won't match `"campu"` and won't get filtered out. [D12]

A vector store turns into a retriever the same way: `vectorstore.as_retriever(search_kwargs={"k": 3})`. Note that the **chat model** (writes answers) and the **embedding model** (turns text into search numbers) are two separate jobs. [D14]

### Putting it together: a mini RAG chain

*(Uses `model` from Section 4 and `retriever` from above.)*

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel

def get_context(x):
    docs = retriever.invoke(x["question"])
    return "\n\n".join(
        f"Source: {doc.metadata.get('source', 'unknown')}\n{doc.page_content}"
        for doc in docs
    )

qa_prompt = ChatPromptTemplate.from_template(
    "Use the supplied context to answer the question. "
    "If it does not support an answer, say that information is missing. "
    "Mention the supporting source.\n\n"
    "Context: {context}\nQuestion: {question}"
)

rag_chain = (
    RunnableParallel({
        "context": get_context,
        "question": lambda x: x["question"],
    })
    | qa_prompt
    | model
    | StrOutputParser()
)

answer = rag_chain.invoke({"question": "When does central close?"})
```

> **Remember:** RAG does **not** retrain the AI model—it simply hands the AI fresh reference notes right when a question is asked. Always double-check that the cited passage really says what the AI claims! [D9]

### Handy RAG techniques to recognise

| Technique | Plain meaning |
|---|---|
| **Similarity search** | Grab the chunks closest in meaning to the question |
| **Metadata filter** | Only search chunks with matching tags (e.g., `source == "P2"` or `year == 2026`) |
| **MMR** (*Maximal Marginal Relevance*) | Fetch chunks that are both relevant *and* varied (avoids 5 near-duplicate chunks) |
| **Self-querying** | Let the AI turn a user's question into both search keywords and metadata filters |
| **Contextual compression** | Trim out irrelevant sentences from retrieved chunks before answering |
| **Stuff** | Paste all retrieved chunks straight into one prompt (simplest & most common) |
| **Map-reduce** | Summarize each chunk separately, then combine the summaries |
| **Refine** | Build a draft answer from chunk 1, then improve it chunk by chunk |

### Why follow-up questions need chat history too

Suppose a user asks *"When does central close?"* and next asks *"And on Saturday?"*
Searching documents for *"And on Saturday?"* alone will fail because the word `"central"` is missing!
- **Document store** gives you external facts (library hours).
- **Conversation history** tells you what *"it"* or *"Saturday"* refers to.
A common trick is to **rewrite** the follow-up into a complete standalone question (*"When does the central library close on Saturday?"*) *before* searching.

---

## 7. LangGraph: workflows and agents

### State, Nodes, and Edges — the 3 building blocks

Think of LangGraph like a **flowchart with a shared clipboard**:

| Piece | Everyday analogy | What it is in code |
|---|---|---|
| **State** | The clipboard | A dictionary of data passed from step to step |
| **Node** | A box on the flowchart | A Python function that reads the clipboard and returns *updates* |
| **Edge** | A fixed arrow | Always moves from step A to step B |
| **Conditional edge** | A diamond ("if / else") | A small function that checks the clipboard and picks the next step |
| **`START` / `END`** | Entrance and exit doors | Where a run begins and finishes |
| **`compile()`** | Locking in the blueprint | Checks your graph wiring and makes it runnable |

> **Remember:** A node doesn't have to return the whole state—it only returns the fields it wants to **update**. [D6]

### Complete LangGraph example (runs with NO AI model!)

This tiny workflow checks if a meeting date was given. If not, it asks for one; if yes, it answers:

```python
from typing import TypedDict
from langgraph.graph import StateGraph, START, END

class MeetingState(TypedDict, total=False):
    question: str
    date: str
    route: str
    answer: str

def classify(state: MeetingState):
    return {"route": "answer" if state.get("date") else "clarify"}

def clarify(state: MeetingState):
    return {"answer": "Which date would you like to meet?"}

def answer(state: MeetingState):
    return {"answer": f"I can check availability for {state['date']}."}

def choose_route(state: MeetingState):
    return state["route"]

builder = StateGraph(MeetingState)
builder.add_node("classify", classify)
builder.add_node("clarify", clarify)
builder.add_node("answer", answer)
builder.add_edge(START, "classify")
builder.add_conditional_edges(
    "classify", choose_route,
    {"clarify": "clarify", "answer": "answer"},
)
builder.add_edge("clarify", END)
builder.add_edge("answer", END)
graph = builder.compile()

result = graph.invoke({"question": "Can we meet?", "date": ""})
print(result["answer"])
# Output: Which date would you like to meet?
```

Try changing `"date": ""` to `"date": "Thursday"` to watch it take the `"answer"` branch instead!
*(Quick note: `TypedDict` with `total=False` is a type hint for editors—it allows missing keys and does not run Pydantic-style validation at runtime.)*

### Reducers: "replace" vs. "append"

Normally, when a node returns `{"route": "answer"}`, LangGraph **overwrites** the old `route`.
For a chat `messages` list, overwriting would erase the whole conversation! A **reducer** tells LangGraph *how* to merge a new value with the old one. `add_messages` **appends** new messages instead of erasing old ones: [D6]

```python
from typing import Annotated, TypedDict
from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

class ChatState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
```

*(LangGraph also includes a built-in shortcut called `MessagesState` that already has this exact `messages` field set up.)*

### Loops: the agent loop & the essay writer

Because LangGraph supports loops, an agent can think, run a tool, inspect the result, and loop back until it has enough information (**ReAct** = *Reasoning + Acting*):

```mermaid
flowchart TD
    A["AI thinks"] --> B{"Need a tool?"}
    B -->|Yes| C["Run tool"]
    C --> A
    B -->|No| D["Give final answer"]
```

The **Essay Writer** from Course 4 uses the same loop idea on a bigger scale: *plan → research → draft → critique → revise* (looping until the draft is good enough or a max revision limit is reached). [C4]

> **Remember:** Every loop needs a **stop rule** (like a max number of retries) so your agent can't spin forever.

### Persistence & Thread IDs (remembering one chat across turns)

To make a graph remember what happened on turn 1 when turn 2 arrives, attach a **checkpointer** (like `InMemorySaver`) and pass a **`thread_id`** (the chat's ID tag):

```python
from langgraph.checkpoint.memory import InMemorySaver

remembering_graph = builder.compile(checkpointer=InMemorySaver())
config = {"configurable": {"thread_id": "meeting-1"}}

# Turn 1: date is missing -> asks for the date and saves the clipboard
first = remembering_graph.invoke(
    {"question": "Can we meet?", "date": ""}, config=config
)
# Turn 2: same thread_id -> loads the saved clipboard and fills in just the date!
second = remembering_graph.invoke({"date": "Thursday"}, config=config)
print(second["answer"])
```

- **Same `thread_id`** = continues the same conversation.
- **Different `thread_id`** = brand-new, isolated conversation (no leaking between users!).
- **Multi-turn clarification:** If a question is missing two details (like printing location *and* paper size), a `clarify` node can store the unfinished question in `pending_question`, merge the user's partial reply on turn 2, and ask only for the remaining detail until everything is clear.
- **Always load memory first + add a Python safety check:** Put a dedicated `load_memories` node at the very start of your graph (`START -> load_memories -> classify`) so user preferences are always loaded before any decision runs. Pairing the AI router with a small Python guard ensures a clear saved default isn't accidentally ignored by the model.
- `InMemorySaver` lives only in RAM—when you stop Python, it resets. For real apps, swap in a database checkpointer (like SQLite or Postgres). [D15]

### Human-in-the-loop (`interrupt` & `Command`)

Sometimes you want the graph to **pause** and ask a human before sending an email or making a change:

```python
from langgraph.types import interrupt, Command

def review_draft(state):
    approved = interrupt({"draft": state["draft"]})
    return {"approved": approved}

# Register this node in a graph compiled with a checkpointer.
# When it pauses, a human reviews the draft, then resumes on the same thread:
# result = review_graph.invoke(Command(resume=True), config=config)
```

> **Watch out:** When you resume, LangGraph re-runs the paused node from its top line, and `interrupt(...)` returns your resume value (`True`). Don't put side effects (like charging a card or sending an email) *before* `interrupt()`, or they could happen twice! [D16]

### Watching a graph run (streaming & inspecting)

| Code | What it shows you |
|---|---|
| `chain.stream(x)` | Text appearing token by token from a chain |
| `graph.stream(x, stream_mode="updates")` | Only the fields each node changed as it finishes |
| `graph.stream(x, stream_mode="values")` | The entire state clipboard after each step |
| `graph.get_state(config)` | Peek at the saved state for a `thread_id` |

[D17]

---

## 8. Memory and LangMem

### Short-term vs. Long-term memory = *where* it's available

Don't let the names fool you: **"short-term"** vs. **"long-term"** is about **scope** (one chat vs. many chats), not how many minutes it lasts!

| | Short-term memory | Long-term memory |
|---|---|---|
| **Analogy** | Sticky note for **this one chat** | User profile shared across **all chats** |
| **Lives across...** | Turns inside *one* `thread_id` | *Multiple* threads / separate sessions |
| **Typical content** | Recent messages, pending clarifying question | Preferences, user role, past lessons, rules |
| **LangGraph tool** | State + **Checkpointer** | **Store** (key-value / searchable records) |
| **Lookup key** | `thread_id` | A **namespace** (usually includes `user_id`) |

Both can be backed by a real database so nothing is lost on restart. [D15, D18]

### Four classic ways to handle long chat history

When a single conversation gets long, you can't stuff 500 messages into every prompt. Here are the four classic strategies:

| Strategy | What you send to the AI | Tradeoff |
|---|---|---|
| **Buffer** | Every message so far | Full detail, but gets huge and expensive |
| **Window** | Only the last *N* messages (e.g., last 6) | Fast and small, but forgets older turns |
| **Token budget** | As many recent messages as fit a token limit | Predictable cost, might cut off needed context |
| **Summary** | A running short summary of older turns | Saves lots of space, but summaries can miss small details |

In older LangChain courses these were built-in memory classes; in LangGraph you just apply the same ideas when formatting `state["messages"]` for your prompt.

### The three kinds of long-term memory

Remember these three with **Facts · Stories · Rules**:

| Memory type | Easy word | Email assistant example | How it helps later |
|---|---|---|---|
| **Semantic** | **Facts** | *"Sam prefers afternoon meetings"* | Pick afternoon slots automatically |
| **Episodic** | **Stories / Examples** | *"Last week Sam marked a promo newsletter as ignore"* | Show as a past example when a similar email arrives |
| **Procedural** | **Rules / Habits** | *"Always ask Sam before confirming a meeting"* | Updates the assistant's own instructions |

*(Quick vocabulary tip: **Semantic memory** = stored facts; **Semantic search** = searching by meaning using embeddings. Similar names, different things!)* [D18]

### The 5-step life cycle of a memory

1. **User shares something:** *"For normal assignments I print from home."*
2. **Extractor decides:** Is this a lasting preference (save it!) or a one-time thing (skip it)?
3. **Store saves/updates:** Writes the record under that user's namespace.
4. **Next chat loads it:** A brand-new thread for the same user reads their saved records.
5. **Assistant uses it:** Applies the preference—and updates it later if the user changes their mind.

### Using a LangGraph Store directly (namespace + key)

Think of a **namespace** like a folder path (e.g., `("sam", "preferences")`) and a **key** like a filename inside that folder (e.g., `"meeting_time"`):

```python
from langgraph.store.memory import InMemoryStore

store = InMemoryStore()
namespace = ("sam", "preferences")

# Save a preference
store.put(namespace, "meeting_time", {"period": "afternoon"})

# Read it back
item = store.get(namespace, "meeting_time")
if item is not None:
    print(item.value["period"])   # Output: afternoon

# Overwrite with a new preference
store.put(namespace, "meeting_time", {"period": "morning"})
```

- `store.search(namespace)` lists records in that folder (adding `query=...` lets you search by meaning if the store has embeddings configured).
- `InMemoryStore` resets when Python exits; use a database-backed store in production.
- Namespaces keep users organised, and your app must ensure user A only reads user A's namespace. [D19]

### What LangMem adds on top

LangGraph's Store is just the filing cabinet. **LangMem** is the smart assistant that reads conversations and decides *what* to put in, update, or remove from the cabinet:

| LangMem helper | What it does in plain English |
|---|---|
| `create_manage_memory_tool(...)` | Gives an agent a tool to save/update/delete its own memories |
| `create_search_memory_tool(...)` | Gives an agent a tool to search its memories |
| `create_memory_manager(...)` | Extracts/updates memories from messages (you save them yourself) |
| `create_memory_store_manager(...)` | Extracts/updates memories *and* writes them straight into a LangGraph Store |
| `create_prompt_optimizer(...)` | Suggests better system-prompt rules based on user feedback |

Example of creating memory tools for an agent:

```python
from langmem import create_manage_memory_tool, create_search_memory_tool

memory_tools = [
    create_manage_memory_tool(namespace=("sam", "memories")),
    create_search_memory_tool(namespace=("sam", "memories")),
]
```

*(Creating the tools alone doesn't save anything—you must attach them to an agent/graph that has a Store configured.)* [D10, D20]

### Real-world LangMem tips and common traps

Building a real assistant teaches four practical rules that save hours of debugging:

| Practical rule | Plain-language reason |
|---|---|
| **Tag *when* a preference applies (default to `general`)** | Save a `situation` field alongside each preference. Use `general` for broad habits (*"I usually print A4 from home"*), and only set a narrower situation when the user explicitly names one (*"for posters I use the Media Lab"*). If two saved situations conflict and the user just asks *"How do I print?"*, ask which one they mean! |
| **Turn off automatic deletes (`enable_deletes=False`)** | Lightweight models can accidentally delete saved preferences during ordinary chats that don't mention them. With `enable_deletes=False`, LangMem can still **add** new preferences and **update** old ones in place, while a manual **Clear user memories** button handles deletion safely. |
| **Ignore one-time exceptions** | If a user says *"Normally I print from home, but today only I'm on campus,"* follow *"on campus"* for this turn without overwriting their saved home default. |
| **Save to disk for live apps, keep tests in RAM** | `InMemoryStore` forgets everything when you restart Streamlit or the terminal. Backing it with a simple local JSON file (or database) keeps memories alive across restarts, while automated tests still use a fresh in-RAM store so tests stay clean and isolated. |

### Two ways to organize memories: Profile vs. Collection

| Style | Analogy | Example | Watch out for... |
|---|---|---|---|
| **Profile** | One single contact card | One object holding role, time zone, style | Make sure updating one field doesn't erase the others |
| **Collection** | A stack of index cards | Many separate cards for different preferences/situations | Needs update logic so you don't pile up duplicates or contradictions |

[D18]

### Episodic memory & Procedural memory in practice

- **Episodic (past examples):** Save the situation, what the assistant did, and what the user corrected. Next time a similar email/question shows up, drop 1–3 of those past examples into the prompt (**few-shot prompting**) so the AI follows the same pattern. [D21]
- **Procedural (better instructions):** If you tell an assistant *"Stop confirming meetings without asking me,"* a prompt optimizer rewrites the assistant's system instructions and your app saves the new instructions for next time. Notice: this adapts behavior by improving the **prompt**, *not* by retraining the AI model's weights! Always test revised prompts on old cases to make sure nothing broke. [D22]

### When to update memory: Hot path vs. Background

| Timing | How it feels to the user | Tradeoff |
|---|---|---|
| **Hot path** (during the turn) | Memory is saved *before* the reply finishes | Available immediately on the very next second, but adds slight wait time |
| **Background** (after the turn) | Reply arrives fast; memory updates right after in a separate worker | Faster replies, but tiny delay before the memory appears |

*(Quick Python note: just writing `await some_func()` still makes the current turn wait! True background work runs outside the response path.)* [D23]

---

## 9. Evaluation and debugging

### Don't trust a smooth-sounding answer—check every step

An AI can write a polite, confident answer while silently making a bad search or taking the wrong route. Build a small test suite of cases (e.g., 15–25 questions with expected routes and facts) and run the **exact same cases** before and after any change.

| What to test | Question to ask yourself |
|---|---|
| **Retrieval** | Did the right policy chunk actually show up in the search results? |
| **Answer accuracy** | Do the key facts match the real policy? |
| **Citations** | Does the cited `Source: Pn` really support what the answer says? |
| **Tool use** | Did the AI pick the right tool with the right arguments? |
| **Clarification** | When key details were missing, did it ask a helpful question instead of guessing? |
| **Abstention** | When the topic wasn't covered, did it honestly say so? |
| **Memory** | Does a brand-new thread recall the right user's preference—and *never* leak it to another user? |
| **Speed & cost** | How many model calls, tokens, and seconds did it take? |

You can compare against expected key facts or use an LLM grader, but always have a human inspect real failures before declaring victory. [C1]

### Testing fast and free with an offline "stunt double" (`FakeLLM`)

Calling a live cloud AI during every code check is slow and uses API quota. A common practice is writing a tiny **fake model** (like `tests/fakes.py`) that uses simple `if`/keyword rules instead of real AI thinking:
- **Great for:** checking that your wiring works—buttons click properly, follow-up chats stay in the same thread, Alice's memories never leak to Bob, and `load_memories` runs before `classify`.
- **Never use it for:** measuring real AI answer quality. Always run real evaluation scores against the real model.

### How to debug: follow the data trail

When something goes wrong, check the step *right before* the mistake:
- **Wrong answer from docs?** Look at what the **retriever** actually returned first—did the right chunk even make it into the prompt?
- **Took the wrong route?** Print what the **classifier** saw (history, pending question, memories) and what label it returned.
- **Forgot a preference?** Check three things in order: *(1) Was it saved? (2) Was it looked up under the exact same namespace/`user_id`? (3) Was it pasted into the prompt?*

Logging each step's inputs/outputs (or using LangSmith traces) makes bugs obvious in seconds.

### 12 rapid-fire self-check questions

Cover the right column and try answering each question in your own words:

| Question | Short plain-English answer |
|---|---|
| What does `prompt \| model \| parser` do? | Fills the prompt, calls the AI, and cleans up the reply |
| What does `x["question"]` mean? | Grab the value stored under `"question"` inside dictionary `x` |
| Why use Pydantic? | Define an exact data shape and validate that values match it |
| Does the AI execute a tool itself? | No—the AI requests the tool + inputs; *your Python code* runs it |
| Why is RAG useful? | Gives the AI real evidence at question time (like an open-book exam) |
| Why use LangGraph instead of a plain chain? | When you need branches, loops, pausing for humans, or saved state |
| What should a LangGraph node return? | Only the state fields it wants to update |
| How do two turns stay in one conversation? | Use the same `thread_id` with a checkpointer |
| How does a *new* chat remember a user's preference? | Look up that user's saved records in a LangGraph Store (`user_id` namespace) |
| What does LangMem add? | Tools/managers that extract, update, search memories and optimize prompts |
| Why put `load_memories` before `classify`? | So saved preferences are always loaded before any routing decision is made |
| Why use `enable_deletes=False` in LangMem? | Stops routine turns from accidentally erasing saved preferences while still allowing inserts and updates |

### Hands-on practice order

1. Run the dictionary and `Echo` class examples and predict what they print.
2. Run `prompt | model | StrOutputParser()` and print each middle step.
3. Try breaking a Pydantic model (e.g., pass `n=-1` into `ArtistSearch`) to see validation catch it.
4. Call `@tool` directly in Python, then inspect `model_with_tools.invoke(...).tool_calls`.
5. Run BM25 search on a few short docs and inspect *what chunks came back* before generating an answer.
6. Run the `MeetingState` graph with an empty date and a real date to hit both branches.
7. Run the checkpointer example with the same `thread_id`, then try a different `thread_id`.
8. Put, get, and update a record in `InMemoryStore`.
9. Explain out loud the difference between a **fact** (semantic), a **past example** (episodic), and a **rule** (procedural).

---

## 10. Syntax cheat sheet and sources

### Older course code vs. modern code

The five courses were filmed across different versions of LangChain/LangGraph. Use this translator when reading older notebooks: [D13]

| Older course code | Modern equivalent to recognise |
|---|---|
| `from langchain.prompts import ChatPromptTemplate` | `from langchain_core.prompts import ChatPromptTemplate` |
| `from langchain.schema.output_parser import StrOutputParser` | `from langchain_core.output_parsers import StrOutputParser` |
| `langchain.schema.runnable.RunnableMap` | `langchain_core.runnables.RunnableParallel` (`RunnableMap` is an alias) |
| `retriever.get_relevant_documents(q)` | `retriever.invoke(q)` |
| `model.bind(functions=functions)` | `model.bind_tools(tools)` |
| `convert_pydantic_to_openai_function(...)` | Handled directly by modern `@tool` / `.bind_tools(...)` |
| `LLMChain` / `SequentialChain` | LCEL (`prompt \| model \| parser`), or legacy `langchain-classic` |
| `ConversationBufferMemory` | LangGraph state (`messages` + checkpointer) |
| `MemorySaver` | `InMemorySaver` (same in-RAM checkpointer idea) |
| `langgraph.prebuilt.create_react_agent` | `langchain.agents.create_agent` |

### Quick syntax lookup

| Syntax | What it does |
|---|---|
| `ChatPromptTemplate.from_template(...)` | Build a single-string prompt with `{slots}` |
| `ChatPromptTemplate.from_messages(...)` | Build a chat prompt with system/human/AI roles |
| `StrOutputParser()` | Pull plain text out of an `AIMessage` |
| `RunnableParallel({...})` | Build multiple named fields from one input at the same time |
| `RunnableLambda(fn)` | Wrap any normal Python function so it works with `\|` |
| `RunnablePassthrough()` | Pass the input forward unchanged |
| `.with_structured_output(Schema)` | Force the model to fill out a Pydantic schema |
| `@tool` and `.bind_tools([...])` | Turn Python functions into tools and show them to the model |
| `StateGraph(State)` | Start building a LangGraph workflow around a State shape |
| `.add_node(name, fn)` | Add one step to the graph |
| `.add_edge(a, b)` | Always go from step `a` to step `b` |
| `.add_conditional_edges(...)` | Pick the next step dynamically using a routing function |
| `.compile(checkpointer=..., store=...)` | Finalize the graph with short-term and/or long-term memory |
| `Annotated[..., add_messages]` | Tell LangGraph to *append* messages instead of overwriting |
| `interrupt(...)` / `Command(resume=...)` | Pause for human input and resume later |
| `MarkdownHeaderTextSplitter(...)` | Split Markdown docs cleanly by `#` / `##` headings |
| `store.put(ns, key, val)` | Save or overwrite a long-term record |
| `store.get(ns, key)` | Read one record by exact key |
| `store.search(ns, ...)` | List or search records inside a namespace |
| `create_memory_store_manager(..., enable_deletes=False)` | Let LangMem add/update preferences in a Store without accidental deletes |

### Course sources

- [C1 LangChain for LLM Application Development](https://www.deeplearning.ai/courses/langchain/)
- [C2 Functions, Tools, and Agents with LangChain](https://www.deeplearning.ai/courses/functions-tools-agents-langchain/)
- [C3 LangChain: Chat with Your Data](https://www.deeplearning.ai/courses/langchain-chat-with-your-data/)
- [C4 AI Agents in LangGraph](https://www.deeplearning.ai/courses/ai-agents-in-langgraph/)
- [C5 Long-Term Agentic Memory with LangGraph](https://www.deeplearning.ai/courses/long-term-agentic-memory-with-langgraph/)

### Official technical references

- [D1 LangChain overview](https://docs.langchain.com/oss/python/langchain/overview)
- [D2 Models and tool calling](https://docs.langchain.com/oss/python/langchain/models)
- [D3 Chat prompt templates](https://reference.langchain.com/python/langchain-core/prompts/chat/ChatPromptTemplate)
- [D4 Runnable interface](https://reference.langchain.com/python/langchain-core/runnables/base/Runnable)
- [D5 Runnable composition and fallbacks](https://github.com/langchain-ai/langchain/blob/master/openwiki/runnables.md)
- [D6 LangGraph Graph API](https://docs.langchain.com/oss/python/langgraph/graph-api)
- [D7 Pydantic fields](https://docs.pydantic.dev/latest/concepts/fields/)
- [D8 Structured output](https://docs.langchain.com/oss/python/langchain/structured-output)
- [D9 Retrieval](https://docs.langchain.com/oss/python/langchain/retrieval)
- [D10 LangMem introduction](https://langchain-ai.github.io/langmem/)
- [D11 Recursive text splitting](https://docs.langchain.com/oss/python/integrations/splitters/recursive_text_splitter)
- [D12 BM25 retriever](https://reference.langchain.com/python/langchain-community/retrievers/bm25/BM25Retriever)
- [D13 LangChain migration guide](https://docs.langchain.com/oss/python/migrate/langchain-v1)
- [D14 Chroma retrieval integration](https://docs.langchain.com/oss/python/integrations/vectorstores/chroma)
- [D15 LangGraph persistence](https://docs.langchain.com/oss/python/langgraph/persistence)
- [D16 LangGraph interrupts](https://docs.langchain.com/oss/python/langgraph/interrupts)
- [D17 LangGraph streaming](https://docs.langchain.com/oss/python/langgraph/streaming)
- [D18 Memory concepts](https://langchain-ai.github.io/langmem/concepts/conceptual_guide/)
- [D19 LangGraph stores](https://docs.langchain.com/oss/python/langgraph/stores)
- [D20 LangMem memory tools](https://langchain-ai.github.io/langmem/guides/memory_tools/)
- [D21 Episodic memories](https://langchain-ai.github.io/langmem/guides/extract_episodic_memories/)
- [D22 Prompt optimisation](https://langchain-ai.github.io/langmem/guides/optimize_memory_prompt/)
- [D23 Background memory processing](https://langchain-ai.github.io/langmem/background_quickstart/)

*Note: Code blocks marked as using earlier variables are continuations. All Python snippets have been syntax-checked; live model and database calls are not executed when reading these notes.*
