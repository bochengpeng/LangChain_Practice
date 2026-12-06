# LangChain LangGraph and LangMem learning notes

A plain-language overview of the five DeepLearning.AI courses you shared about these libraries. Use the course map to remember what each course contributes, then use the examples to trace how data moves through an application.

Updated 1 December 2026. These notes combine your original file, the lesson screenshots shared in this conversation, public course outlines, and official documentation. Examples are simplified learning examples. They illustrate the concepts without reproducing the complete course notebooks.

## Contents

1. [The big picture](#1-the-big-picture)
2. [What each course teaches](#2-what-each-course-teaches)
3. [Python and setup](#3-python-and-setup)
4. [LangChain prompts models and LCEL](#4-langchain-prompts-models-and-lcel)
5. [Pydantic structured output and tools](#5-pydantic-structured-output-and-tools)
6. [Documents search and RAG](#6-documents-search-and-rag)
7. [LangGraph workflows and agents](#7-langgraph-workflows-and-agents)
8. [Memory and LangMem](#8-memory-and-langmem)
9. [Evaluation and review](#9-evaluation-and-review)
10. [Syntax reference and sources](#10-syntax-reference-and-sources)

## 1 The big picture

**LangChain helps connect model calls, prompts, tools and data.** For example, an application can retrieve a library policy, place it in a prompt, and ask a model to answer a reader’s question.

**LangGraph helps control a workflow and keep its state.** You define steps and paths, including branches and loops. For example, the workflow can ask for missing information, search again, or pause for human review.

**LangMem supplies utilities for remembering useful information and improving instructions.** For example, an email assistant can save a preference, retrieve a similar past decision, or revise its instructions after feedback.

| Part | Its job | Simple example |
|---|---|---|
| Chat model | Generates a response or proposes a tool call | Suggest a reply to an email |
| LangChain | Provides model interfaces and composable application components | Assemble a prompt and call the model |
| LangGraph | Coordinates steps and carries working state | Route an email to ignore, notify or respond |
| LangGraph store | Holds records accessible across conversations | Keep a user’s meeting preferences |
| LangMem | Helps extract, retrieve and manage memories or improve prompts | Update a remembered preference |

A LangGraph node can contain a LangChain chain. LangMem can use LangGraph’s store. You can also build a graph containing ordinary Python functions without calling a model.

Sources for the overall relationship are [D1], [D6] and [D10].

## 2 What each course teaches

### LangChain for LLM Application Development

| Main lesson | What to understand |
|---|---|
| Models Prompts and Parsers | Prepare a request, call a model and read its response |
| Memory | Carry useful conversation information into later calls |
| Chains | Connect operations into a reusable sequence |
| Question and Answer | Answer questions using external documents |
| Evaluation | Check whether the application produces useful answers |
| Agents | Let a model choose tools as part of solving a task |

**Practice explaining** how a question becomes a prompt, what the model returns, and how the application checks the result. See sections 4, 6 and 9. Course source [C1].

### Functions Tools and Agents with LangChain

| Main lesson | What to understand |
|---|---|
| OpenAI Function Calling | A model can propose a function name and arguments |
| LangChain Expression Language or LCEL | Compose runnable components using `\|` |
| OpenAI Function Calling in LangChain | Describe inputs and connect function calling to application code |
| Tagging and Extraction | Classify text and extract named fields |
| Tools and Routing | Choose an operation based on the request |
| Conversational Agent | Combine tool use with conversation context |

**Practice explaining** the difference between describing a tool, requesting it, executing it and returning its result. See sections 4 and 5. Course source [C2].

### LangChain Chat with Your Data

| Main lesson | What to understand |
|---|---|
| Document Loading | Bring text and source information into the application |
| Document Splitting | Divide long documents into usable chunks |
| Vectorstores and Embedding | Represent text numerically and search stored chunks |
| Retrieval | Select useful evidence for a question |
| Question Answering | Give the retrieved evidence to a model |
| Chat | Handle follow-up questions using conversation context |

**Practice explaining** which passage supports an answer and what should happen when evidence is missing. See section 6. Course source [C3].

### AI Agents in LangGraph

| Main lesson | What to understand |
|---|---|
| Build an Agent from Scratch | Implement the model and tool loop in Python |
| LangGraph Components | Express the workflow using state, nodes and edges |
| Agentic Search Tools | Use search results within an agent workflow |
| Persistence and Streaming | Keep execution state and observe results as work proceeds |
| Human in the loop | Pause so a person can inspect or change a decision |
| Essay Writer | Combine research, drafting, review and revision |

**Practice explaining** why a workflow needs a branch or loop and which values each node updates. See section 7. Course source [C4].

### Long Term Agentic Memory with LangGraph

The course begins with agent-memory concepts and a baseline email assistant. It then adds semantic memory, episodic memory and procedural memory in stages.

| Stage | What is added | Teaching example |
|---|---|---|
| Baseline | Route and handle incoming email | Decide whether to respond |
| Semantic memory | Facts and preferences | Remember preferred meeting times |
| Episodic memory | Past cases used as examples | Recall a corrected email-routing decision |
| Procedural memory | Instructions improved through feedback | Ask before confirming a meeting |

**Practice explaining** what was saved, how it is retrieved and how it affects a later decision. See section 8. Course source [C5].

## 3 Python and setup

### Dictionary keys and lambda functions

A dictionary stores values under names called keys.

```python
request = {"question": "When does the library close?"}
print(request["question"])
# When does the library close?

get_question = lambda x: x["question"]
print(get_question(request))
```

In `lambda x: x["question"]`, `x` is a temporary parameter name. It receives the input dictionary. `"question"` is the dictionary key, and the actual question is its value. This lambda performs the same operation as the following function.

```python
def get_question(x):
    return x["question"]
```

| Syntax | Plain meaning |
|---|---|
| `x["question"]` | Get a required value, raising `KeyError` if the key is absent |
| `x.get("question")` | Get the value, or `None` when it is absent |
| `x.get("question", "")` | Use an empty string when the key is absent |
| `messages[-1]` | Select the last item in the list |
| `response.content` | Access an object’s content attribute |
| `"{question}"` inside a prompt | A named placeholder to fill later |

### What def and the special methods mean

`def` defines a function. A function inside a class is a method, and `self` refers to the instance whose method is running.

```python
class Echo:
    def __init__(self, prefix="Reply"):
        self.prefix = prefix

    def __call__(self, message):
        return f"{self.prefix}: {message}"

assistant = Echo("Hello")
print(assistant("Sam"))  # Hello: Sam
```

`Echo("Hello")` normally triggers initialisation through `__init__`. Calling the instance with `assistant("Sam")` triggers `__call__`. Creating an instance does not automatically run `__call__`. Classes can inherit these methods or omit a custom definition.

### Packages and integrations

Use a virtual environment for exercises. These commands install the main packages used by the examples.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install langchain langchain-core langgraph pydantic
python -m pip install langchain-ollama
```

Install extra packages when you reach the related examples.

```powershell
python -m pip install langchain-community rank-bm25 langchain-text-splitters
python -m pip install langmem
```

Installation names can contain hyphens while Python import names use underscores, for example `langchain-ollama` and `langchain_ollama`.

The model examples below use `ChatOllama` from your original notes. Ollama must be running, and the named model must be downloaded locally. Tool calling and structured output require a model and integration that support those features. A hosted provider uses its own integration package and credentials.

Keep the original dependency versions when reproducing a course notebook. Section 10 explains common older imports. [D1, D13]

## 4 LangChain prompts models and LCEL

### Terms that appear throughout the courses

| Term | Plain meaning |
|---|---|
| LLM | A language model that generates outputs from its input |
| Token | A unit used to process text, often a word or part of a word |
| Context window | The amount of input and output a model can handle in one request |
| Parser | Code that reads output and converts it to a usable representation |
| Hallucination | Generated content that is unsupported or incorrect |

A long conversation consumes context space. The application chooses which instructions, messages, documents and memories to supply for each request.

### Calling a model

```python
from langchain_ollama import ChatOllama

model = ChatOllama(model="qwen3:4b", temperature=0)
response = model.invoke("Explain what a library catalogue is.")
print(response.content)
```

`model` is a Python wrapper around the model service. `invoke()` runs a request. A chat response is generally an `AIMessage`. Its content may contain text or structured content blocks, depending on the provider and request.

`temperature` affects sampling when supported. A value of zero generally reduces variation. Accuracy still depends on the model, input and task. [D2]

### Prompt templates and messages

```python
from langchain_core.prompts import ChatPromptTemplate

prompt = ChatPromptTemplate.from_messages([
    ("system", "Explain ideas using plain language and one example."),
    ("human", "Explain {topic}."),
])

prepared = prompt.invoke({"topic": "embeddings"})
print(prepared.to_messages())
```

| Item | Purpose |
|---|---|
| System message | Provides application instructions |
| Human message | Supplies the user’s input |
| AI message | Represents a model response |
| Tool message | Returns an executed tool’s result to the model |
| `MessagesPlaceholder("history")` | Inserts a supplied list of earlier messages |

The template formats messages. The model generates the response. A history placeholder needs the application to supply history. [D3]

### LCEL and the pipe operator

LCEL stands for LangChain Expression Language. The pipe operator passes one component’s output into the next component.

```python
from langchain_core.output_parsers import StrOutputParser

chain = prompt | model | StrOutputParser()
answer = chain.invoke({"topic": "embeddings"})
print(answer)
```

| Step | Input | Output |
|---|---|---|
| Prompt template | Dictionary containing `topic` | Formatted chat prompt |
| Chat model | Formatted prompt | Model message |
| String parser | Model message | Text |

A runnable is a component that follows LangChain’s standard execution interface. Composing runnables produces another runnable. [D4]

### Common execution methods

| Method | Use |
|---|---|
| `invoke(input)` | Run one input and return its result |
| `batch([input1, input2])` | Run several independent inputs |
| `stream(input)` | Iterate over output as the runnable produces it |
| `await ainvoke(input)` | Run one input through the asynchronous interface |

For example, `chain.batch([{"topic": "books"}, {"topic": "maps"}])` returns two answers. A batch does not automatically form a conversation between those inputs. Streaming behaviour depends on the components in the chain. [D4]

### Different chain arrangements

| Arrangement | What happens | Example |
|---|---|---|
| Sequential | The next step uses a previous result | Summarise a review, then translate the summary |
| Parallel | Branches receive the same input | Produce a summary and sentiment label |
| Routed | A decision selects a path | Send a maths request to a calculator tool |

LCEL supplies composition primitives. LangGraph adds explicit state and execution paths when the workflow needs them.

### RunnableMap and preparing prompt inputs

The LCEL lesson uses a mapping to build `context` and `question`. Each branch receives the same original input. `RunnableMap` is an alias of `RunnableParallel` in Python.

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

Here `lookup_context` returns fixed teaching data. A real retrieval function would search documents. The mapping produces a dictionary like this.

```json
{
  "context": "The example library closes at 18:00.",
  "question": "When does the library close?"
}
```

You can then compose `inputs | qa_prompt | model | StrOutputParser()` when `qa_prompt` has matching `{context}` and `{question}` placeholders. [D5]

### Binding settings and handling failures

`bind(...)` returns a runnable with selected invocation arguments attached. Tool descriptions can be attached with `model.bind_tools([...])`.

A fallback tries another runnable when a configured exception occurs. For example, `primary_chain.with_fallbacks([backup_chain])` tries the backup after failure. An incorrect answer returned successfully will need an explicit quality check to trigger an alternative. Place the parser inside the protected chain if parsing failures should activate its fallback. [D2, D4, D5]

## 5 Pydantic structured output and tools

### Pydantic and Field

Pydantic defines data structures and validates values against them. A schema describes the expected fields, types and constraints.

```python
from pydantic import BaseModel, Field

class ArtistSearch(BaseModel):
    artist_name: str = Field(description="Name of the artist")
    n: int = Field(description="Number of songs", gt=0)

search = ArtistSearch(artist_name="Taylor Swift", n=3)
print(search.artist_name)
print(search.model_dump())
```

| Syntax | Meaning |
|---|---|
| `BaseModel` | Supplies Pydantic validation features |
| `artist_name: str` | Defines a text field |
| `n: int` | Defines an integer field |
| `Field(description=...)` | Documents the field for schemas and integrations |
| `gt=0` | Requires a value greater than zero |
| `model_dump()` | Converts the validated instance to a dictionary |

Pydantic may convert compatible inputs, such as a numeric string to an integer, unless strict validation is configured. A description explains a field. Constraints and validators enforce rules. [D7]

### Structured model output

```python
from typing import Literal
from pydantic import BaseModel, Field

class EmailLabel(BaseModel):
    category: Literal["meeting", "promotion", "other"]
    summary: str = Field(description="One sentence describing the email")

structured_model = model.with_structured_output(EmailLabel)
label = structured_model.invoke("Can we meet on Thursday afternoon?")
print(label.category)
```

This continuation uses the model from section 4. The integration requests and parses the declared output shape. Successful validation establishes the structure of the data. You still need to check whether the classification is appropriate. [D8]

**Tagging** assigns labels, such as a category or language. **Extraction** pulls out values, such as a person’s name or a proposed meeting date. Both can use structured output. [C2]

### A tool describes an executable operation

```python
from langchain_core.tools import tool

@tool
def get_library_hours(branch: str) -> str:
    """Look up opening hours for an example library branch."""
    hours = {"central": "09:00 to 18:00", "west": "10:00 to 17:00"}
    return hours.get(branch.lower(), "Unknown branch")

print(get_library_hours.invoke({"branch": "central"}))
```

This function uses fixed example records. A production tool could call a database or API.

The decorator makes the function available as a LangChain tool. The name, docstring and input types help describe what it does. Binding it gives the model information it can use to request a call.

```python
model_with_tools = model.bind_tools([get_library_hours])
message = model_with_tools.invoke("When does the central branch close?")
print(message.tool_calls)
```

The tool loop has separate stages.

1. The model returns a requested tool name and arguments.
2. Application code or an agent runtime executes the function.
3. A tool message returns the result, associated with the requested call ID.
4. The model uses that result to continue or answer.

When several tools are supplied, the model can select a relevant one, or answer without a tool when appropriate. [D2]

### A prebuilt conversational agent

This continuation uses `model` and `get_library_hours` defined above. Its selected model must support tool calling.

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

The runtime handles the tool loop. Conversation continuity requires state/history management, discussed in sections 7 and 8. [D1]

## 6 Documents search and RAG

### What RAG does

Retrieval augmented generation, or RAG, retrieves relevant external information and includes it in a model’s input to help answer a question.

The preparation stage loads documents, splits them and builds a searchable index. At question time, a retriever selects passages and the model receives those passages with the question. [D9]

| Term | Plain meaning |
|---|---|
| Document | Text plus metadata such as its source or page |
| Loader | Reads content from a PDF, web page or another source |
| Chunk | A smaller piece of a document |
| Embedding | A numerical representation used to compare text |
| Vector store | Stores vectors and related records for similarity search |
| Retriever | Selects documents for a query |
| Context | Information supplied to a model for the current call |
| Grounded answer | An answer whose claims are supported by the supplied evidence |

### Loading and splitting

A loader produces documents. Keep source metadata so answers can point back to evidence. The following self-contained example starts from text directly.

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

With its default length function, chunk size is measured in characters. Overlap targets some repeated text across neighbouring chunks to preserve continuity. Tune these values to the document and test questions. [D11]

### BM25 and embedding search

| Comparison | BM25 keyword search | Embedding search |
|---|---|---|
| Main signal | Matching terms and their distribution in documents | Similarity between numerical text representations |
| Useful example | Finding an exact product code or technical term | Connecting “lost login details” with “account recovery” |
| Common limitation | Different wording can reduce matching | Similar meanings can distract from exact identifiers |
| Setup | Tokenisation and a keyword index | An embedding model and vector index |

Neither method wins on every dataset. Compare them on your own questions. Hybrid retrieval combines both approaches. BM25 is an additional comparison from your earlier questions, alongside the course’s vector-search topics. [D9, D12]

The following continuation uses `chunks` from the splitting example.

```python
from langchain_community.retrievers import BM25Retriever

retriever = BM25Retriever.from_documents(
    chunks,
    preprocess_func=lambda text: text.lower().split(),
)
retriever.k = 2
matched_documents = retriever.invoke("library closing time")
```

`k` requests up to that many documents. Keyword and vector retrievers can return ranked candidates even when evidence is weak. Inspect relevance before using them as support. [D12]

A vector store similarly exposes a retriever through an expression such as `vectorstore.as_retriever(search_kwargs={"k": 3})`. Creating that vector store also requires an embedding function. Chat generation and embedding generation are separate tasks. [D14]

### A small RAG chain

This continuation needs `model` from section 4 and `retriever` from the previous example.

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

The prompt requests evidence-based behaviour. Verify that a cited passage actually supports each important claim. RAG supplies additional context to a model call and does not itself retrain the model. [D9]

### Retrieval and question answering options

These are useful techniques to recognise when reviewing the document-chat lessons and their code.

| Technique | Purpose |
|---|---|
| Similarity search | Select chunks most similar to the query |
| Metadata filter | Restrict candidates by attributes such as source or year |
| Maximum marginal relevance or MMR | Balance query relevance with diversity among returned chunks |
| Self-querying | Use a model to turn a request into search text and supported metadata filters |
| Contextual compression | Reduce retrieved material to content useful for the question |
| Stuff | Put selected passages into one answer prompt |
| Map reduce | Process passages separately, then combine intermediate results |
| Refine | Revise an answer while processing further passages |

For example, five nearly identical passages about one library branch may be less useful than passages covering the different branches being compared. MMR can help diversify candidates. The best setting depends on the question. [C3, D14]

### Follow-up questions need context

A conversation might contain “When does central close?” followed by “And on Saturday?” The application needs enough history to identify the branch and the missing day. One approach rewrites the follow-up as a standalone retrieval question before searching.

A document store supplies external evidence. Conversation state supplies what the user has already asked. Both may be needed for the same answer.

## 7 LangGraph workflows and agents

### State nodes and edges

| Component | Plain meaning |
|---|---|
| State | Working data carried through the workflow |
| Node | A function performing one step and returning updates |
| Edge | A path between steps |
| Conditional edge | Chooses a path from the current result |
| `START` | Entry into the workflow |
| `END` | End of that execution path |
| `compile()` | Checks and prepares the graph for execution |

A node can call a model, search documents, run Python logic or collect human input. The workflow’s choice of path can come from ordinary rules or a model decision. [D6]

### A complete graph example without a model

This example asks for a missing date before attempting a meeting reply. It runs with LangGraph installed and needs no model credentials.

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
```

The output is `Which date would you like to meet?`. Try a nonempty date to follow the other route. The node only returns the fields it updates. `TypedDict` describes the expected dictionary structure to type checkers, and `total=False` allows keys to be omitted. It does not provide Pydantic-style runtime validation.

### Reducers and message state

A reducer specifies how a new field value combines with its existing value. Without a custom reducer, ordinary field updates replace the prior value. For messages, `add_messages` appends new messages and can replace a message with an existing ID. [D6]

```python
from typing import Annotated, TypedDict
from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

class ChatState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
```

`MessagesState` is a ready-made graph state containing a messages field with that reducer. A normal Python list does not independently create conversation memory.

### The agent loop and essay writer

An agent can repeatedly request a tool, inspect its returned result and choose the next action. ReAct refers to an approach combining reasoning and actions. The application executes the actions through its tool code.

```mermaid
flowchart TD
    A["Model step"] --> B{"Tool requested"}
    B -->|Yes| C["Execute tool"]
    C --> A
    B -->|No| D["Return answer"]
```

The essay example applies a broader revision workflow. A simplified version creates a plan, researches the topic, writes a draft, reviews it and revises it when needed. A revision counter can limit the number of cycles. [C4]

A loop needs a completion condition. For your own exercises, define a maximum number of attempts and an outcome when that limit is reached.

### Persistence and thread IDs

A checkpointer saves graph state so a conversation or workflow can continue. The following continuation recompiles the meeting graph with a checkpointer.

```python
from langgraph.checkpoint.memory import InMemorySaver

remembering_graph = builder.compile(checkpointer=InMemorySaver())
config = {"configurable": {"thread_id": "meeting-1"}}

first = remembering_graph.invoke(
    {"question": "Can we meet?", "date": ""}, config=config
)
second = remembering_graph.invoke({"date": "Thursday"}, config=config)
print(second["answer"])
```

The same thread ID loads the earlier state, so the second input can update only the date. A new thread starts its own state. `InMemorySaver` loses its checkpoints when the process ends. Use a database-backed checkpointer to retain them across restarts. [D15]

### Human review and interrupts

A human-in-the-loop workflow pauses for a person’s input. The following node is a separate integration fragment for a graph whose state includes `draft` and `approved`.

```python
from langgraph.types import interrupt, Command

def review_draft(state):
    approved = interrupt({"draft": state["draft"]})
    return {"approved": approved}

# Register this node in a graph compiled with a checkpointer.
# After that graph pauses, resume using the same thread configuration.
# result = review_graph.invoke(Command(resume=True), config=config)
```

The resume value becomes the return value of `interrupt()`. On resume, the interrupted node runs again from its beginning. Put external actions after review or make repeated execution safe, so resuming does not duplicate work. [D16]

### Streaming and inspecting state

| Expression | What you inspect |
|---|---|
| `chain.stream(input_data)` | Progressive output from a runnable chain |
| `graph.stream(input_data, stream_mode="updates")` | Node updates as the graph executes |
| `graph.stream(input_data, stream_mode="values")` | Current full state after execution steps |
| `graph.get_state(config)` | Saved state and execution information for a thread |

Model-token streaming and graph-state streaming reveal different parts of execution. A state update can arrive after a whole node has completed. [D17]

## 8 Memory and LangMem

### Short term and long term describe scope

| Comparison | Short-term memory | Long-term memory |
|---|---|---|
| Available within | A conversation thread | Multiple threads or sessions |
| Typical content | Recent messages and the current draft | Preferences, facts, examples or instructions |
| LangGraph mechanism | State with a checkpointer | Records in a store |
| Identifier | Thread ID | Custom namespace, often containing a user ID |

Both can use persistent databases. “Short term” refers to thread scope, not necessarily a short retention period. [D15, D18]

### Conversation memory strategies from the introductory course

| Strategy | What the application sends onward | Tradeoff |
|---|---|---|
| Buffer | The accumulated conversation | Preserves detail but grows over time |
| Window | A selected number of recent turns or messages | Limits history but may lose older details |
| Token budget | History selected to fit a token limit | Controls size but can remove needed context |
| Summary | A condensed description of the conversation | Saves space but can omit detail or introduce errors |

The older course uses memory classes to demonstrate these ideas. In a graph application, you can implement the same strategies while preparing messages from state. A summary of one thread and a store shared across threads serve different scopes.

### Three kinds of remembered content

| Type | Easy meaning | Email example | How it helps |
|---|---|---|---|
| Semantic | Facts we know | Sam prefers afternoon meetings | Suggest suitable times |
| Episodic | Cases that happened | Sam corrected a newsletter’s route to ignore | Supply examples for a similar decision |
| Procedural | Instructions we follow | Ask before confirming a meeting | Guide later actions |

These categories describe the memory’s content. Semantic memory can be retrieved through a known key or a search. Semantic search specifically means searching by meaning. [D18]

### How a memory affects a later conversation

1. The user supplies information or feedback.
2. Code or a memory utility decides what to save or update.
3. The application stores a useful record.
4. A later interaction retrieves that record.
5. The retrieved information is included in the decision or model input.

For example, on Monday Sam prefers afternoon meetings. On Thursday, the assistant retrieves that preference while checking availability. If Sam later changes the preference, the saved record needs updating.

### A store namespace and a key

A namespace groups records, and a key identifies one record inside it. This complete example demonstrates direct storage operations.

```python
from langgraph.store.memory import InMemoryStore

store = InMemoryStore()
namespace = ("sam", "preferences")
store.put(namespace, "meeting_time", {"period": "afternoon"})

item = store.get(namespace, "meeting_time")
if item is not None:
    print(item.value["period"])

store.put(namespace, "meeting_time", {"period": "morning"})
```

The printed value is `afternoon`. The final line replaces that record’s value. A later read returns `morning`.

`store.search(namespace)` lists matching records up to its result limit. Similarity search using `query=...` needs a compatible embedding index. `InMemoryStore` loses records on restart. A persistent store is required when the data must survive the process. [D19]

A user namespace helps organise data. Application permissions determine who may access that namespace.

### What LangMem contributes

| Function | What it provides |
|---|---|
| `create_manage_memory_tool(...)` | A tool for managing memory records |
| `create_search_memory_tool(...)` | A tool for searching remembered information |
| `create_memory_manager(...)` | Extracts or updates memories, with storage controlled by the caller |
| `create_memory_store_manager(...)` | Coordinates memory extraction with a configured store |
| `create_prompt_optimizer(...)` | Proposes improved instructions using interactions or feedback |

Here is a configuration fragment for memory tools.

```python
from langmem import create_manage_memory_tool, create_search_memory_tool

memory_tools = [
    create_manage_memory_tool(namespace=("sam", "memories")),
    create_search_memory_tool(namespace=("sam", "memories")),
]
```

These tools need an agent/runtime with the corresponding store configured. Creating the tool objects alone does not save a memory. [D10, D20]

### Profiles and collections

| Approach | Representation | Example |
|---|---|---|
| Profile | A compact current record with defined fields | Meeting preference, time zone and response style |
| Collection | Separate records retrieved when relevant | Many facts and previous cases |

Pydantic can define a profile’s fields. A profile needs careful updates to retain its other fields. A collection needs update and retrieval logic to avoid duplicate or conflicting records. [D18]

### Episodic memory and few-shot examples

Few-shot prompting puts a small number of examples in a prompt. An email router might retrieve previous emails paired with the user’s corrected routes, then use those examples while classifying a new email.

Store enough context to understand a case, including the situation, action, result and feedback. A useful case explains what happened and how the user evaluated it. [D21]

### Procedural memory and prompt optimisation

Suppose an assistant confirms meetings too early. The user says, “Ask me before confirming.” An optimizer can use that feedback to propose a revised instruction. The application must save and load the revised instruction for later calls.

In this pattern, behaviour adapts through changed context and prompts. Updating model weights would require a separate training process. Test revised prompts against earlier cases to see whether they improve results. [D22]

### Hot path and background updates

| Timing | How it works | Tradeoff |
|---|---|---|
| Hot path | Update memory within the active interaction | Immediately usable, with extra work before completion |
| Background | Process interactions through separate work | Can reduce response delay, with later availability of updates |

Calling an asynchronous function with `await` still waits for it. Background processing requires the application to arrange work independently of the response path. [D23]

## 9 Evaluation and review

### Evaluate the individual decisions

A fluent final answer can hide a retrieval or routing error. Use a small set of questions with expected evidence and behaviours, then compare versions using the same cases.

| What to check | Useful evidence |
|---|---|
| Retrieval | The required passage appears among selected documents |
| Answer quality | Important claims match the source |
| Citations | Cited records support the claims they accompany |
| Tool selection | The appropriate tool and arguments are chosen |
| Clarification | Missing information produces a useful question |
| Abstention | Unsupported requests produce an explicit information gap |
| Memory | A later thread recalls an updated fact for the correct user |
| Efficiency | Time, model calls and token use recorded consistently |

A reference answer gives a target for comparison. An LLM grader can assist with checking, while a human reviews its criteria and mistakes. Record actual outputs and failures before concluding that a change helped. Evaluation is part of the introductory course. [C1]

### Diagnose a problem by following the data

For a wrong document answer, inspect the retrieved passages and prompt. For the wrong route, inspect the classifier’s input and returned label. For a forgotten preference, check whether it was saved, retrieved under the correct namespace and passed to the decision step.

Callbacks or LangSmith traces can help inspect model calls and intermediate outputs. Debugging becomes easier when each step has a clear input and output.

### Questions to answer in your own words

| Question | Answer to practise |
|---|---|
| What does `prompt \| model \| parser` do? | Formats input, calls the model and converts its response |
| What is `x["question"]`? | The value stored under the question key of dictionary x |
| Why use Pydantic? | Define and validate the shape of data |
| What is a tool call? | A requested operation with a name and arguments |
| What makes RAG useful? | Relevant evidence is supplied at question time |
| Why use LangGraph? | Express steps, decisions, loops and working state |
| What does a node return? | Updates to state fields |
| How do two messages stay in one conversation? | Use the same thread and preserve appropriate state/history |
| How can another conversation recall a preference? | Retrieve the shared user record from a store |
| What does LangMem add? | Utilities for managing memories and improving instructions |

### A practical learning sequence

1. Run the Python dictionary and class examples and predict their outputs.
2. Build the short LCEL explanation chain and inspect each intermediate value.
3. Compare a Pydantic model with an ordinary dictionary.
4. Run the example library tool directly, then inspect a model’s tool request.
5. Search a few documents and inspect the evidence before generating an answer.
6. Run the meeting graph and trigger both routes.
7. Run the two-turn checkpoint example with the same and different thread IDs.
8. Save and update a preference in the store, then explain how an agent would use it.
9. Compare a saved fact, a past example and a revised instruction.

## 10 Syntax reference and sources

### Older course code and newer forms

The courses span several library versions. These are conceptual correspondences. Updating an import can also require adapting the surrounding code. [D13]

| Seen in older lessons | Form to recognise in newer code |
|---|---|
| `from langchain.prompts import ChatPromptTemplate` | `from langchain_core.prompts import ChatPromptTemplate` |
| `from langchain.schema.output_parser import StrOutputParser` | `from langchain_core.output_parsers import StrOutputParser` |
| `langchain.schema.runnable.RunnableMap` | `langchain_core.runnables.RunnableParallel`, with RunnableMap as an alias |
| `retriever.get_relevant_documents(question)` | `retriever.invoke(question)` |
| `model.bind(functions=functions)` | Tool-oriented APIs such as `model.bind_tools(tools)` |
| `convert_pydantic_to_openai_function(...)` | Tool schema handling through current tool/model integrations |
| `LLMChain` or `SequentialChain` | LCEL composition for simple sequences, or legacy classes in `langchain-classic` |
| `ConversationBufferMemory` | Recognise the history-buffer idea, then use state/checkpoint patterns for graph conversations |
| `MemorySaver` | Recognise the in-process checkpointer, called `InMemorySaver` in these examples |
| `langgraph.prebuilt.create_react_agent` | `langchain.agents.create_agent` in newer LangChain code |

### Syntax worth recognising

| Syntax | Meaning |
|---|---|
| `ChatPromptTemplate.from_template(...)` | Build a prompt with placeholders |
| `ChatPromptTemplate.from_messages(...)` | Build a chat prompt with message roles |
| `StrOutputParser()` | Convert a model’s text output to a string |
| `RunnableParallel({...})` | Prepare multiple named outputs from the same input |
| `RunnableLambda(function)` | Wrap a Python function as a runnable |
| `RunnablePassthrough()` | Pass input onward |
| `.with_structured_output(Schema)` | Request output matching a schema |
| `@tool` and `.bind_tools([...])` | Describe tools and make them available to a model |
| `StateGraph(State)` | Start a graph using a state schema |
| `.add_node(name, function)` | Register a workflow step |
| `.add_edge(source, destination)` | Connect steps |
| `.add_conditional_edges(...)` | Route based on a function’s result |
| `.compile(checkpointer=..., store=...)` | Prepare a graph with state and storage services |
| `Annotated[..., add_messages]` | Specify message-update behaviour |
| `interrupt(...)` and `Command(resume=...)` | Pause for external input and resume |
| `store.put(namespace, key, value)` | Save or overwrite a record |
| `store.get(namespace, key)` | Read a known record |
| `store.search(namespace, ...)` | List or search records |

### Course sources

- [C1 LangChain for LLM Application Development](https://www.deeplearning.ai/courses/langchain/)
- [C2 Functions Tools and Agents with LangChain](https://www.deeplearning.ai/courses/functions-tools-agents-langchain/)
- [C3 LangChain Chat with Your Data](https://www.deeplearning.ai/courses/langchain-chat-with-your-data/)
- [C4 AI Agents in LangGraph](https://www.deeplearning.ai/courses/ai-agents-in-langgraph/)
- [C5 Long Term Agentic Memory with LangGraph](https://www.deeplearning.ai/courses/long-term-agentic-memory-with-langgraph/)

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

Code blocks marked as continuations use earlier variables. Other fragments describe integration points. Python syntax has been checked. Live model, database and provider calls have not been executed for these notes.
