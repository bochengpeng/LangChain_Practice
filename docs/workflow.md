# Workflow diagram

One-page view of the LangGraph workflow. Render with any Mermaid viewer (GitHub renders it directly).

```mermaid
flowchart TD
    U([User turn + thread_id + optional user_id]) --> S[(Checkpointer: MemorySaver<br/>short-term state per thread_id)]
    U -. "if user_id set" .-> ST[(LangGraph Store: JsonFileStore / InMemoryStore<br/>long-term memories per user_id)]
    S --> LM
    ST -. "always read first" .-> LM

    subgraph STATE [AgentState shared by all nodes]
        direction LR
        st["messages · user_memories · user_memory_records · current_question · route<br/>missing_detail · pending_question · retrieved_sources · final_answer"]
    end

    LM["load_memories<br/>loads structured UserPreference records before any decision"]
    LM --> C["classify<br/>LangChain: ChatPromptTemplate + LLM.with_structured_output(Classification)<br/>+ Python guard resolve_clarify_with_memories()"]
    C -- "route = clarify<br/>(missing detail or ambiguous situation)" --> CL["clarify<br/>stores pending_question + missing_detail<br/>asks focused clarifying question"]
    C -- "route = retrieve<br/>(clear + covered)" --> R["retrieve<br/>LangChain: PolicyRetriever (BM25 over P1-P4 chunks, k=4,<br/>source ID in metadata)"]
    C -- "route = abstain<br/>(not in P1-P4)" --> AB["abstain<br/>fixed 'not covered' message"]
    R -- "passages found" --> A["answer<br/>LangChain: ChatPromptTemplate + LLM + StrOutputParser<br/>validates a 'Source: Pn' line"]
    R -- "empty / irrelevant" --> AB
    A -- "NOT_COVERED or no citation" --> AB
    CL --> RM["remember<br/>LangMem: create_memory_store_manager<br/>extracts/updates situational UserPreference if user_id is set"]
    A --> RM
    AB --> RM
    RM -. "save / update" .-> ST
    RM --> E([END: reply + saved state])
```

## Where each piece lives

| Piece | Role | Code |
|---|---|---|
| State (`AgentState`) | Shared information every node can read or update; persisted per thread | `src/graph.py` |
| Node | One step that reads state and returns updates (`load_memories`, `classify`, `clarify`, `retrieve`, `answer`, `abstain`, `remember`) | `src/graph.py` |
| Conditional edge | Chooses the next node from state: `after_classify`, `after_retrieve` | `src/graph.py` |
| Retriever (LangChain) | Finds the policy chunks relevant to the question | `src/retrieval.py` |
| Prompt (LangChain) | Builds the model request from question + passages / policy catalog + remembered preferences | `src/prompts.py` |
| Model (LangChain) | Gemini; classifies (structured output), writes answers, and extracts memories | `src/config.py` |
| Output parser (LangChain) | `with_structured_output(Classification)` for routing, `StrOutputParser` for answers | `src/graph.py` |
| Checkpointer (short-term) | Keeps conversation state by `thread_id` so "On campus." resumes the printing question | `src/graph.py` |
| Store + LangMem (long-term) | `InMemoryStore` + `create_memory_store_manager` saves durable `UserPreference` records per `user_id` across threads | `src/memory.py` |

## Baseline (for comparison)

```mermaid
flowchart LR
    Q([question]) --> R[PolicyRetriever] --> P[prompt] --> M[Gemini] --> O[StrOutputParser] --> A([answer + Source])
```

A fixed chain: always retrieves, always answers, no state between turns.
