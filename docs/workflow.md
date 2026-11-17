# Workflow diagram

One-page view of the LangGraph workflow. Render with any Mermaid viewer (GitHub renders it directly).

```mermaid
flowchart TD
    U([User turn + thread_id]) --> S[(Checkpointer: MemorySaver<br/>state saved per thread_id)]
    S --> C

    subgraph STATE [AgentState shared by all nodes]
        direction LR
        st["messages · current_question · route · missing_detail<br/>pending_question · retrieved_sources · final_answer"]
    end

    C["classify<br/>LangChain: ChatPromptTemplate + LLM.with_structured_output(Classification)<br/>merges the reply with pending_question"]
    C -- "route = clarify<br/>(missing required detail)" --> CL["clarify<br/>stores pending_question + missing_detail<br/>asks one question"]
    C -- "route = retrieve<br/>(clear + covered)" --> R["retrieve<br/>LangChain: PolicyRetriever (BM25 over P1-P4 chunks,<br/>source ID in metadata)"]
    C -- "route = abstain<br/>(not in P1-P4)" --> AB["abstain<br/>fixed 'not covered' message"]
    R -- "passages found" --> A["answer<br/>LangChain: ChatPromptTemplate + LLM + StrOutputParser<br/>validates a 'Source: Pn' line"]
    R -- "empty / irrelevant" --> AB
    A -- "NOT_COVERED or no citation" --> AB
    CL --> E([END: reply + saved state])
    A --> E
    AB --> E
```

## Where each piece lives

| Piece | Role | Code |
|---|---|---|
| State (`AgentState`) | Shared information every node can read or update; persisted per thread | `src/graph.py` |
| Node | One step that reads state and returns updates (classify, clarify, retrieve, answer, abstain) | `src/graph.py` |
| Conditional edge | Chooses the next node from state: `after_classify`, `after_retrieve` | `src/graph.py` |
| Retriever (LangChain) | Finds the policy chunks relevant to the question | `src/retrieval.py` |
| Prompt (LangChain) | Builds the model request from question + passages / policy catalog | `src/prompts.py` |
| Model (LangChain) | Gemini; classifies (structured output) and writes the answer | `src/config.py` |
| Output parser (LangChain) | `with_structured_output(Classification)` for routing, `StrOutputParser` for answers | `src/graph.py` |
| Checkpointer | Keeps state by `thread_id` so "On campus." resumes the printing question | `src/graph.py` |

## Baseline (for comparison)

```mermaid
flowchart LR
    Q([question]) --> R[PolicyRetriever] --> P[prompt] --> M[Gemini] --> O[StrOutputParser] --> A([answer + Source])
```

A fixed chain: always retrieves, always answers, no state between turns.
