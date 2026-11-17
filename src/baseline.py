"""Stage 2: fixed LangChain baseline. Always retrieves and answers; no routing, no memory."""
import re
import sys
from typing import Dict

from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda, RunnablePassthrough

from config import get_llm
from prompts import BASELINE_ANSWER_PROMPT
from retrieval import build_retriever, format_passages


def build_baseline(llm=None, retriever=None):
    """retriever -> prompt -> model -> parser, as one fixed chain."""
    llm = llm or get_llm()
    retriever = retriever or build_retriever()
    return (
        {
            "docs": RunnableLambda(lambda q: retriever.invoke(q)),
            "question": RunnablePassthrough(),
        }
        | RunnablePassthrough.assign(passages=lambda x: format_passages(x["docs"]))
        | RunnablePassthrough.assign(
            answer=BASELINE_ANSWER_PROMPT | llm | StrOutputParser()
        )
    )


def run_baseline(chain, question: str) -> Dict:
    out = chain.invoke(question)
    return {
        "route": "retrieve",  # the baseline has only this path
        "answer": out["answer"].strip(),
        "retrieved_sources": sorted({d.metadata["source"] for d in out["docs"]}),
    }


def cited_sources(answer: str):
    """Policy IDs in the answer's 'Source:' line(s)."""
    ids = set()
    for line in re.findall(r"Sources?:\s*(.*)", answer, flags=re.IGNORECASE):
        ids.update(re.findall(r"P\d+", line))
    return sorted(ids)


if __name__ == "__main__":
    chain = build_baseline()
    question = " ".join(sys.argv[1:]) or "How do I reset my campus password?"
    result = run_baseline(chain, question)
    print(result["answer"])
    print("retrieved:", result["retrieved_sources"])
