"""Stage 2: fixed LangChain baseline. Always retrieves and answers; no routing, no memory."""
from functools import partial
import re
import sys
from typing import Dict

from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda

from config import get_fallback_llms, get_llm
from prompts import BASELINE_ANSWER_PROMPT
from retrieval import build_retriever, format_passages


def baseline_step(question: str, retriever, answer_chain) -> Dict:
    docs = retriever.invoke(question)
    answer = answer_chain.invoke({"passages": format_passages(docs), "question": question})
    return {"docs": docs, "answer": answer}


def build_baseline(llm=None, retriever=None, fallback_llms=None):
    """Fixed pipeline: retrieve -> prompt -> model -> parse. Takes a question string."""
    if llm is None:
        llm = get_llm()
        if fallback_llms is None:
            fallback_llms = get_fallback_llms()
    else:
        fallback_llms = fallback_llms or []
    retriever = retriever or build_retriever()
    answer_chain = BASELINE_ANSWER_PROMPT | llm | StrOutputParser()
    if fallback_llms:
        answer_chain = answer_chain.with_fallbacks(
            [BASELINE_ANSWER_PROMPT | fb | StrOutputParser() for fb in fallback_llms]
        )
    return RunnableLambda(partial(baseline_step, retriever=retriever, answer_chain=answer_chain))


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


def run_cli() -> None:
    chain = build_baseline()
    question = " ".join(sys.argv[1:]) or "How do I reset my campus password?"
    result = run_baseline(chain, question)
    print(result["answer"])
    print("retrieved:", result["retrieved_sources"])


if __name__ == "__main__":
    run_cli()
