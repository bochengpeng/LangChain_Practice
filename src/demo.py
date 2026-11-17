"""Two demonstrations for the evidence pack. Writes transcripts to results/demo_*.txt.

    python src/demo.py          # real model
    python src/demo.py --fake   # offline plumbing check
"""
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from graph import ask, build_graph  # noqa: E402
from retrieval import build_retriever  # noqa: E402

DEMOS = {
    "demo_clarify_then_answer": ["How do I print?", "On campus."],
    "demo_abstain": ["Can you book a train ticket?"],
}


def main():
    if "--fake" in sys.argv:
        from fakes import FakeLLM
        llm = FakeLLM()
    else:
        from config import get_llm
        llm = get_llm()
    graph = build_graph(llm=llm, retriever=build_retriever())
    out_dir = ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    for name, turns in DEMOS.items():
        thread = f"{name}-{uuid.uuid4().hex[:6]}"
        lines = [f"# {name} (thread {thread})"]
        for text in turns:
            out = ask(graph, text, thread)
            lines += [
                f"Student: {text}",
                f"  [route={out['route']} sources={out['retrieved_sources']}]",
                f"Assistant: {out['answer']}",
            ]
        transcript = "\n".join(lines)
        print(transcript + "\n")
        if "--fake" not in sys.argv:
            (out_dir / f"{name}.txt").write_text(transcript + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
