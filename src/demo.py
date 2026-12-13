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

from graph import ask, build_graph
from retrieval import build_retriever

DEMOS = {
    "demo_clarify_then_answer": ["How do I print?", "On campus.", "Standard A4."],
    "demo_abstain": ["Can you book a train ticket?"],
}


def load_demo_llm(use_fake: bool):
    if use_fake:
        from fakes import FakeLLM
        return FakeLLM()
    from config import get_llm
    return get_llm()


def run_demo_conversation(graph, name: str, turns) -> str:
    thread = f"{name}-{uuid.uuid4().hex[:6]}"
    lines = [f"# {name} (thread {thread})"]
    for text in turns:
        out = ask(graph, text, thread)
        lines += [
            f"Student: {text}",
            f"[route={out['route']} sources={out['retrieved_sources']}]",
            f"Assistant: {out['answer']}",
        ]
    return "\n".join(lines)


def run_langmem_demo(graph) -> str:
    """Demonstrate situational LangMem cross-thread preference recall and per-user isolation."""
    suffix = uuid.uuid4().hex[:6]
    steps = [
        (
            "alice",
            f"alice-thread-1-{suffix}",
            "For standard assignments I usually print A4 from home, and for posters I always use the Media Lab. How do I print my assignment?",
        ),
        ("alice", f"alice-thread-2-{suffix}", "How do I print my assignment?"),
        ("alice", f"alice-thread-3-{suffix}", "How do I print a poster?"),
        ("alice", f"alice-thread-4-{suffix}", "How do I print?"),
        ("bob", f"bob-thread-1-{suffix}", "How do I print?"),
    ]
    lines = ["# demo_langmem_cross_thread"]
    for user_id, thread, text in steps:
        out = ask(graph, text, thread, user_id=user_id)
        lines += [
            f"--- user={user_id} thread={thread} ---",
            f"Student: {text}",
            f"[route={out['route']} sources={out['retrieved_sources']} memories={out['user_memories']}]",
            f"Assistant: {out['answer']}",
        ]
    return "\n".join(lines)


def main():
    use_fake = "--fake" in sys.argv
    llm = load_demo_llm(use_fake)
    graph = build_graph(llm=llm, retriever=build_retriever())
    out_dir = ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    for name, turns in DEMOS.items():
        transcript = run_demo_conversation(graph, name, turns)
        print(transcript + "\n")
        if not use_fake:
            (out_dir / f"{name}.txt").write_text(transcript + "\n", encoding="utf-8")

    langmem_transcript = run_langmem_demo(graph)
    print(langmem_transcript + "\n")
    if not use_fake:
        (out_dir / "demo_langmem_cross_thread.txt").write_text(langmem_transcript + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
