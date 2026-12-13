"""Run all 16 cases against the baseline and the graph and write the comparison.

Usage (from the repo root):
    python tests/run_cases.py --label v1            # real Gemini model (needs GOOGLE_API_KEY)
    python tests/run_cases.py --label v2 --delay 4  # after a change; --delay spaces out API calls
    python tests/run_cases.py --fake                # offline plumbing check with a fake LLM (not a result)
"""
import argparse
import csv
from functools import partial
import json
import re
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from baseline import build_baseline, cited_sources, run_baseline  # noqa: E402
from graph import ask, build_graph  # noqa: E402
from retrieval import build_retriever  # noqa: E402

RESULTS = ROOT / "results"
ABSTAIN_RE = re.compile(
    r"(not|n't)\s+(cover|contain|provide|mention|include|specif|have)|cannot (answer|find)|no information"
    r"|not covered|outside",
    re.IGNORECASE,
)


def observed_route(answer: str) -> str:
    """The baseline has no router, so its behaviour is read from the answer text."""
    if cited_sources(answer):
        return "retrieve"
    if ABSTAIN_RE.search(answer):
        return "abstain"
    if answer.rstrip().endswith("?"):
        return "clarify"
    return "retrieve"


def facts_present(answer: str, key_facts) -> bool:
    low = answer.lower()
    return all(any(alt.lower() in low for alt in group) for group in key_facts)


def run_baseline_turn(chain, question: str, _thread_id: str) -> dict:
    return run_baseline(chain, question)


def evaluate_case(name: str, runner, case: dict, delay: float) -> dict:
    thread = f"{name}-{case['id']}-{uuid.uuid4().hex[:6]}"
    # Setup turns are only replayed through the graph; the baseline is stateless by design.
    if name == "graph":
        for turn in case["setup"]:
            runner(turn, thread)
            time.sleep(delay)
    out = runner(case["input"], thread)
    time.sleep(delay)

    answer = out["answer"]
    cited = cited_sources(answer)
    route = out["route"] if name == "graph" else observed_route(answer)
    answered = route == "retrieve"
    expected_retrieve = case["expected_route"] == "retrieve"
    supported = answered and expected_retrieve and bool(cited) and set(cited) <= set(case["expected_sources"])
    correct = expected_retrieve and route == "retrieve" and facts_present(answer, case["key_facts"]) and supported

    answer_correct = correct if expected_retrieve else None
    source_supported = supported if answered else None
    followup_ok = (route == case["expected_route"] and correct) if case.get("followup") else None

    print(f"  {name:8} {case['id']:4} expected={case['expected_route']:9} actual={route:9} cited={cited}")
    return {
        "case": case["id"],
        "system": name,
        "input": case["input"],
        "setup": " | ".join(case["setup"]),
        "expected_route": case["expected_route"],
        "actual_route": route,
        "route_ok": route == case["expected_route"],
        "expected_sources": ",".join(case["expected_sources"]),
        "retrieved_sources": ",".join(out["retrieved_sources"]),
        "cited_sources": ",".join(cited),
        "answered": answered,
        "answer_correct": answer_correct,
        "source_supported": source_supported,
        "unjustified": answered and not supported,
        "followup": bool(case.get("followup")),
        "followup_ok": followup_ok,
        "answer": answer.replace("\n", " "),
    }


def run_system(name, runner, cases, delay):
    return [evaluate_case(name, runner, case, delay) for case in cases]


def frac(num, den):
    return f"{num}/{den}"


def summarise(rows):
    n = len(rows)
    answerable = [r for r in rows if r["answer_correct"] is not None]
    answered = [r for r in rows if r["answered"]]
    followups = [r for r in rows if r["followup"]]
    return {
        "Route accuracy": frac(sum(r["route_ok"] for r in rows), n),
        "Answer correctness": frac(sum(r["answer_correct"] for r in answerable), len(answerable)),
        "Source support": frac(sum(bool(r["source_supported"]) for r in answered), len(answered)),
        "Unjustified answers": str(sum(r["unjustified"] for r in rows)),
        "Follow-up success": frac(sum(r["followup_ok"] for r in followups), len(followups)),
    }


def isolation_check(graph):
    """Thread B must not inherit thread A's unresolved printing question."""
    a, b = f"iso-A-{uuid.uuid4().hex[:6]}", f"iso-B-{uuid.uuid4().hex[:6]}"
    first = ask(graph, "How do I print?", a)
    other = ask(graph, "On campus.", b)
    leaked = "print" in other["current_question"].lower() or "P2" in other["retrieved_sources"]
    return {"thread_a_route": first["route"], "thread_b_route": other["route"],
            "thread_b_answer": other["answer"], "isolated": not leaked}


def situational_langmem_check(graph, delay: float = 0.0):
    """Verify situational LangMem recall across threads and isolation from other users."""
    suffix = uuid.uuid4().hex[:6]
    alice = f"eval-alice-{suffix}"
    bob = f"eval-bob-{suffix}"

    ask(
        graph,
        "For standard assignments I usually print A4 from home, and for posters I always use the Media Lab. "
        "How do I print my assignment?",
        f"mem-a1-{suffix}",
        user_id=alice,
    )
    time.sleep(delay)
    recalled_assignment = ask(graph, "How do I print my assignment?", f"mem-a2-{suffix}", user_id=alice)
    time.sleep(delay)
    ambiguous_alice = ask(graph, "How do I print?", f"mem-a3-{suffix}", user_id=alice)
    time.sleep(delay)
    isolated_bob = ask(graph, "How do I print my assignment?", f"mem-b1-{suffix}", user_id=bob)
    time.sleep(delay)

    return {
        "assignment_recalled": recalled_assignment["route"] == "retrieve" and "P2" in recalled_assignment["retrieved_sources"],
        "ambiguous_still_clarifies": ambiguous_alice["route"] == "clarify",
        "other_user_isolated": isolated_bob["route"] == "clarify" and not isolated_bob["user_memories"],
    }


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", default="run")
    parser.add_argument("--delay", type=float, default=0.0, help="seconds to sleep after each model turn")
    parser.add_argument("--fake", action="store_true", help="offline fake LLM (plumbing check only)")
    parser.add_argument("--systems", default="baseline,graph")
    return parser.parse_args()


def load_llm(use_fake: bool):
    if use_fake:
        from fakes import FakeLLM
        return FakeLLM()
    from config import get_llm
    return get_llm()


def write_results(label: str, all_rows: list, summaries: dict, isolation, langmem_check=None) -> None:
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / f"comparison_{label}.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)
    (RESULTS / f"summary_{label}.json").write_text(
        json.dumps({"summary": summaries, "isolation": isolation, "langmem": langmem_check}, indent=2),
        encoding="utf-8",
    )


def print_summary_table(summaries: dict) -> None:
    print("\n| Measure | " + " | ".join(summaries) + " |")
    print("|---|" + "---|" * len(summaries))
    for measure in next(iter(summaries.values())):
        print(f"| {measure} | " + " | ".join(s[measure] for s in summaries.values()) + " |")


def main():
    args = parse_args()
    cases = json.loads((ROOT / "tests" / "cases.json").read_text(encoding="utf-8"))
    retriever = build_retriever()
    llm = load_llm(args.fake)
    label = f"fake-{args.label}" if args.fake else args.label

    all_rows, summaries = [], {}
    if "baseline" in args.systems:
        chain = build_baseline(llm=llm, retriever=retriever)
        print("Baseline:")
        rows = run_system("baseline", partial(run_baseline_turn, chain), cases, args.delay)
        all_rows += rows
        summaries["baseline"] = summarise(rows)

    isolation = None
    langmem_check = None
    if "graph" in args.systems:
        graph = build_graph(llm=llm, retriever=retriever)
        print("Graph:")
        rows = run_system("graph", partial(ask, graph), cases, args.delay)
        all_rows += rows
        summaries["graph"] = summarise(rows)
        isolation = isolation_check(graph)
        langmem_check = situational_langmem_check(graph, delay=args.delay)
        print("Thread isolation:", isolation)
        print("Situational LangMem:", langmem_check)

    write_results(label, all_rows, summaries, isolation, langmem_check)
    print_summary_table(summaries)


if __name__ == "__main__":
    main()
