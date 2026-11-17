"""Run all 16 cases against the baseline and the graph and write the comparison.

Usage (from the repo root):
    python tests/run_cases.py --label v1            # real Gemini model (needs GOOGLE_API_KEY)
    python tests/run_cases.py --label v2 --delay 4  # after a change; --delay spaces out API calls
    python tests/run_cases.py --fake                # offline plumbing check with a fake LLM (not a result)
"""
import argparse
import csv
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


def run_system(name, runner, cases, delay):
    rows = []
    for case in cases:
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
        rows.append(
            {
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
                "answer_correct": correct if expected_retrieve else None,
                "source_supported": supported if answered else None,
                "unjustified": answered and not supported,
                "followup": bool(case.get("followup")),
                "followup_ok": (route == case["expected_route"] and correct) if case.get("followup") else None,
                "answer": answer.replace("\n", " "),
            }
        )
        print(f"  {name:8} {case['id']:4} expected={case['expected_route']:9} actual={route:9} cited={cited}")
    return rows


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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", default="run")
    parser.add_argument("--delay", type=float, default=0.0, help="seconds to sleep after each model turn")
    parser.add_argument("--fake", action="store_true", help="offline fake LLM (plumbing check only)")
    parser.add_argument("--systems", default="baseline,graph")
    args = parser.parse_args()

    cases = json.loads((ROOT / "tests" / "cases.json").read_text(encoding="utf-8"))
    retriever = build_retriever()
    if args.fake:
        from fakes import FakeLLM
        llm = FakeLLM()
        args.label = f"fake-{args.label}"
    else:
        from config import get_llm
        llm = get_llm()

    all_rows, summaries = [], {}
    if "baseline" in args.systems:
        chain = build_baseline(llm=llm, retriever=retriever)
        print("Baseline:")
        rows = run_system("baseline", lambda q, t: run_baseline(chain, q), cases, args.delay)
        all_rows += rows
        summaries["baseline"] = summarise(rows)
    isolation = None
    if "graph" in args.systems:
        graph = build_graph(llm=llm, retriever=retriever)
        print("Graph:")
        rows = run_system("graph", lambda q, t: ask(graph, q, t), cases, args.delay)
        all_rows += rows
        summaries["graph"] = summarise(rows)
        isolation = isolation_check(graph)
        print("Thread isolation:", isolation)

    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / f"comparison_{args.label}.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)
    (RESULTS / f"summary_{args.label}.json").write_text(
        json.dumps({"summary": summaries, "isolation": isolation}, indent=2), encoding="utf-8"
    )

    print("\n| Measure | " + " | ".join(summaries) + " |")
    print("|---|" + "---|" * len(summaries))
    for measure in next(iter(summaries.values())):
        print(f"| {measure} | " + " | ".join(s[measure] for s in summaries.values()) + " |")


if __name__ == "__main__":
    main()
