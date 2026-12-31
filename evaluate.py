"""
Stage 6 - does the graph help? Every method searches the same chunks.

    python evaluate.py               # BM25 against KAG
    python evaluate.py --hybrid      # also RAG (hybrid search + reranking), alone and combined with KAG
    python evaluate.py --llm-plan    # let the LLM guess graph steps when keywords find none
    python evaluate.py --hybrid --save results/benchmark.json    # scores plus the exact setup behind them

A question counts only if ALL requirements needed to explain the answer are in the first k results.
Questions whose requirements are missing from your chunks are skipped and counted.
"""
import argparse
import json
import os

import repro
from graph import load
from solve import Solver

SETS = {
    # tuning questions: the code was changed after looking at these
    "multi-hop": "data/testset_multihop.jsonl", "single-hop": "data/testset_single.jsonl",
    "new multi-hop": "data/testset_new_multihop.jsonl", "new single-hop": "data/testset_new_single.jsonl",
    # validation questions: not used to change the search code, but the default setup was chosen after seeing
    # their scores. So they are NOT an untouched test set. There is none yet.
    "validation multi": "data/testset_validation_multihop.jsonl", "validation single": "data/testset_validation_single.jsonl",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm-plan", action="store_true")
    ap.add_argument("--hybrid", action="store_true")
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--save", metavar="FILE", help="write the scores and the versions that produced them")
    args = ap.parse_args()

    solver = Solver()
    use_llm = args.llm_plan
    methods = {"BM25": lambda q: solver.text.search(q, args.k),
               "KAG": lambda q: solver.solve(q, args.k, use_llm).chunk_ids}
    if args.hybrid:
        both = Solver(solver.kg, hybrid=True)
        both.plans = solver.plans   # same plans, so only the search differs
        methods = {"BM25": methods["BM25"], "RAG": lambda q: both.text.search(q, args.k),
                   "KAG": methods["KAG"], "KAG+RAG": lambda q: both.solve(q, args.k, use_llm).chunk_ids}
    req_of = {i: c["req_id"] for i, c in solver.kg.chunks.items()}
    have = set(req_of.values())

    summary = []
    for name, path in SETS.items():
        rows, skipped, score = load(path), 0, dict.fromkeys(methods, 0)
        print(f"\n{name}\n  " + "".join(f"{m:9}" for m in methods))
        for row in rows:
            # single-hop rows list acceptable IDs: any one of them is enough
            options = [set(o) for o in row.get("any_of", [[i] for i in row.get("ids", [])])]
            options = [o for o in options if o <= have]
            if not options:
                skipped += 1
                continue
            line = "  "
            for m, search in methods.items():
                got = {req_of[i] for i in search(row["q"])[:args.k]}
                ok = any(o <= got for o in options)
                score[m] += ok
                line += f"{'ok' if ok else 'MISS':9}"
            print(line + row["q"])
        summary.append((name, len(rows) - skipped, skipped, score))

    print(f"\nSummary: all needed requirements in top {args.k}")
    for name, n, skipped, score in summary:
        print(f"  {name:18}" + "   ".join(f"{m} {s}/{n}" for m, s in score.items()) + f"   ({skipped} skipped)")

    setup, lock = repro.current(), repro.locked()
    changed = repro.differences(setup, lock)
    if changed:
        print("\nWarning: this setup differs from repro.lock.json, so scores may differ from the README:")
        print("  " + "\n  ".join(changed))
    elif not lock:
        print("\nNote: versions are not locked yet (python repro.py --lock).")
    if args.save:
        os.makedirs(os.path.dirname(args.save) or ".", exist_ok=True)
        with open(args.save, "w", encoding="utf-8", newline="\n") as f:
            json.dump({"k": args.k, "llm_plan": use_llm, "setup": setup, "scores": [
                {"set": name, "questions": n, "skipped": skipped, **score} for name, n, skipped, score in summary]}, f, indent=2)
        print(f"Saved to {args.save}")


if __name__ == "__main__":
    main()
