"""
Stage 5 - ask a question.

    python ask.py "Why does CanIf_Transmit fail after a bus-off?"
    python ask.py --no-llm "..."      # only the reasoning path and evidence, works without Ollama
    python ask.py --bm25 "..."        # light search, no embedding models needed

The graph is used when the question names functions or modes it knows. Otherwise this is plain RAG.
The answer uses the same safety net as the RAG project: every claim needs a word-for-word quote from
the requirement it cites. Claims that fail are removed; if none are left, the answer is "I don't know".
"""
import argparse
import re

import llm
from graph import show
from normalize import clean
from schema import NAME_RE, OBJECTS, RELATIONS
from solve import Solver

MAX_CHUNKS = 8
SYSTEM = """You answer questions about the AUTOSAR CanIf specification using ONLY the numbered excerpts.
LINKS shows how the excerpts connect: use it to order your explanation from cause to effect.
- Split the answer into short claims, one per step of the chain.
- "citation" is the number of the excerpt that states the claim.
- "quote" is copied WORD FOR WORD from that excerpt.
- Keep the conditions (if, when, except).
- If the excerpts don't answer the question, set "supported" to false and return no claims."""
SCHEMA = {"type": "object", "required": ["supported", "claims"], "properties": {
    "supported": {"type": "boolean"},
    "claims": {"type": "array", "items": {"type": "object", "required": ["text", "citation", "quote"], "properties": {
        "text": {"type": "string"}, "citation": {"type": "integer"}, "quote": {"type": "string"}}}}}}


def find_quote(quote, text):
    """The passage of `text` with the same words as `quote`, copied from `text`, or None.
    Models change capitals and punctuation, so words are compared, but what gets printed is always the source."""
    q = [w.lower() for w in re.findall(r"\w+", clean(quote))]
    found = list(re.finditer(r"\w+", text))
    have = [m.group().lower() for m in found]
    for i in range(len(have) - len(q) + 1) if len(q) >= 4 else ():
        if have[i:i + len(q)] == q:
            return text[found[i].start():found[i + len(q) - 1].end()]
    return None


def excerpt(text, names, room=80, longest=400):
    """The part of a requirement that mentions `names`, cut at a sentence or word. Always an exact copy."""
    spots = []
    for name in names:
        if name in OBJECTS:
            spots.append([m.span() for m in re.finditer(OBJECTS[name], text, re.I)])
        else:
            spots.append([m.span() for m in NAME_RE.finditer(text) if m.group() == name])
    spots = [s for s in spots if s]
    if not spots:
        return text   # the name comes from the section title; the whole requirement is the evidence
    # the closest mentions of both names
    start, end = min(((min(a[0], b[0]), max(a[1], b[1])) for a in spots[0] for b in spots[-1]), key=lambda x: x[1] - x[0])
    left = max((m.end() for m in re.finditer(r"[.;•]\s+", text) if m.end() <= start), default=0)
    right = next((m.start() + 1 for m in re.finditer(r"[.;](?=\s|$)", text) if m.start() >= end), len(text))
    if right - left > longest:
        # a table or list without sentences: keep whole words around the two names
        left = max(left, text.rfind(" ", 0, max(start - room, 0)) + 1)
        cut = text.find(" ", end + room)
        right = min(right, cut if cut != -1 else len(text))
    return text[left:right].strip()


def verify(reply, chunks):
    """Keep only claims whose quote really is in the chunk they cite. Every printed quote goes through here."""
    good, dropped = [], []
    for c in reply.get("claims", []) if reply.get("supported") else []:
        n = c.get("citation")
        ok = isinstance(n, int) and 1 <= n <= len(chunks)
        quote = find_quote(c.get("quote", ""), chunks[n - 1]["text"]) if ok else None
        if quote:
            good.append({**c, "quote": quote, "source": chunks[n - 1]["id"]})
        else:
            dropped.append(c)
    return good, dropped


def shortest_chains(chains):
    """One chain per pair of end points: the shortest. Longer ones say the same with detours."""
    best = {}
    for c in chains:
        ends = tuple(t["s"] if (RELATIONS[t["rel"]][2] == "fwd") == first else t["o"]
                     for t, first in ((c[0][0], True), (c[-1][0], False)))
        if ends not in best or len(c) < len(best[ends]):
            best[ends] = c
    return list(best.values())


def answer(solver, result):
    kg = solver.kg
    # Only the graph's own plan is trusted this far; a path the LLM guessed is ordinary evidence.
    steps = [] if result.guessed else [step for c in shortest_chains(result.chains) for step in c]
    if steps:
        # The chain IS the explanation. Give the LLM just these excerpts: with more, a small model
        # answers from whichever one looks most like the question and skips the rest of the chain.
        triples = [step[0] for step in steps]
        ids = [t["chunk"] for t in triples]
    else:
        # requirements first, then two explanations from the spec as background
        triples = result.triples
        ids = result.chunk_ids[:MAX_CHUNKS] + solver.text.search(result.question, 2, kind="prose")
    chunks = [kg.chunks[i] for i in dict.fromkeys(ids)]
    context = "\n\n".join(f"[{i}] {c['id']}\n{c['text']}" for i, c in enumerate(chunks, 1))
    links = "\n".join(show(t) for t in triples) or "none"
    reply = llm.ask_json(SYSTEM, f"LINKS\n{links}\n\nEXCERPTS\n{context}\n\nQuestion: {result.question}", SCHEMA)
    good, dropped = verify(reply, chunks)
    if steps:
        # Every step must appear in the answer. One the LLM left out is filled in from the graph.
        order = [c["id"] for c in chunks]
        for t in triples:
            if not any(c["source"] == t["chunk"] for c in good):
                cond = f" ({t['condition']})" if t["condition"] else ""
                step = {"text": f"{t['s']} {t['rel'].replace('_', ' ')} {t['o']}{cond} (step taken from the graph)",
                        "citation": order.index(t["chunk"]) + 1,
                        "quote": t["quote"] or excerpt(kg.chunks[t["chunk"]]["text"], [t["s"], t["o"]])}
                # same check as for the LLM's claims, no exceptions
                good += verify({"supported": True, "claims": [step]}, chunks)[0]
        good.sort(key=lambda c: order.index(c["source"]))
    return good, dropped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--bm25", action="store_true", help="keyword search only, without the embedding and reranking models")
    ap.add_argument("--llm-plan", action="store_true", help="let the LLM guess graph steps when keywords find none")
    ap.add_argument("-k", type=int, default=5)
    args = ap.parse_args()

    solver = Solver(hybrid=not args.bm25)
    r = solver.solve(args.question, args.k, use_llm=args.llm_plan)
    print("Nodes: ", ", ".join(r.nodes) or "none found")
    print("Plan:  ", "; ".join(f"{s['op']}({s['from']}{', ' + s['to'] if s['op'] == 'path' else ''})" for s in r.steps) or "text search")
    if r.fallback:
        print("Graph:  nothing found, using text search only (plain RAG)")
    for i, chain in enumerate(r.chains, 1):
        print(f"\nPath {i}")
        for step in chain:
            print("  " + "\n  or ".join(show(t) for t in step))
    if r.triples and not r.chains:
        print("\nLinks\n  " + "\n  ".join(show(t) for t in r.triples))
    if r.impact:
        print("\nAffected requirements")
        for req, up in r.impact.items():
            print(f"  {req} <- {', '.join(up) or 'no upstream link in chapter 6'}")

    if args.no_llm:
        print("\nEvidence")
        for i in r.chunk_ids[:MAX_CHUNKS]:
            c = solver.kg.chunks[i]
            print(f"  [{i}] p.{c['page']}: {c['text'][:220]}")
        return
    good, dropped = answer(solver, r)
    print("\nAnswer")
    for c in good:
        print(f"- {c['text']} [{c['source']}]\n    \"{c['quote']}\"")
    if not good:
        print("I don't know - the evidence doesn't answer this.")
    if dropped:
        print(f"({len(dropped)} claim(s) removed: quote not found in the cited requirement)")


if __name__ == "__main__":
    main()
