"""
Stage 3 - the graph, with mutual indexing (graph link <-> chunk).

    python graph.py                          # size, and the best connected nodes
    python graph.py CANIF_TX_OFFLINE         # everything linked to one node, with its requirements
    python graph.py CANIF_TX_OFFLINE --mermaid   # the same as a Mermaid diagram (paste into GitHub)
"""
import argparse
import csv
import json
import os
from collections import defaultdict

import networkx as nx

from schema import RELATIONS, entities_in


def load(path):
    return [json.loads(x) for x in open(path, encoding="utf-8")] if os.path.exists(path) else []


class KG:
    def __init__(self, chunks="data/chunks.jsonl", triples="data/triples.jsonl", links="data/links.csv"):
        self.chunks = {c["id"]: c for c in load(chunks)}
        self.triples = load(triples)
        if not self.triples:
            raise SystemExit("No graph yet. Run build_chunks.py, then extract.py.")

        # The graph is directed the way an EFFECT travels, so "what happens if" is simply "follow the arrows".
        self.g = nx.MultiDiGraph()
        for t in self.triples:
            a, b = (t["s"], t["o"]) if RELATIONS[t["rel"]][2] == "fwd" else (t["o"], t["s"])
            self.g.add_edge(a, b, triple=t)

        # chunk -> entities is the other half of the mutual index
        self.mentions = defaultdict(set)
        for c in self.chunks.values():
            for e in entities_in(c["text"]):
                self.mentions[e].add(c["id"])
        self.names = set(self.g) | set(self.mentions)

        # requirement -> upstream requirement, from chapter 6 of the spec (no LLM needed)
        self.upstream = defaultdict(set)
        if os.path.exists(links):
            for row in csv.DictReader(open(links, encoding="utf-8-sig")):
                self.upstream[row["sws_id"]].add(row["upstream_id"])

    def _edge_triples(self, a, b):
        return [d["triple"] for d in self.g[a][b].values()]

    # ---------- the operations a question can be turned into ----------
    def path(self, a, b, max_hops=4, limit=3):
        """Chains of effects from a to b (or b to a). Each chain is a list of steps; each step is a list of triples."""
        for x, y in ((a, b), (b, a)):
            if x in self.g and y in self.g and x != y and nx.has_path(self.g, x, y):
                simple = nx.all_simple_paths(nx.DiGraph(self.g), x, y, cutoff=max_hops)
                return [[self._edge_triples(u, v) for u, v in zip(p, p[1:])] for p in sorted(simple, key=len)[:limit]]
        return []

    def effects(self, a, hops=2):
        """What does a cause? Every triple reachable by following the arrows."""
        return self._walk(a, hops, self.g.out_edges)

    def causes(self, a, hops=2):
        """What can cause a? The same walk, backwards."""
        return self._walk(a, hops, self.g.in_edges)

    def _walk(self, start, hops, edges):
        found, frontier, seen = [], {start}, {start}
        for _ in range(hops):
            following = set()
            for n in sorted(frontier):
                if n not in self.g:
                    continue
                for u, v, d in edges(n, data=True):
                    if d["triple"] not in found:
                        found.append(d["triple"])
                    following.add(v if u == n else u)
            frontier = following - seen
            seen |= following
        return found

    def impact(self, a):
        """If a changes: the requirements that mention it or link to it, and the SRS requirements behind them."""
        ids = {self.chunks[c]["req_id"] for c in self.mentions[a]}
        ids |= {self.chunks[t["chunk"]]["req_id"] for t in self.triples if a in (t["s"], t["o"])}
        return {i: sorted(self.upstream[i]) for i in sorted(filter(None, ids))}


def show(t):
    cond = f"  ({t['condition']})" if t["condition"] else ""
    return f"{t['s']} --{t['rel']}--> {t['o']}{cond}  [{t['chunk']}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("node", nargs="?")
    ap.add_argument("--mermaid", action="store_true")
    args = ap.parse_args()
    kg = KG()
    if not args.node:
        print(f"{len(kg.chunks)} chunks, {len(kg.g)} nodes, {len(kg.triples)} triples. Best connected:")
        for n, d in sorted(kg.g.degree, key=lambda x: -x[1])[:10]:
            print(f"  {d:3} {n}")
        return
    if args.node not in kg.names:
        raise SystemExit(f"{args.node!r} is not in the graph.")
    near = [t for t in kg.triples if args.node in (t["s"], t["o"])]
    if args.mermaid:
        ids = {n: f"n{i}" for i, n in enumerate(sorted({x for t in near for x in (t["s"], t["o"])}))}
        print("graph LR")
        for t in near:
            print(f'  {ids[t["s"]]}["{t["s"]}"] -->|{t["rel"]}| {ids[t["o"]]}["{t["o"]}"]')
        return
    print("\n".join(show(t) for t in near) or "no links, only mentions")
    print("mentioned in:", ", ".join(sorted(kg.mentions[args.node])))


if __name__ == "__main__":
    main()
