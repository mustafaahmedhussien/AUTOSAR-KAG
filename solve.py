"""
Stage 4 - turn a question into steps, run them on the graph, collect the evidence.

  1. link   find graph nodes named in the question ("bus-off" -> CanIf_ControllerBusOff)
  2. plan   choose steps: path / effects / causes / impact. This is KAG's "logical form".
            Keywords only by default. use_llm=True lets the LLM guess when they find nothing (scored lower).
  3. run    plain graph code executes the steps. The LLM never invents a link.
  4. rank   complete chains first; otherwise merge graph and text results. Nothing found -> plain RAG
"""
import re
from dataclasses import dataclass, field

import llm
from graph import KG
from schema import ALIASES, entities_in, node_type
from textsearch import TextSearch

OPS = {
    "path": "how does A affect B / why does B happen after A (needs from and to)",
    "effects": "what happens when A, what does A do or call (needs from)",
    "causes": "what can lead to A, what sets or blocks A (needs from)",
    "impact": "which requirements or SRS requirements are affected if A changes (needs from)",
}
PLAN_SYSTEM = """Turn a question about an AUTOSAR spec into 1-3 graph steps. Do not answer it.
Operations:
{}
Use only names from NODES. If the question can't be answered by following links, return no steps.""".format(
    "\n".join(f"- {k}: {v}" for k, v in OPS.items()))


@dataclass
class Result:
    question: str
    nodes: list = field(default_factory=list)
    steps: list = field(default_factory=list)
    chains: list = field(default_factory=list)     # reasoning paths, for printing
    triples: list = field(default_factory=list)
    impact: dict = field(default_factory=dict)
    chunk_ids: list = field(default_factory=list)  # the evidence, best first
    guessed: bool = False                          # True = the LLM chose the steps
    fallback: bool = False                         # True = the graph had nothing, this is plain RAG


class Solver:
    def __init__(self, kg=None, hybrid=False):
        self.kg = kg or KG()
        self.plans = {}   # LLM plans already made, so comparing two solvers asks only once
        if hybrid:
            from hybridsearch import HybridSearch
            self.text = HybridSearch(self.kg.chunks)
        else:
            self.text = TextSearch(self.kg.chunks)

    # ---------- 1. link ----------
    def link(self, question):
        found = [n for n in entities_in(question) if n in self.kg.names]   # exact names always win
        for pattern, node in ALIASES.items():
            if re.search(pattern, question, re.I) and node in self.kg.names:
                found.append(node)
        # "set the baud rate" ~ CanIf_SetBaudrate: every word of the name must be in the question
        squashed = re.sub(r"[^a-z]", "", question.lower())
        spoken = set(re.findall(r"[a-z]+", question.lower()))
        for n in sorted(self.kg.names):
            parts = [p.lower() for p in re.findall(r"[A-Z][a-z]+", n.split("_", 1)[-1])]
            if n.startswith("CanIf_") and len(parts) >= 2 and all(p in spoken or (len(p) > 5 and p in squashed) for p in parts):
                found.append(n)
        return list(dict.fromkeys(found))

    # ---------- 2. plan ----------
    def llm_plan(self, question, nodes):
        """Ask the LLM for steps when the keyword plan finds nothing. Off by default: with it, KAG+RAG
        scored 49/68 instead of 52/68, because a guessed path is often about something else."""
        # "The ECU has just booted" names nothing in the spec. When the word lists find too little,
        # let the LLM choose from the real node names. It can still only pick, never invent.
        if len(nodes) < 2:
            nodes = nodes + sorted(n for n in self.kg.g if n not in nodes and node_type(n) != "Error")
        name = {"type": "string", "enum": nodes}
        schema = {"type": "object", "required": ["steps"], "properties": {"steps": {"type": "array", "maxItems": 3, "items": {
            "type": "object", "required": ["op", "from"],
            "properties": {"op": {"type": "string", "enum": list(OPS)}, "from": name, "to": name}}}}}
        steps = llm.ask_json(PLAN_SYSTEM, f"NODES: {', '.join(nodes)}\nQuestion: {question}", schema).get("steps", [])
        # the schema should enforce this, but small models slip, so check again in code
        return [s for s in steps if s.get("op") in OPS and s.get("from") in nodes
                and (s["op"] != "path" or (s.get("to") in nodes and s["to"] != s["from"]))]

    @staticmethod
    def simple_plan(question, nodes):
        """Keyword planner. Always tried first: it is instant, predictable and beat an LLM planner in testing."""
        q = question.lower()
        if re.search(r"\b(srs|upstream|trace\w*|impact|affected if|requirements? .*chang)", q):
            return [{"op": "impact", "from": nodes[0]}]
        if len(nodes) >= 2:
            return [{"op": "path", "from": a, "to": b} for i, a in enumerate(nodes) for b in nodes[i + 1:]][:3]
        op = "causes" if re.search(r"\b(what|which|who|how) .*\b(cause|causes|lead|leads|sets|blocks|prevents|clears)\b|\bwhy\b", q) else "effects"
        return [{"op": op, "from": nodes[0]}]

    # ---------- 3. run ----------
    def run(self, r):
        """Execute r.steps on the graph. Returns True if they found anything."""
        r.chains, r.triples, r.impact = [], [], {}
        for s in r.steps:
            if s["op"] == "path":
                for chain in self.kg.path(s["from"], s["to"]):
                    r.chains.append(chain)
                    r.triples += [t for step in chain for t in step]
            elif s["op"] == "impact":
                r.impact.update(self.kg.impact(s["from"]))
            else:
                r.triples += getattr(self.kg, s["op"])(s["from"])
        r.triples = [t for i, t in enumerate(r.triples) if t not in r.triples[:i]]
        return bool(r.triples or r.impact)

    def solve(self, question, k=5, use_llm=False):
        r = Result(question, nodes=self.link(question))
        r.steps = self.simple_plan(question, r.nodes) if r.nodes else []
        found = self.run(r)
        if not found and use_llm:
            if question not in self.plans:
                self.plans[question] = self.llm_plan(question, r.nodes)
            r.steps = self.plans[question]
            found = self.run(r)
            r.guessed = found

        # ---------- 4. rank, and back up with text search ----------
        r.fallback = not found
        graph_ids = [t["chunk"] for t in r.triples]
        graph_ids += [c["id"] for i in r.impact for c in self.kg.chunks.values() if c["req_id"] == i]
        graph_ids = list(dict.fromkeys(graph_ids))
        text_ids = self.text.search(question, 30)
        # An LLM plan is a guess: it always finds SOME path. So it has to share the places with text search.
        graph_first = bool(r.chains or r.impact) and not r.guessed
        if graph_first:
            # A chain is only useful complete, so it goes first. Text search fills what is left.
            ids = graph_ids + text_ids[:k]
        elif hasattr(self.text, "rerank") and not r.guessed:
            # With a cross-encoder there is a real judge: let it order graph and text results together.
            ids = self.text.rerank(question, graph_ids + text_ids)
        else:
            # Walking around ONE node returns everything near it, relevant or not. Merge both rankings
            # (Reciprocal Rank Fusion, as in the RAG project) so neither can push the other out.
            score = {}
            for ranking in (graph_ids, text_ids):
                for rank, cid in enumerate(ranking, 1):
                    score[cid] = score.get(cid, 0) + 1 / (60 + rank)
            ids = sorted(score, key=score.get, reverse=True)
        # k is a hard limit. Nothing is lost for answers: ask.py takes whole chains from r.chains, and an
        # impact question lists every affected requirement from r.impact.
        r.chunk_ids = list(dict.fromkeys(ids))[:k]
        return r
