"""BM25 search over the chunks. KAG fills up with it, and evaluate.py uses it as a baseline."""
import re
from collections import defaultdict

from rank_bm25 import BM25Okapi

STOP = set("""a an the of to in on for is are be by with what which when how does do can if and or it its
this that from at as was were will shall should i my any there why after happens""".split())


def tokens(text):
    out = []
    for w in re.findall(r"[A-Za-z0-9_]+", text):
        if w.lower() not in STOP and len(w) > 1:
            out.append(w.lower())
            if "_" in w:
                out += [p.lower() for p in w.split("_") if len(p) > 1]
    return out


SECTION_BONUS = 0.3   # 0.3 to 0.5 scored alike on the tuning questions; 0 switches it off


class TextSearch:
    def __init__(self, chunks):
        self.ids = list(chunks)
        self.chunks = chunks
        self.bm25 = BM25Okapi([tokens(f"{c['req_id']} {c['section']} {c['text']}") for c in chunks.values()])
        self.section = defaultdict(list)
        for i, c in chunks.items():
            if c["section"]:
                self.section[c["section"]].append(i)

    def search(self, question, k=5, kind="requirement"):
        """Returns only requirements by default. Explanations ("prose") often match the wording best, but an
        answer has to cite a requirement. They still count: a good match lifts the requirements beside it."""
        raw = self.bm25.get_scores(tokens(question))
        top = max(raw, default=0)
        if top <= 0:
            return []
        own = {i: x / top for i, x in zip(self.ids, raw)}
        score = {}
        for i, c in self.chunks.items():
            if c["kind"] != kind:
                continue
            near = max((own[j] for j in self.section[c["section"]] if j != i), default=0) if c["section"] else 0
            score[i] = own[i] + SECTION_BONUS * max(near, 0)
        return sorted((i for i in score if score[i] > 0), key=lambda i: -score[i])[:k]
