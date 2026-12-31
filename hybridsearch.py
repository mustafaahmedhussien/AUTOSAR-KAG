"""
The best search from AutosarRag, on the same chunks the graph uses:
  bge-small embeddings + BM25  ->  Reciprocal Rank Fusion  ->  cross-encoder reranking.

Same models and settings as AutosarRag/retrieve.py. Qdrant is left out: with under a thousand
chunks, comparing against every vector takes milliseconds. Vectors are cached in data/.
"""
import hashlib
import os

import numpy as np

import repro
from textsearch import TextSearch

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
CACHE = "data/vectors.npz"
CANDIDATES = 30   # results per search before reranking
RRF_K = 60


class HybridSearch:
    def __init__(self, chunks, cache=CACHE):
        try:
            from sentence_transformers import CrossEncoder, SentenceTransformer
        except ImportError:
            raise SystemExit("This search needs one more package: python -m pip install sentence-transformers\n(or use ask.py --bm25)")
        self.ids = list(chunks)
        self.kind = {i: c["kind"] for i, c in chunks.items()}
        # the header line helps both models, as in the RAG project: "CanIf | 7.13 Receive data flow | SWS_..."
        self.texts = {i: " | ".join(x for x in ("CanIf", c["section"], c["req_id"]) if x) + "\n" + c["text"]
                      for i, c in chunks.items()}
        self.bm25 = TextSearch(chunks)
        # None = newest version, until `python repro.py --lock` has pinned one
        pinned = repro.locked().get("models", {})
        self.encoder = SentenceTransformer(EMBED_MODEL, revision=pinned.get(EMBED_MODEL))
        self.reranker = CrossEncoder(RERANK_MODEL, revision=pinned.get(RERANK_MODEL), max_length=512)
        self.revision = repro.model_revision(EMBED_MODEL, pinned.get(EMBED_MODEL))
        self.vectors = self._vectors(cache)
        self.memo = {}

    def _vectors(self, cache):
        # the key changes with any chunk and with the model version, so old vectors are never reused by mistake
        key = hashlib.sha1((f"{EMBED_MODEL}@{self.revision}" + "\0".join(self.texts.values())).encode()).hexdigest()
        if os.path.exists(cache):
            with np.load(cache) as f:
                if str(f["key"]) == key:
                    return f["vectors"]
        print(f"Embedding {len(self.ids)} chunks (once)...")
        v = np.asarray(self.encoder.encode(list(self.texts.values()), normalize_embeddings=True, batch_size=32))
        np.savez(cache, key=key, vectors=v)
        return v

    def dense(self, question, k=CANDIDATES):
        q = np.asarray(self.encoder.encode(QUERY_PREFIX + question, normalize_embeddings=True))
        order = (self.ids[i] for i in np.argsort(-(self.vectors @ q)))
        return [i for i in order if self.kind[i] == "requirement"][:k]   # as in textsearch.py

    def rerank(self, question, ids):
        """Best first, judged by the cross-encoder, which reads question and chunk together."""
        ids = list(dict.fromkeys(ids))
        todo = [i for i in ids if (question, i) not in self.memo]
        if todo:
            for i, s in zip(todo, self.reranker.predict([(question, self.texts[i]) for i in todo])):
                self.memo[question, i] = float(s)
        return sorted(ids, key=lambda i: -self.memo[question, i])

    def search(self, question, k=5, kind="requirement"):
        if kind != "requirement":
            return self.bm25.search(question, k, kind)
        score = {}
        for ranking in (self.dense(question), self.bm25.search(question, CANDIDATES)):
            for rank, cid in enumerate(ranking, 1):
                score[cid] = score.get(cid, 0) + 1 / (RRF_K + rank)
        pool = sorted(score, key=score.get, reverse=True)[:CANDIDATES]
        return self.rerank(question, pool)[:k]
