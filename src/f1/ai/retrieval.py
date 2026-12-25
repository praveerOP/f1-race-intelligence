"""Hybrid retrieval over the race corpus.

Query -> [BM25 keywords]  \
                           > reciprocal rank fusion -> cross-encoder rerank -> top k
      -> [dense vectors]  /
         (both can be restricted by season or document type)

* BM25 is good at names and rare words, dense vectors at paraphrases. Rank
  fusion needs no score calibration between the two.
* Dense search is an exact matrix product. For about 5,000 vectors this takes
  well under a millisecond, so an approximate index or a vector database would
  add a service and lose recall for no gain. Past roughly a million vectors
  that trade-off flips.
"""
import os
import re
import threading
import unicodedata
from dataclasses import dataclass

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi

from f1.ai.corpus import EMBED_DIM, EMBED_MODEL
from f1.ai.paths import gold_dir

RERANK_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"
RRF_K = 60
CANDIDATES = 50
RERANK_DEPTH = 20
STOPWORDS = set("a an and are as at be by did do does for from had has have how in is it of on or that the "
                "this to was were what when where which who why with".split())
MODES = ("bm25", "dense", "hybrid", "rerank")


def tokenize(text):
    """Lower case, strip accents (Pérez -> perez), drop stop words."""
    plain = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
    return [t for t in re.findall(r"[a-z0-9]+", plain) if t not in STOPWORDS]


def rrf(rankings, k=RRF_K):
    """Reciprocal rank fusion. rankings: lists of document indexes, best first."""
    scores = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores, key=lambda i: (-scores[i], i))


@dataclass
class Hit:
    doc_id: str
    title: str
    text: str
    doc_type: str
    year: int | None
    score: float


class Retriever:
    def __init__(self, docs=None, embedder=None, reranker=None):
        docs = docs if docs is not None else pd.read_parquet(os.path.join(gold_dir(), "rag_documents"))
        self.docs = docs.reset_index(drop=True)
        matrix = np.stack([np.frombuffer(b, dtype="float16") for b in self.docs["embedding"]]).astype("float32")
        self.matrix = matrix / np.linalg.norm(matrix, axis=1, keepdims=True)
        self.bm25 = BM25Okapi([tokenize(t) for t in self.docs["text"]])
        self.year = self.docs["year"].astype("float").to_numpy()
        self.doc_type = self.docs["doc_type"].to_numpy()
        self._embedder, self._reranker = embedder, reranker
        self._lock = threading.Lock()

    # Models load on first use, so importing this module stays cheap.
    def _embed(self, query):
        with self._lock:
            if self._embedder is None:
                from fastembed import TextEmbedding
                self._embedder = TextEmbedding(EMBED_MODEL)
        vector = np.asarray(next(iter(self._embedder.query_embed(query))), dtype="float32")
        assert vector.shape == (EMBED_DIM,)
        return vector / np.linalg.norm(vector)

    def _rerank(self, query, texts):
        with self._lock:
            if self._reranker is None:
                from fastembed.rerank.cross_encoder import TextCrossEncoder
                self._reranker = TextCrossEncoder(RERANK_MODEL)
        return list(self._reranker.rerank(query, texts))

    def _mask(self, years, doc_types):
        mask = np.ones(len(self.docs), dtype=bool)
        if years:
            # Keep documents without a year (circuits, project docs): they may still answer.
            mask &= np.isin(self.year, years) | np.isnan(self.year)
        if doc_types:
            mask &= np.isin(self.doc_type, list(doc_types))
        return mask

    @staticmethod
    def _top(scores, mask, n):
        scores = np.where(mask, scores, -np.inf)
        order = np.argsort(-scores, kind="stable")[:n]
        return [int(i) for i in order if np.isfinite(scores[i])]

    def search(self, query, k=5, mode="rerank", years=None, doc_types=None):
        """years and doc_types are optional metadata filters chosen by the caller.

        Reading the season out of the question automatically was tried and removed:
        it lowered hit@5 without the reranker and changed nothing with it.
        """
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        mask = self._mask(list(years or []), doc_types)
        rankings, final = [], {}
        if mode != "dense":
            scores = np.asarray(self.bm25.get_scores(tokenize(query)))
            rankings.append([i for i in self._top(scores, mask, CANDIDATES) if scores[i] > 0])
        if mode != "bm25":
            rankings.append(self._top(self.matrix @ self._embed(query), mask, CANDIDATES))
        order = rankings[0] if len(rankings) == 1 else rrf(rankings)
        if mode == "rerank" and order:
            head = order[:RERANK_DEPTH]
            scores = self._rerank(query, [self.docs["text"].iat[i] for i in head])
            final = {i: float(s) for i, s in zip(head, scores)}
            order = sorted(head, key=lambda i: -final[i])
        hits = []
        for rank, i in enumerate(order[:k]):
            row = self.docs.iloc[i]
            hits.append(Hit(row["doc_id"], row["title"], row["text"], row["doc_type"],
                            None if pd.isna(row["year"]) else int(row["year"]), final.get(i, 1.0 / (rank + 1))))
        return hits
