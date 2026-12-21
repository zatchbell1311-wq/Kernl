"""Query relevance: dependency-free BM25, optionally blended with your own embedder."""
from __future__ import annotations

import math
import threading
from collections import Counter, OrderedDict
from typing import Callable, Dict, List, Optional, Sequence

from .textutil import content_terms

Embedder = Callable[[List[str]], Sequence[Sequence[float]]]


class _LRU:
    def __init__(self, maxsize: int):
        self._d: "OrderedDict[str, object]" = OrderedDict()
        self._max = maxsize
        self._lock = threading.Lock()

    def get(self, key):
        with self._lock:
            if key in self._d:
                self._d.move_to_end(key)
                return self._d[key]
        return None

    def put(self, key, value):
        with self._lock:
            self._d[key] = value
            self._d.move_to_end(key)
            while len(self._d) > self._max:
                self._d.popitem(last=False)


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(float(x) * float(y) for x, y in zip(a, b))
    na = math.sqrt(sum(float(x) * float(x) for x in a))
    nb = math.sqrt(sum(float(y) * float(y) for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


class RelevanceScorer:
    """Scores documents against a query in [0, 1].

    BM25 over lightly stemmed terms by default.  If ``embedder`` is given
    (a callable mapping a list of texts to vectors, e.g. a sentence-transformers
    model's ``encode``), the score is ``0.5 * bm25 + 0.5 * max(0, cosine)``.
    Embeddings are cached per text, so each patch is embedded once.
    """

    def __init__(self, embedder: Optional[Embedder] = None, k1: float = 1.2, b: float = 0.75,
                 cache_size: int = 50_000):
        self.embedder = embedder
        self.k1, self.b = k1, b
        self._terms = _LRU(cache_size)
        self._vectors = _LRU(cache_size)

    def _doc_terms(self, text: str) -> List[str]:
        hit = self._terms.get(text)
        if hit is None:
            hit = content_terms(text)
            self._terms.put(text, hit)
        return hit  # type: ignore[return-value]

    def bm25(self, query: str, docs: List[str]) -> List[float]:
        q_terms = set(content_terms(query))
        if not q_terms or not docs:
            return [0.0] * len(docs)
        doc_terms = [self._doc_terms(d) for d in docs]
        n = len(docs)
        avgdl = (sum(len(t) for t in doc_terms) / n) or 1.0
        df: Dict[str, int] = Counter()
        for terms in doc_terms:
            for t in set(terms) & q_terms:
                df[t] += 1
        scores = []
        for terms in doc_terms:
            tf = Counter(t for t in terms if t in q_terms)
            dl = len(terms) or 1
            s = 0.0
            for t, f in tf.items():
                idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
                s += idf * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / avgdl))
            scores.append(s)
        top = max(scores) if scores else 0.0
        return [s / top if top > 0 else 0.0 for s in scores]

    def _embed(self, texts: List[str]) -> List[Sequence[float]]:
        missing = [t for t in dict.fromkeys(texts) if self._vectors.get(t) is None]
        if missing:
            vectors = self.embedder(missing)  # type: ignore[misc]
            for t, v in zip(missing, vectors):
                self._vectors.put(t, list(map(float, v)))
        return [self._vectors.get(t) for t in texts]  # type: ignore[misc]

    def scores(self, query: str, docs: List[str]) -> List[float]:
        lexical = self.bm25(query, docs)
        if not self.embedder or not query.strip() or not docs:
            return lexical
        vecs = self._embed([query] + list(docs))
        q = vecs[0]
        return [0.5 * lx + 0.5 * max(0.0, _cosine(q, v)) for lx, v in zip(lexical, vecs[1:])]
