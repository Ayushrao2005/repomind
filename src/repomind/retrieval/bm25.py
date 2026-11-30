"""BM25 keyword ranking, from scratch.

For a query term t and document d:

    score(t, d) = IDF(t) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(d) / avg_len))

  - tf: how often t occurs in d. Saturating: the 10th "Depends" adds far less than
    the 1st (k1 controls how fast it saturates).
  - IDF(t) = log(1 + (N - df + 0.5) / (df + 0.5)): rare terms count more. "self"
    is in thousands of chunks and is worth ~nothing; "dependency_cache" is in a
    handful and is worth a lot.
  - b: length normalisation, so a 300-line function doesn't win just by
    containing more words.

A document's score is the sum over the query's terms. Implemented with an
inverted index (term -> doc ids + counts) so a query only touches the documents
that contain at least one of its terms.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict

import numpy as np


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.n_docs = len(docs)
        self.doc_len = np.array([len(d) for d in docs], dtype=np.float32)
        self.avg_len = float(self.doc_len.mean()) if self.n_docs else 0.0

        postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for i, doc in enumerate(docs):
            for term, tf in Counter(doc).items():
                postings[term].append((i, tf))
        self._index: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
        for term, plist in postings.items():
            ids = np.fromiter((p[0] for p in plist), dtype=np.int32, count=len(plist))
            tfs = np.fromiter((p[1] for p in plist), dtype=np.float32, count=len(plist))
            df = len(plist)
            idf = math.log(1 + (self.n_docs - df + 0.5) / (df + 0.5))
            self._index[term] = (ids, tfs, idf)
        # Per-document length factor, precomputed once.
        self._norm = self.k1 * (1 - self.b + self.b * self.doc_len / max(self.avg_len, 1e-9))

    def scores(self, query_terms: list[str]) -> np.ndarray:
        scores = np.zeros(self.n_docs, dtype=np.float32)
        for term in set(query_terms):
            entry = self._index.get(term)
            if entry is None:
                continue
            ids, tfs, idf = entry
            scores[ids] += idf * tfs * (self.k1 + 1) / (tfs + self._norm[ids])
        return scores

    def top(self, query_terms: list[str], n: int, mask: np.ndarray | None = None) -> list[tuple[int, float]]:
        s = self.scores(query_terms)
        if mask is not None:
            s = np.where(mask, s, 0.0)
        return _top_n(s, n, require_positive=True)


def _top_n(scores: np.ndarray, n: int, require_positive: bool = False) -> list[tuple[int, float]]:
    n = min(n, scores.size)
    if n == 0:
        return []
    idx = np.argpartition(-scores, n - 1)[:n]
    idx = idx[np.argsort(-scores[idx], kind="stable")]
    return [(int(i), float(scores[i])) for i in idx if not require_positive or scores[i] > 0]
