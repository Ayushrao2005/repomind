"""Hybrid search: BM25 + vectors, fused with Reciprocal Rank Fusion, then
near-duplicate collapse and role weighting.

Pipeline for one query
----------------------
  1. Candidates: top `pool` (50) from BM25 and/or top `pool` from the vector index.
  2. RRF: each candidate scores  sum over lists of 1 / (rrf_k + rank),  rank 1-based,
     rrf_k = 60. Only *positions* are used, never raw scores, because BM25 scores
     (unbounded, e.g. 12.7) and cosine similarities (~0.3-0.9) are on unrelated
     scales. A chunk ranked well by *both* methods beats one ranked first by one.
     Single-method modes go through the same formula so every mode gets the
     identical post-processing and the comparison is fair.
  3. Collapse near-duplicates: every hit is replaced by its representative
     (`near_duplicate_of`); the group keeps its best score. Five copies of the
     HTTP-method body become one result.
  4. Role weights: multiply by source 1.0, docs 1.0, example 0.8, test 0.5,
     script 0.5. Because RRF scores are flat (1/61 vs 1/62 ...), 0.5 is a strong
     penalty: a test needs to be ranked in roughly the top handful by *both*
     methods to outrank a mid-pool source chunk. Use `roles=` to ask for tests
     explicitly.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from repomind.retrieval.bm25 import BM25
from repomind.retrieval.text import index_text, tokenize
from repomind.retrieval.vector_index import VectorIndex

DEFAULT_ROLE_WEIGHTS = {"source": 1.0, "docs": 1.0, "example": 0.8, "test": 0.5, "script": 0.5, "other": 0.5}
RRF_K = 60


def rrf_fuse(ranked_lists: list[list[int]], k: int = RRF_K) -> dict[int, float]:
    scores: dict[int, float] = {}
    for ranked in ranked_lists:
        for rank, idx in enumerate(ranked, start=1):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank)
    return scores


def collapse_and_weight(
    scores: dict[int, float],
    representative: list[int],
    roles: list[str],
    role_weights: dict[str, float] | None,
) -> dict[int, float]:
    out: dict[int, float] = {}
    for idx, s in scores.items():
        rep = representative[idx]
        out[rep] = max(out.get(rep, 0.0), s)
    if role_weights:
        out = {i: s * role_weights.get(roles[i], 1.0) for i, s in out.items()}
    return out


@dataclass
class SearchHit:
    rank: int
    score: float
    chunk: dict
    sources: dict = field(default_factory=dict)  # e.g. {"bm25": 3, "vector": 1}


class Searcher:
    def __init__(self, chunks_path: Path, index_dir: Path | None = None):
        self.chunks = [json.loads(line) for line in chunks_path.open(encoding="utf-8") if line.strip()]
        self.id_to_idx = {c["id"]: i for i, c in enumerate(self.chunks)}
        self.roles = [c["role"] for c in self.chunks]
        self.representative = [self.id_to_idx.get(c.get("near_duplicate_of") or c["id"], i)
                               for i, c in enumerate(self.chunks)]
        self.bm25 = BM25([tokenize(index_text(c)) for c in self.chunks])
        self.index_dir = index_dir
        self._vector: dict[str, VectorIndex] = {}
        self._embedders: dict = {}

    # -- candidate generators ------------------------------------------------ #

    def _mask(self, roles: set[str] | None) -> np.ndarray | None:
        return None if roles is None else np.array([r in roles for r in self.roles])

    def bm25_ranked(self, query: str, n: int, roles: set[str] | None = None) -> list[int]:
        return [i for i, _ in self.bm25.top(tokenize(query), n, self._mask(roles))]

    def vector_ranked(self, query: str, model: str, n: int, roles: set[str] | None = None) -> list[int]:
        index = self._load_vector(model)
        qvec = self._embedder(model).encode_query(query)
        return [self.id_to_idx[index.ids[i]] for i, _ in index.top(qvec, n, self._mask(roles))]

    def _load_vector(self, model: str) -> VectorIndex:
        if model not in self._vector:
            if self.index_dir is None:
                raise ValueError("no index_dir given; run `repomind index` first")
            index = VectorIndex.load(self.index_dir / model)
            if index.ids != [c["id"] for c in self.chunks]:
                raise ValueError(f"vector index for {model} is stale; re-run `repomind index`")
            self._vector[model] = index
        return self._vector[model]

    def _embedder(self, model: str):
        if model not in self._embedders:
            from repomind.retrieval.embed import MODELS, Embedder
            self._embedders[model] = Embedder(MODELS[model])
        return self._embedders[model]

    # -- main entry point ---------------------------------------------------- #

    def search(
        self,
        query: str,
        k: int = 10,
        mode: str = "hybrid",            # "bm25" | "vector" | "hybrid"
        model: str = "bge-small",        # best on the retrieval eval (see README)
        pool: int = 50,
        role_weights: dict[str, float] | None = DEFAULT_ROLE_WEIGHTS,
        collapse_duplicates: bool = True,
        roles: set[str] | None = None,
    ) -> list[SearchHit]:
        lists: dict[str, list[int]] = {}
        if mode in ("bm25", "hybrid"):
            lists["bm25"] = self.bm25_ranked(query, pool, roles)
        if mode in ("vector", "hybrid"):
            lists["vector"] = self.vector_ranked(query, model, pool, roles)
        if not lists:
            raise ValueError(f"unknown mode {mode!r}")

        fused = rrf_fuse(list(lists.values()))
        representative = self.representative if collapse_duplicates else list(range(len(self.chunks)))
        final = collapse_and_weight(fused, representative, self.roles, role_weights)

        positions = {name: {idx: r for r, idx in enumerate(lst, 1)} for name, lst in lists.items()}
        ranked = sorted(final.items(), key=lambda kv: -kv[1])[:k]
        return [
            SearchHit(rank=r, score=s, chunk=self.chunks[i],
                      sources={name: pos[i] for name, pos in positions.items() if i in pos})
            for r, (i, s) in enumerate(ranked, 1)
        ]
