"""Exact (brute-force) vector search over a NumPy matrix.

Vectors are L2-normalised, so cosine similarity is just a dot product:
10.5k chunks x 768 dims is one ~30 MB matrix and a query is a single matrix-vector
multiply (milliseconds). Exact search means the eval measures the embedding
model, not an approximate-nearest-neighbour index's recall.

Swap this class for LanceDB/Qdrant if a repo ever gets into the millions of chunks.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from repomind.retrieval.bm25 import _top_n


class VectorIndex:
    def __init__(self, vectors: np.ndarray, ids: list[str], meta: dict):
        assert vectors.shape[0] == len(ids)
        self.vectors, self.ids, self.meta = vectors, ids, meta

    def top(self, query_vec: np.ndarray, n: int, mask: np.ndarray | None = None) -> list[tuple[int, float]]:
        sims = self.vectors @ query_vec
        if mask is not None:
            sims = np.where(mask, sims, -np.inf)
        return [(i, s) for i, s in _top_n(sims, n) if np.isfinite(s)]

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "embeddings.npy", self.vectors)
        (directory / "ids.json").write_text(json.dumps(self.ids), encoding="utf-8")
        (directory / "meta.json").write_text(json.dumps(self.meta, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, directory: Path) -> "VectorIndex":
        vectors = np.load(directory / "embeddings.npy")
        ids = json.loads((directory / "ids.json").read_text(encoding="utf-8"))
        meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
        return cls(vectors, ids, meta)
