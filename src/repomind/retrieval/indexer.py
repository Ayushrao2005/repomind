"""Build the vector index for one repo and one embedding model."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from repomind.retrieval.embed import MODELS, Embedder
from repomind.retrieval.text import index_text
from repomind.retrieval.vector_index import VectorIndex


def build_vector_index(chunks_path: Path, index_dir: Path, model_key: str) -> dict:
    spec = MODELS[model_key]
    chunks = [json.loads(line) for line in chunks_path.open(encoding="utf-8") if line.strip()]
    texts = [index_text(c) for c in chunks]
    embedder = Embedder(spec)
    vectors, stats = embedder.encode_documents(texts)
    meta = {
        "model": spec.key, "hf_id": spec.hf_id, "revision": spec.revision,
        "code_repo": spec.code_repo, "code_revision": spec.code_revision,
        "dim": embedder.dim, "chunks_sha256": hashlib.sha256(chunks_path.read_bytes()).hexdigest()[:16],
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), **stats,
    }
    VectorIndex(vectors, [c["id"] for c in chunks], meta).save(index_dir / model_key)
    return meta
