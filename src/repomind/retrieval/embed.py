"""Embedding models: turn text into vectors whose cosine similarity ~ meaning.

Model pinning and trust_remote_code
-----------------------------------
Every model is loaded at an exact Hugging Face commit (`revision`), so the
weights can't change under us between runs.

jina-embeddings-v2-base-code is not a stock transformers architecture; loading
it needs `trust_remote_code=True`, which *downloads and executes Python code from
the Hub* inside this process, with all of your user's permissions (files, network,
SSH keys, environment variables). If that code were changed maliciously, or the
account publishing it were compromised, the next model load would run it.

Two subtleties we handle:
  1. Its config's `auto_map` points at a *different* repo
     (jinaai/jina-bert-v2-qk-post-norm) for the code. Pinning only the model
     `revision` would pin the weights, not the code that runs. So we also pin
     `code_revision` for that repo.
  2. We reviewed the code at that commit: it imports only torch / transformers /
     numpy / stdlib, and does no network, subprocess, eval/exec or pickle loading.
     Bumping either hash means re-reviewing.
  3. That code was written for transformers 4.x and fails to load on 5.x
     (removed helpers, config defaults). Rather than patch it piecemeal and risk
     silently different vectors, the project pins transformers<5.

OOM-safe batching
-----------------
GPU memory per batch ~ batch_size x padded_length (attention is worse: ~length^2).
Every text in a batch is padded to the longest one, so mixing a 40-token chunk with
a 2,000-token chunk wastes memory and time. We therefore:
  1. count real tokens per text with the model's tokenizer,
  2. sort by length (longest first, so any OOM shows up immediately),
  3. pack batches under a *token budget* (batch_size x longest <= budget), so
     batches of short texts are large and batches of long texts are small,
  4. on CUDA OOM, free memory and retry the batch in halves.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ModelSpec:
    key: str
    hf_id: str
    revision: str
    max_seq_length: int
    batch_token_budget: int
    query_prefix: str = ""
    trust_remote_code: bool = False
    code_repo: str | None = None
    code_revision: str | None = None


MODELS: dict[str, ModelSpec] = {
    "bge-small": ModelSpec(
        key="bge-small",
        hf_id="BAAI/bge-small-en-v1.5",
        revision="5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
        max_seq_length=512,  # hard limit of the model
        batch_token_budget=32_768,
        # BGE is trained with an instruction prefix on the *query* side only.
        query_prefix="Represent this sentence for searching relevant passages: ",
    ),
    "jina-code": ModelSpec(
        key="jina-code",
        hf_id="jinaai/jina-embeddings-v2-base-code",
        revision="516f4baf13dec4ddddda8631e019b5737c8bc250",
        max_seq_length=2048,  # model supports 8192; our chunks are budgeted to ~1.5k tokens
        batch_token_budget=8_192,
        trust_remote_code=True,
        code_repo="jinaai/jina-bert-v2-qk-post-norm",
        code_revision="3baf9e3ac750e76e8edd3019170176884695fb94",
    ),
}


def token_budget_batches(lengths: list[int], budget: int, max_batch: int = 256) -> list[list[int]]:
    """Group indices, longest first, so that len(batch) * longest_in_batch <= budget."""
    order = sorted(range(len(lengths)), key=lambda i: -lengths[i])
    batches: list[list[int]] = []
    cur: list[int] = []
    cur_max = 0
    for i in order:
        new_max = max(cur_max, lengths[i], 1)
        if cur and ((len(cur) + 1) * new_max > budget or len(cur) >= max_batch):
            batches.append(cur)
            cur, new_max = [], max(lengths[i], 1)
        cur.append(i)
        cur_max = new_max
    if cur:
        batches.append(cur)
    return batches


class Embedder:
    def __init__(self, spec: ModelSpec, device: str | None = None):
        import torch
        from sentence_transformers import SentenceTransformer

        self.spec = spec
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        kwargs: dict = {}
        if spec.trust_remote_code:
            kwargs["trust_remote_code"] = True
            kwargs["model_kwargs"] = {"code_revision": spec.code_revision}
            kwargs["config_kwargs"] = {"code_revision": spec.code_revision}
        self.model = SentenceTransformer(spec.hf_id, revision=spec.revision, device=self.device, **kwargs)
        self.model.max_seq_length = spec.max_seq_length
        if self.device == "cuda":
            self.model.half()  # fp16: half the memory, faster on tensor cores
        self.tokenizer = self.model.tokenizer

    @property
    def dim(self) -> int:
        return int(self.model.get_sentence_embedding_dimension())

    def token_lengths(self, texts: list[str]) -> list[int]:
        enc = self.tokenizer(texts, truncation=True, max_length=self.spec.max_seq_length, add_special_tokens=True)
        return [len(ids) for ids in enc["input_ids"]]

    def encode_documents(self, texts: list[str], progress: bool = True) -> tuple[np.ndarray, dict]:
        lengths = self.token_lengths(texts)
        full = self.tokenizer(texts, truncation=False, add_special_tokens=True)["input_ids"]
        truncated = sum(len(ids) > self.spec.max_seq_length for ids in full)
        batches = token_budget_batches(lengths, self.spec.batch_token_budget)
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        t0, done, retries = time.perf_counter(), 0, 0
        for bi, batch in enumerate(batches):
            retries += self._encode_into(out, texts, batch)
            done += len(batch)
            if progress and (bi % 20 == 0 or bi == len(batches) - 1):
                print(f"  [{self.spec.key}] {done}/{len(texts)} texts, batch {bi + 1}/{len(batches)}, "
                      f"{time.perf_counter() - t0:.0f}s", flush=True)
        stats = {
            "texts": len(texts), "batches": len(batches), "oom_retries": retries,
            "truncated_texts": truncated, "max_seq_length": self.spec.max_seq_length,
            "seconds": round(time.perf_counter() - t0, 1), "device": self.device,
        }
        return out, stats

    def _encode_into(self, out: np.ndarray, texts: list[str], batch: list[int]) -> int:
        import torch

        try:
            vecs = self.model.encode([texts[i] for i in batch], batch_size=len(batch),
                                     normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
            out[batch] = vecs.astype(np.float32)
            return 0
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if len(batch) == 1:
                raise
            mid = len(batch) // 2
            return 1 + self._encode_into(out, texts, batch[:mid]) + self._encode_into(out, texts, batch[mid:])

    def encode_query(self, query: str) -> np.ndarray:
        vec = self.model.encode([self.spec.query_prefix + query], normalize_embeddings=True,
                                convert_to_numpy=True, show_progress_bar=False)
        return vec[0].astype(np.float32)
