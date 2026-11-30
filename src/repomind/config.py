"""Tunable settings for ingestion. Everything that is a judgement call lives here."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class IngestConfig:
    # Size budget. We don't know the embedding model yet, so tokens are estimated
    # as chars / chars_per_token (a common rule of thumb for code and English).
    max_chunk_tokens: int = 1500
    chars_per_token: int = 4

    # File selection.
    max_file_bytes: int = 1_000_000
    doc_languages: tuple[str, ...] = ("en",)
    exclude_dirs: tuple[str, ...] = (
        "node_modules", "__pycache__", "venv", "site", "build", "dist",
    )

    # Near-duplicate detection (see ingest/dedup.py for the reasoning).
    near_dup_threshold: float = 0.85   # Jaccard similarity of token shingles
    near_dup_min_shingles: int = 50    # ignore tiny chunks; they look alike trivially
    shingle_size: int = 5              # tokens per shingle
    minhash_perms: int = 128           # MinHash signature length
    lsh_bands: int = 16                # 16 bands x 8 rows -> ~0.71 candidate threshold

    @property
    def max_chunk_chars(self) -> int:
        return self.max_chunk_tokens * self.chars_per_token
