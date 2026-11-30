"""Orchestration: walk -> chunk -> finalize ids/metadata -> flag near-dups -> write."""

from __future__ import annotations

import hashlib
import math
from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from repomind.config import IngestConfig
from repomind.ingest.chunkers.base import Chunker
from repomind.ingest.chunkers.markdown import MarkdownChunker
from repomind.ingest.chunkers.python import PythonChunker
from repomind.ingest.dedup import flag_near_duplicates
from repomind.ingest.models import Chunk
from repomind.ingest.repo import classify_role, git_commit, repo_name, resolve_reference, walk_files
from repomind.ingest.writer import write_chunks, write_manifest


def ingest_repo(repo_root: Path, out_root: Path, cfg: IngestConfig | None = None, name: str | None = None) -> dict:
    cfg = cfg or IngestConfig()
    repo_root = repo_root.resolve()
    full_name = name or repo_name(repo_root)
    commit = git_commit(repo_root)
    chunkers: dict[str, Chunker] = {
        ".py": PythonChunker(cfg.max_chunk_chars),
        ".md": MarkdownChunker(cfg.max_chunk_chars),
    }

    files, skipped = walk_files(repo_root, cfg)
    chunks: list[Chunk] = []
    warnings: dict[str, list[str]] = {}
    for f in files:
        result = chunkers[f.abs.suffix.lower()].chunk(f.rel, f.abs.read_bytes())
        role = classify_role(f.rel)
        for c in result.chunks:
            c.role = role
            if c.references:
                c.references = [resolve_reference(repo_root, f.rel, r) or r for r in c.references]
        chunks.extend(result.chunks)
        if result.warnings:
            warnings[f.rel] = result.warnings

    _finalize(chunks, full_name, commit, cfg)
    dup_stats = flag_near_duplicates(
        chunks,
        threshold=cfg.near_dup_threshold,
        k=cfg.shingle_size,
        num_perm=cfg.minhash_perms,
        bands=cfg.lsh_bands,
        min_shingles=cfg.near_dup_min_shingles,
    )

    out_dir = out_root / full_name.split("/")[-1]
    write_chunks(chunks, out_dir / "chunks.jsonl")
    manifest = _manifest(full_name, commit, repo_root, cfg, files, skipped, warnings, chunks, dup_stats)
    write_manifest(manifest, out_dir / "manifest.json")
    manifest["output_dir"] = str(out_dir)
    return manifest


def _finalize(chunks: list[Chunk], repo: str, commit: str | None, cfg: IngestConfig) -> None:
    # Stable ids: built from *what* the chunk is, not *where* (line numbers), so
    # an edit above a function doesn't change its id. `ordinal` disambiguates
    # legitimately repeated names (two module runs, if/else-defined functions).
    seen: Counter = Counter()
    for c in chunks:
        key = (c.path, c.type, c.qualified_name, c.part)
        ordinal = seen[key]
        seen[key] += 1
        raw = "\0".join([repo, c.path, c.type, c.qualified_name, str(ordinal), str(c.part)])
        c.id = hashlib.sha1(raw.encode()).hexdigest()[:16]
        c.repo = repo
        c.commit = commit or ""
        c.token_estimate = math.ceil(len(c.text) / cfg.chars_per_token)
        c.content_hash = hashlib.sha256(c.text.encode()).hexdigest()[:16]


def _manifest(repo, commit, root, cfg, files, skipped, warnings, chunks, dup_stats) -> dict:
    by_role_type: dict[str, Counter] = defaultdict(Counter)
    for c in chunks:
        by_role_type[c.role][c.type] += 1
    largest = sorted(chunks, key=lambda c: c.token_estimate, reverse=True)[:5]
    return {
        "repo": repo,
        "commit": commit,
        "source_path": str(root),
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config": asdict(cfg),
        "files_chunked": len(files),
        "files_skipped": dict(sorted(skipped.items(), key=lambda kv: -kv[1])),
        "files_with_warnings": warnings,
        "chunks_total": len(chunks),
        "chunks_by_type": dict(Counter(c.type for c in chunks).most_common()),
        "chunks_by_role": dict(Counter(c.role for c in chunks).most_common()),
        "chunks_by_role_and_type": {r: dict(t.most_common()) for r, t in sorted(by_role_type.items())},
        "split_symbols": sum(1 for c in chunks if c.part == 1 and c.num_parts > 1),
        "near_duplicates": dup_stats,
        "largest_chunks": [
            {"id": c.id, "path": c.path, "qualified_name": c.qualified_name, "type": c.type,
             "lines": [c.start_line, c.end_line], "part": f"{c.part}/{c.num_parts}", "tokens": c.token_estimate}
            for c in largest
        ],
    }
