"""Command line entry point: `repomind ingest <github-url | local-path>`."""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

from repomind.config import IngestConfig
from repomind.ingest.pipeline import ingest_repo
from repomind.ingest.repo import clone_or_reuse, parse_repo_name


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="repomind")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("ingest", help="Chunk a repository into data/processed/<name>/chunks.jsonl")
    p.add_argument("source", help="GitHub URL (cloned into --repos-dir) or a local checkout path")
    p.add_argument("--name", help="Repo name override, e.g. owner/repo")
    p.add_argument("--repos-dir", type=Path, default=Path("data/repos"))
    p.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    p.add_argument("--max-tokens", type=int, default=IngestConfig.max_chunk_tokens)

    args = parser.parse_args(argv)
    if args.command == "ingest":
        cfg = replace(IngestConfig(), max_chunk_tokens=args.max_tokens)
        is_url = "://" in args.source or args.source.startswith("git@")
        root = clone_or_reuse(args.source, args.repos_dir) if is_url else Path(args.source)
        name = args.name or (parse_repo_name(args.source) if is_url else None)
        t0 = time.perf_counter()
        manifest = ingest_repo(root, args.out_dir, cfg, name=name)
        summary = {k: manifest[k] for k in ("repo", "commit", "files_chunked", "chunks_total",
                                            "chunks_by_type", "chunks_by_role", "near_duplicates")}
        summary["seconds"] = round(time.perf_counter() - t0, 1)
        summary["output_dir"] = manifest["output_dir"]
        print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
