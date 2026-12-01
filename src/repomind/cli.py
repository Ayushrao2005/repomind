"""Command line entry point.

  repomind ingest <github-url | local-path>
  repomind index  <repo> [--model jina-code|bge-small|all]
  repomind search "<query>" [--repo fastapi] [--mode hybrid|bm25|vector] [--model bge-small] [-k 5]
  repomind eval retrieval [--repo fastapi]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

from repomind.config import IngestConfig


def _cmd_ingest(args) -> None:
    from repomind.ingest.pipeline import ingest_repo
    from repomind.ingest.repo import clone_or_reuse, parse_repo_name

    cfg = replace(IngestConfig(), max_chunk_tokens=args.max_tokens)
    is_url = "://" in args.source or args.source.startswith("git@")
    root = clone_or_reuse(args.source, args.repos_dir) if is_url else Path(args.source)
    name = args.name or (parse_repo_name(args.source) if is_url else None)
    t0 = time.perf_counter()
    manifest = ingest_repo(root, args.out_dir or args.processed_dir, cfg, name=name)
    summary = {k: manifest[k] for k in ("repo", "commit", "files_chunked", "chunks_total",
                                        "chunks_by_type", "chunks_by_role", "near_duplicates")}
    summary["seconds"] = round(time.perf_counter() - t0, 1)
    summary["output_dir"] = manifest["output_dir"]
    print(json.dumps(summary, indent=2))


def _cmd_index(args) -> None:
    from repomind.retrieval.embed import MODELS
    from repomind.retrieval.indexer import build_vector_index

    models = list(MODELS) if args.model == "all" else [args.model]
    for m in models:
        print(f"Embedding {args.repo} with {m} ...", flush=True)
        meta = build_vector_index(args.processed_dir / args.repo / "chunks.jsonl", args.index_dir / args.repo, m)
        print(json.dumps(meta, indent=2))


def _cmd_search(args) -> None:
    from repomind.retrieval.hybrid import Searcher

    searcher = Searcher(args.processed_dir / args.repo / "chunks.jsonl", args.index_dir / args.repo)
    roles = set(args.roles.split(",")) if args.roles else None
    for h in searcher.search(args.query, k=args.k, mode=args.mode, model=args.model, roles=roles):
        c = h.chunk
        print(f"{h.rank:>2}. {c['path']}:{c['start_line']}-{c['end_line']}  {c['type']} {c['qualified_name']}"
              f"  [{c['role']}]  score={h.score:.4f}  from={h.sources}")


def _cmd_eval(args) -> None:
    from repomind.evals.retrieval_eval import Config, markdown_table, run_eval
    from repomind.retrieval.hybrid import Searcher

    searcher = Searcher(args.processed_dir / args.repo / "chunks.jsonl", args.index_dir / args.repo)
    configs = [
        Config("bm25", "bm25"),
        Config("vector: bge-small", "vector", "bge-small"),
        Config("vector: jina-code", "vector", "jina-code"),
        Config("hybrid: bm25 + bge-small", "hybrid", "bge-small"),
        Config("hybrid: bm25 + jina-code", "hybrid", "jina-code"),
        Config("hybrid: bm25 + jina-code, no role weights / no dup collapse", "hybrid", "jina-code",
               role_weights=False, collapse=False),
        Config("bm25, no role weights / no dup collapse", "bm25", role_weights=False, collapse=False),
    ]
    results = run_eval(searcher, args.eval_file, configs)
    args.out = args.out or Path("evals/results/retrieval.json")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    for group in ("author", "author/exact", "author/conceptual", "user"):
        n = next(iter(results["configs"].values()))["summary"][group]["n"]
        print(f"\n### {group} ({n} questions)\n")
        print(markdown_table(results, group))
    print(f"\nPer-question results: {args.out}")


def _make_llm(spec: str, args, use_cache: bool, max_requests: int | None = None):
    from repomind.llm.client import LLMClient
    from repomind.llm.config import make_provider

    provider, interval, retry = make_provider(spec)
    return LLMClient(provider, use_cache=use_cache, max_requests=max_requests, min_interval=interval, retry=retry)


def _cmd_ask(args) -> None:
    from repomind.agent.answer import answer_question
    from repomind.agent.loop import AgentLimits
    from repomind.tools.code_tools import load_repo, make_tools

    ctx = load_repo(args.repo, args.processed_dir, args.index_dir)
    llm = _make_llm(args.llm, args, use_cache=args.cache)
    judge = None if args.judge == "none" else _make_llm(args.judge, args, use_cache=args.cache)
    checked = answer_question(args.question, llm, make_tools(ctx), ctx, judge, AgentLimits(max_steps=args.max_steps))
    print(checked.display())
    r = checked.result
    print(f"\n[{r.llm}] stop={r.stop_reason} tool_rounds={r.tool_rounds} requests={r.requests} "
          f"cache_hits={r.cache_hits} tokens={r.tokens} judge_requests={checked.judge_requests} {r.seconds}s")


def _cmd_eval_agent(args) -> None:
    from repomind.agent.loop import AgentLimits
    from repomind.evals.agent_eval import format_summary, run_agent_eval
    from repomind.tools.code_tools import load_repo, make_tools

    ctx = load_repo(args.repo, args.processed_dir, args.index_dir)
    llm = _make_llm(args.llm, args, use_cache=True, max_requests=args.max_requests)
    judge = None if args.judge == "none" else _make_llm(args.judge, args, use_cache=True)
    print(f"{llm.label}: {llm.requests_today()} requests already used today (Pacific time)")
    only = args.questions.split(",") if args.questions else None
    out = args.out or Path(f"evals/results/agent_{llm.label.replace(':', '_').replace('/', '_')}.json")
    res = run_agent_eval(ctx, make_tools(ctx), llm, judge, args.agent_eval_file, out, only,
                         AgentLimits(max_steps=args.max_steps))
    print(f"\n{format_summary(res['summary'])}")
    print(f"\nRun stats: {res['llm_stats']}\nJudge stats: {res['judge_stats']}\nResults: {out}")


def _cmd_mcp(args) -> None:
    from repomind.mcp_server import serve

    serve(args.repo, args.data_dir)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="repomind")
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--index-dir", type=Path, default=Path("data/index"))
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("ingest", help="Chunk a repository into data/processed/<name>/chunks.jsonl")
    p.add_argument("source", help="GitHub URL (cloned into --repos-dir) or a local checkout path")
    p.add_argument("--name", help="Repo name override, e.g. owner/repo")
    p.add_argument("--repos-dir", type=Path, default=Path("data/repos"))
    p.add_argument("--out-dir", type=Path, default=None, help="default: --processed-dir")
    p.add_argument("--max-tokens", type=int, default=IngestConfig.max_chunk_tokens)
    p.set_defaults(func=_cmd_ingest)

    p = sub.add_parser("index", help="Embed a processed repo into data/index/<repo>/<model>/")
    p.add_argument("repo")
    p.add_argument("--model", default="all", help="jina-code | bge-small | all")
    p.set_defaults(func=_cmd_index)

    p = sub.add_parser("search", help="Search a processed repo")
    p.add_argument("query")
    p.add_argument("--repo", default="fastapi")
    p.add_argument("--mode", default="hybrid", choices=["hybrid", "bm25", "vector"])
    p.add_argument("--model", default="bge-small", help="embedding model for vector/hybrid modes (default: bge-small)")
    p.add_argument("--roles", help="comma-separated role filter, e.g. test")
    p.add_argument("-k", type=int, default=5)
    p.set_defaults(func=_cmd_search)

    from repomind.llm.config import DEV_LLM, EVAL_LLM, JUDGE_LLM

    p = sub.add_parser("ask", help="Ask the agent a question; answers carry checked path:line citations")
    p.add_argument("question")
    p.add_argument("--repo", default="fastapi")
    p.add_argument("--llm", default=DEV_LLM, help=f"provider:model (default {DEV_LLM}, for development)")
    p.add_argument("--judge", default=JUDGE_LLM, help="citation judge provider:model, or 'none'")
    p.add_argument("--max-steps", type=int, default=4, help="max tool rounds")
    p.add_argument("--cache", action="store_true", help="reuse cached LLM responses")
    p.set_defaults(func=_cmd_ask)

    p = sub.add_parser("mcp", help="Serve the read-only repo tools over MCP (stdio)")
    p.add_argument("--repo", default="fastapi")
    p.add_argument("--data-dir", type=Path, default=Path("data"),
                   help="absolute path recommended: MCP clients start the server from their own directory")
    p.set_defaults(func=_cmd_mcp)

    p = sub.add_parser("eval", help="Run an evaluation")
    p.add_argument("which", choices=["retrieval", "agent"])
    p.add_argument("--repo", default="fastapi")
    p.add_argument("--eval-file", type=Path, default=Path("evals/retrieval.jsonl"))
    p.add_argument("--agent-eval-file", type=Path, default=Path("evals/agent.jsonl"))
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--llm", default=EVAL_LLM, help=f"agent model for scored runs (default {EVAL_LLM})")
    p.add_argument("--judge", default=JUDGE_LLM)
    p.add_argument("--questions", help="comma-separated qids, e.g. q02,q07,n02")
    p.add_argument("--max-steps", type=int, default=4, help="max tool rounds per question")
    p.add_argument("--max-requests", type=int, default=18,
                   help="hard cap on real agent-LLM requests this run (hydrogen free tier: 20/day)")
    p.set_defaults(func=lambda a: _cmd_eval_agent(a) if a.which == "agent" else _cmd_eval(a))

    args = parser.parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
