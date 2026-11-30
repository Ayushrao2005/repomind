"""Retrieval eval: run each search configuration over evals/retrieval.jsonl.

Metrics (per question, then averaged):
  recall@5  share of the question's answer chunks that appear in the top 5.
  hit@5     1 if at least one answer chunk is in the top 5, else 0.
  MRR@10    1 / rank of the first answer chunk (1st -> 1.0, 2nd -> 0.5, ...);
            0 if none is in the top 10.

Scores are reported separately for the author-written set (and its exact-name /
conceptual split) and for the user-written set.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from repomind.retrieval.hybrid import Searcher


@dataclass(frozen=True)
class Config:
    name: str
    mode: str
    model: str = "jina-code"
    role_weights: bool = True
    collapse: bool = True


def question_metrics(ranked_ids: list[str], relevant: set[str]) -> dict:
    top5 = ranked_ids[:5]
    found = [i for i in top5 if i in relevant]
    first = next((r for r, i in enumerate(ranked_ids[:10], 1) if i in relevant), None)
    return {
        "recall@5": len(set(found)) / len(relevant),
        "hit@5": 1.0 if found else 0.0,
        "mrr@10": 1.0 / first if first else 0.0,
        "first_rank": first,
    }


def _avg(rows: list[dict], key: str) -> float:
    return sum(r[key] for r in rows) / len(rows) if rows else float("nan")


def run_eval(searcher: Searcher, eval_path: Path, configs: list[Config]) -> dict:
    from repomind.retrieval.hybrid import DEFAULT_ROLE_WEIGHTS

    questions = [json.loads(line) for line in eval_path.open(encoding="utf-8") if line.strip()]
    results: dict = {"configs": {}, "questions": {q["qid"]: q["question"] for q in questions}}
    for cfg in configs:
        per_q = []
        for q in questions:
            hits = searcher.search(
                q["question"], k=10, mode=cfg.mode, model=cfg.model,
                role_weights=DEFAULT_ROLE_WEIGHTS if cfg.role_weights else None,
                collapse_duplicates=cfg.collapse,
            )
            ranked = [h.chunk["id"] for h in hits]
            m = question_metrics(ranked, {r["id"] for r in q["relevant"]})
            per_q.append({"qid": q["qid"], "group": q.get("group", "author"), "kind": q["kind"],
                          **m, "top5": [f'{h.chunk["path"]}:{h.chunk["qualified_name"]}' for h in hits[:5]]})
        groups = {
            "author": [r for r in per_q if r["group"] == "author"],
            "author/exact": [r for r in per_q if r["group"] == "author" and r["kind"] == "exact"],
            "author/conceptual": [r for r in per_q if r["group"] == "author" and r["kind"] == "conceptual"],
            "user": [r for r in per_q if r["group"] == "user"],
        }
        results["configs"][cfg.name] = {
            "config": cfg.__dict__,
            "summary": {g: {m: round(_avg(rows, m), 3) for m in ("recall@5", "hit@5", "mrr@10")} | {"n": len(rows)}
                        for g, rows in groups.items()},
            "per_question": per_q,
        }
    return results


def markdown_table(results: dict, group: str, configs: list[str] | None = None) -> str:
    lines = [f"| config | recall@5 | hit@5 | MRR@10 |", "|---|---|---|---|"]
    for name, res in results["configs"].items():
        if configs and name not in configs:
            continue
        s = res["summary"][group]
        lines.append(f"| {name} | {s['recall@5']:.2f} | {s['hit@5']:.2f} | {s['mrr@10']:.2f} |")
    return "\n".join(lines)
