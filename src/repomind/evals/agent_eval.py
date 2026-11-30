"""Agent eval: answer each question in evals/agent.jsonl and score it.

Per question:
  right_code   at least one (existing) citation overlaps a labelled answer chunk
               from evals/retrieval.jsonl. Objective, no judge needed. Comparable
               to plain search's hit@5.
  grade        correct / partial / wrong against the key facts (or, for questions
               the repo can't answer: refused and avoided the traps). Graded by the
               independent judge model; reviewed by hand afterwards.
  citations    how many exist / were read / are supported
  cost         tool rounds, LLM requests (real vs cache hits), tokens, seconds

Results are written after every question, so hitting a quota mid-run loses nothing;
re-running reuses the LLM cache and only spends requests on what's missing.
"""

from __future__ import annotations

import json
from pathlib import Path

from repomind.agent.answer import answer_question
from repomind.agent.judge import grade_answer
from repomind.agent.loop import AgentLimits
from repomind.llm.base import LLMError, QuotaExhausted
from repomind.llm.client import LLMClient
from repomind.tools.code_tools import RepoContext
from repomind.tools.registry import ToolRegistry


def _relevant_ranges(retrieval_eval: Path) -> dict[str, list[tuple[str, int, int]]]:
    out = {}
    for line in retrieval_eval.open(encoding="utf-8"):
        q = json.loads(line)
        out[q["qid"]] = [(r["path"], r["lines"][0], r["lines"][1]) for r in q["relevant"]]
    return out


def _baseline_hit5(retrieval_results: Path, config: str = "hybrid: bm25 + bge-small") -> dict[str, float]:
    if not retrieval_results.exists():
        return {}
    res = json.loads(retrieval_results.read_text(encoding="utf-8"))
    return {r["qid"]: r["hit@5"] for r in res["configs"].get(config, {}).get("per_question", [])}


def run_agent_eval(ctx: RepoContext, registry: ToolRegistry, llm: LLMClient, judge: LLMClient | None,
                   questions_path: Path, out_path: Path, only: list[str] | None = None,
                   limits: AgentLimits | None = None,
                   retrieval_eval: Path = Path("evals/retrieval.jsonl"),
                   retrieval_results: Path = Path("evals/results/retrieval.json"), log=print) -> dict:
    questions = [json.loads(l) for l in questions_path.open(encoding="utf-8") if l.strip()]
    if only:
        questions = [q for q in questions if q["qid"] in only]
    relevant = _relevant_ranges(retrieval_eval)
    baseline = _baseline_hit5(retrieval_results)
    results = {"llm": llm.label, "judge": judge.label if judge else None, "questions": {}}

    for q in questions:
        log(f"\n== {q['qid']}: {q['question']}")
        try:
            checked = answer_question(q["question"], llm, registry, ctx, judge, limits)
        except QuotaExhausted as e:
            log(f"   stopped: {e}")
            results["stopped"] = str(e)
            break
        except LLMError as e:  # e.g. model overloaded after all retries: record it, try the next question
            log(f"   failed: {e}")
            results["questions"][q["qid"]] = {"status": "error", "error": str(e)}
            continue
        row = checked.to_dict()
        rel = relevant.get(q["qid"])
        if rel:
            row["right_code"] = any(c.exists and c.path == p and c.start <= e and c.end >= s
                                    for c in checked.citations for p, s, e in rel)
        row["baseline_hit5"] = baseline.get(q["qid"])
        if judge:
            try:
                row["grade"] = grade_answer(q["question"], checked.result.answer, q, judge)
            except Exception as e:  # a failed grade shouldn't lose the answer
                row["grade"] = {"verdict": "ungraded", "error": str(e)}
        results["questions"][q["qid"]] = row
        n_c = len(checked.citations)
        log(f"   status={row['status']} stop={row['stop_reason']} rounds={row['tool_rounds']} "
            f"requests={row['requests']} (+{row['cache_hits']} cached) citations={n_c} "
            f"right_code={row.get('right_code')} grade={row.get('grade', {}).get('verdict')}")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    results["llm_stats"] = vars(llm.stats)
    results["judge_stats"] = vars(judge.stats) if judge else None
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results
