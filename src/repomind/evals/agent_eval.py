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

NOT_RUN = "not_run"  # status for questions the agent never answered (model errors, quota)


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

    def not_run(qid: str, reason: str, detail: str) -> None:
        # The agent never produced an answer (model failure or quota), so the question
        # says nothing about the agent: keep it out of the scores instead of grading it "wrong".
        results["questions"][qid] = {"status": NOT_RUN, "reason": reason, "detail": detail}
        log(f"   not_run ({reason}): {detail}")

    for i, q in enumerate(questions):
        log(f"\n== {q['qid']}: {q['question']}")
        try:
            checked = answer_question(q["question"], llm, registry, ctx, judge, limits)
        except QuotaExhausted as e:
            stopped = str(e)
        except LLMError as e:  # e.g. model overloaded after all retries: record it, try the next question
            not_run(q["qid"], "error", str(e))
            continue
        else:
            stopped = checked.result.answer if checked.result.stop_reason == "quota" else None
        if stopped:  # daily quota or run budget: every later question would fail the same way
            results["stopped"] = stopped
            not_run(q["qid"], "quota", stopped)
            for rest in questions[i + 1:]:
                results["questions"][rest["qid"]] = {"status": NOT_RUN, "reason": "quota", "detail": stopped}
            if questions[i + 1:]:
                log(f"\n   skipped {len(questions) - i - 1} remaining question(s): quota")
            break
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

    results["summary"] = summarize(results["questions"], total=len(questions))
    results["llm_stats"] = vars(llm.stats)
    results["judge_stats"] = vars(judge.stats) if judge else None
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def summarize(rows: dict[str, dict], total: int) -> dict:
    """Scores over the questions the agent actually answered; not_run ones are only counted."""
    answered = [r for r in rows.values() if r.get("status") != NOT_RUN]
    verdicts = [r.get("grade", {}).get("verdict", "ungraded") for r in answered]
    with_code = [r["right_code"] for r in answered if r.get("right_code") is not None]
    return {
        "total": total,
        "answered": len(answered),
        "not_run": {reason: sum(r.get("reason") == reason for r in rows.values() if r.get("status") == NOT_RUN)
                    for reason in ("error", "quota")},
        "grades": {v: verdicts.count(v) for v in ("correct", "partial", "wrong", "ungraded")},
        "right_code": {"hits": sum(with_code), "of": len(with_code)},
    }


def format_summary(s: dict) -> str:
    g, rc = s["grades"], s["right_code"]
    lines = [f"Answered {s['answered']} of {s['total']} "
             f"(not run: {s['not_run']['error']} model errors, {s['not_run']['quota']} quota)"]
    if s["answered"]:
        lines.append(f"Scores over the {s['answered']} answered: correct {g['correct']}, partial {g['partial']}, "
                     f"wrong {g['wrong']}" + (f", ungraded {g['ungraded']}" if g["ungraded"] else "")
                     + f"; right_code {rc['hits']}/{rc['of']}")
    return "\n".join(lines)
