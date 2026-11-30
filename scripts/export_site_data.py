"""Export everything the website shows into site/data/ — no number on the site is hand-typed.

    python scripts/export_site_data.py            # writes site/data/site.json + site/data/runs/<qid>.json
    python scripts/export_site_data.py --check    # exit 1 if the committed files are out of date

Inputs (all produced by RepoMind itself):
  data/processed/fastapi/manifest.json                  ingestion stats
  evals/results/retrieval.json                          retrieval scores per config / question group
  evals/results/agent_gemini_gemini-3.5-flash-lite*.json agent runs, both judge gradings, hand grades
  evals/agent.jsonl                                     questions + whether they are "not in repo" traps

Replays: the recorded runs store each tool call's arguments and the SIZE of its output
(`result_chars`), not the output itself. We re-run each call with the same tools on the
same index and repo commit, then verify:
  - per step: reproduced output size == recorded result_chars, else the step is labelled
    "reproduction differs from the original run";
  - per run: each citation's "seen" flag recomputed from the reproduced line ranges must
    equal the recorded flag.
Needs the local data/ directory (index + FastAPI checkout) and loads bge-small for search.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "site" / "data"
RUN_FILE = ROOT / "evals/results/agent_gemini_gemini-3.5-flash-lite.json"
RUN1_FILE = ROOT / "evals/results/agent_gemini_gemini-3.5-flash-lite_grader_v1.json"
HAND_FILE = ROOT / "evals/results/agent_gemini_gemini-3.5-flash-lite_hand_grades.json"
DEFAULT_CONFIG = "hybrid: bm25 + bge-small"
HERO_RUN = "q14"          # fully verified, compact: replayed in the hero terminal
MAX_CODE_LINES = 40

CONFIG_LABELS = {
    "bm25": "BM25",
    "vector: bge-small": "Vector · bge-small",
    "vector: jina-code": "Vector · jina-code",
    "hybrid: bm25 + bge-small": "Hybrid · BM25 + bge-small",
    "hybrid: bm25 + jina-code": "Hybrid · BM25 + jina-code",
    "hybrid: bm25 + jina-code, no role weights / no dup collapse": "Hybrid (jina), no role weights / dedup",
    "bm25, no role weights / no dup collapse": "BM25, no role weights / dedup",
}


def load_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def code_lines(repo_root: Path, path: str, start: int, end: int) -> list[list] | None:
    f = repo_root / path
    if not f.is_file():
        return None
    lines = f.read_text(encoding="utf-8", errors="replace").splitlines()
    if start < 1 or start > len(lines):
        return None
    stop = min(end, len(lines), start + MAX_CODE_LINES - 1)
    return [[n, lines[n - 1]] for n in range(start, stop + 1)]


def overlaps_enough(start: int, end: int, ranges: list[tuple[int, int]]) -> bool:
    """Same rule as agent/citations.py: at least half of the cited lines were shown."""
    shown = set()
    for s, e in ranges:
        shown.update(range(s, e + 1))
    cited = range(start, end + 1)
    return sum(1 for n in cited if n in shown) >= len(cited) / 2


def build() -> dict[str, object]:
    sys.path.insert(0, str(ROOT / "src"))
    from repomind.tools.code_tools import load_repo, make_tools

    manifest = load_json(ROOT / "data/processed/fastapi/manifest.json")
    retrieval = load_json(ROOT / "evals/results/retrieval.json")
    runs = load_json(RUN_FILE)
    runs_v1 = load_json(RUN1_FILE)["questions"]
    hand = load_json(HAND_FILE)["grades"]
    questions = {q["qid"]: q for q in map(json.loads, (ROOT / "evals/agent.jsonl").read_text(encoding="utf-8").splitlines())}

    # ---------------- retrieval ---------------- #
    groups = ["author", "author/exact", "author/conceptual", "user"]
    configs = [{"id": name, "label": CONFIG_LABELS.get(name, name), "default": name == DEFAULT_CONFIG,
                "summary": {g: res["summary"][g] for g in groups}}
               for name, res in retrieval["configs"].items()]
    per_q_hit = {name: {r["qid"]: r["hit@5"] for r in res["per_question"]} for name, res in retrieval["configs"].items()}
    missed_by_all = sorted(q for q in per_q_hit[DEFAULT_CONFIG]
                           if all(per_q_hit[c].get(q, 0) == 0 for c in per_q_hit))

    # ---------------- agent table ---------------- #
    agent_rows, total_cites, passing_cites = [], 0, 0
    for qid, row in runs["questions"].items():
        cites = row["citations"]
        ok = sum(c["exists"] and c["seen"] and c["support"] == "supported" for c in cites)
        total_cites += len(cites)
        passing_cites += ok
        agent_rows.append({
            "qid": qid, "question": questions[qid]["question"], "trap": bool(questions[qid].get("expect_refusal")),
            "missed_by_search": qid in missed_by_all, "search_hit5": per_q_hit[DEFAULT_CONFIG].get(qid),
            "grade": hand[qid]["grade"], "grade_reason": hand[qid]["reason"],
            "judge": [runs_v1[qid]["grade"]["verdict"], row["grade"]["verdict"]],
            "citations": {"total": len(cites), "exists": sum(c["exists"] for c in cites),
                          "seen": sum(c["seen"] for c in cites),
                          "supported": sum(c["support"] == "supported" for c in cites), "passing": ok},
            "tool_rounds": row["tool_rounds"], "requests": row["requests"] + row["cache_hits"],
            "status": row["status"], "stop_reason": row["stop_reason"],
        })
    grades = [r["grade"] for r in agent_rows]
    in_eval_missed = [r for r in agent_rows if r["missed_by_search"]]
    traps = [r for r in agent_rows if r["trap"]]

    # ---------------- replays ---------------- #
    ctx = load_repo("fastapi", ROOT / "data/processed", ROOT / "data/index", ROOT / "data/repos")
    tools = make_tools(ctx)
    run_files: dict[str, dict] = {}
    for qid, row in runs["questions"].items():
        ctx.reset_seen()
        steps = []
        for t in row["trace"]:
            if t["type"] != "tool":
                steps.append({"kind": "answer", "forced": t["type"] == "forced_answer",
                              "after": t.get("after"), "text": t["text"]})
                continue
            before = {p: len(r) for p, r in ctx.seen.items()}
            out = tools.call(t["name"], t["args"])
            size = len(json.dumps(out))
            added = {p: [list(x) for x in r[before.get(p, 0):]] for p, r in ctx.seen.items()
                     if len(r) > before.get(p, 0)}
            steps.append({"kind": "tool", "round": t["round"], "tool": t["name"], "args": t["args"],
                          "error": t.get("error"), "output": out, "seen_added": added,
                          "reproduced": "exact" if size == t["result_chars"] else "differs",
                          "size": {"recorded": t["result_chars"], "reproduced": size}})
        reproduced_seen = {p: [tuple(x) for x in r] for p, r in ctx.seen.items()}
        citations, flag_mismatches = [], 0
        for c in row["citations"]:
            recomputed = c["exists"] and overlaps_enough(c["start"], c["end"], reproduced_seen.get(c["path"], []))
            flag_mismatches += recomputed != c["seen"]
            citations.append({**c, "code": code_lines(ctx.root, c["path"], c["start"], c["end"]) if c["exists"] else None})
        differs = sum(s.get("reproduced") == "differs" for s in steps)
        run_files[qid] = {
            "qid": qid, "question": questions[qid]["question"], "answer": row["answer"], "status": row["status"],
            "stop_reason": row["stop_reason"], "grade": hand[qid], "judge": [runs_v1[qid]["grade"]["verdict"], row["grade"]["verdict"]],
            "steps": steps, "citations": citations,
            "verification": {"steps_differing": differs, "seen_flag_mismatches": flag_mismatches,
                             "exact": differs == 0 and flag_mismatches == 0},
        }

    # Free-tier daily limit learned from Gemini's 429 details (data/llm/limits.json, written by LLMClient)
    limits = load_json(ROOT / "data/llm/limits.json")
    eval_model, eval_limits = next((k, v) for k, v in limits.items() if "hydrogen" in k)
    per_day = next(int(v["limit"]) for q, v in eval_limits.items() if "PerDay" in q)

    roles = manifest["chunks_by_role"]
    site = {
        "quota": {"model": eval_model.split(":", 1)[1], "requests_per_day": per_day},
        "repo": manifest["repo"], "commit": manifest["commit"], "llm": runs["llm"], "judge": runs["judge"],
        "ingestion": {"files": manifest["files_chunked"], "chunks": manifest["chunks_total"],
                      "by_type": manifest["chunks_by_type"], "by_role": roles,
                      "test_share": round(roles.get("test", 0) / manifest["chunks_total"], 3),
                      "near_duplicates": manifest["near_duplicates"]["flagged_chunks"],
                      "split_symbols": manifest["split_symbols"]},
        "retrieval": {"default": DEFAULT_CONFIG, "groups": groups,
                      "group_sizes": {g: configs[0]["summary"][g]["n"] for g in groups},
                      "configs": configs, "missed_by_all": missed_by_all},
        "agent": {"rows": agent_rows,
                  "totals": {"questions": len(agent_rows), "correct": grades.count("correct"),
                             "partial": grades.count("partial"), "wrong": grades.count("wrong"),
                             "citations_total": total_cites, "citations_passing": passing_cites,
                             "requests": sum(r["requests"] for r in agent_rows),
                             "judge_agreement": [sum(r["judge"][i] == r["grade"] for r in agent_rows) for i in (0, 1)]}},
        "hero": {
            "hit5": next(c["summary"]["author"]["hit@5"] for c in configs if c["default"]),
            "hit5_bm25": next(c["summary"]["author"]["hit@5"] for c in configs if c["id"] == "bm25"),
            "recovered": sum(r["grade"] in ("correct", "partial") for r in in_eval_missed),
            "missed_total": len(in_eval_missed),
            "traps_declined": sum(r["grade"] == "correct" for r in traps), "traps_total": len(traps),
            "run": HERO_RUN,
        },
        "runs": [{"qid": q, "question": f["question"], "grade": f["grade"]["grade"],
                  "exact": f["verification"]["exact"]} for q, f in run_files.items()],
    }
    return {"site.json": site, **{f"runs/{q}.json": f for q, f in run_files.items()}}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="fail if committed files differ from a fresh export")
    args = ap.parse_args()
    files = build()
    stale = []
    for rel, data in files.items():
        text = json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n"
        target = OUT / rel
        if args.check:
            if not target.exists() or target.read_text(encoding="utf-8") != text:
                stale.append(rel)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text, encoding="utf-8", newline="\n")
    if args.check:
        print("site data is up to date" if not stale else f"STALE: {stale}")
        return 1 if stale else 0
    site = files["site.json"]
    print(json.dumps({"hero": site["hero"], "agent_totals": site["agent"]["totals"],
                      "missed_by_all": site["retrieval"]["missed_by_all"]}, indent=1))
    for r in files:
        if r.startswith("runs/"):
            v = files[r]["verification"]
            print(f"  {r}: steps differing={v['steps_differing']} seen-flag mismatches={v['seen_flag_mismatches']}")
    print("sizes:", {r: len(json.dumps(d)) // 1024 for r, d in files.items()}, "KB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
