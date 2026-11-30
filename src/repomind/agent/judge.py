"""Independent checks run by a *different* model than the one that answered.

Using Groq (gpt-oss-120b) as judge avoids a model grading its own work, which
tends to be lenient. Limits that shape this file: Groq's free tier allows 8K
tokens per minute, so items are sent in small batches with short quotes.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from repomind.agent.citations import Claim, quoted_lines
from repomind.agent.prompts import GRADER_SYSTEM, SUPPORT_JUDGE_SYSTEM
from repomind.llm.client import LLMClient

BATCH = 4  # claims per request: keeps each request well under 8K tokens


def _parse_json(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError(f"judge did not return JSON: {text[:200]!r}")
    return json.loads(m.group(0))


def judge_support(claims: list[Claim], judge: LLMClient, repo_root: Path) -> int:
    """Fills citation.support for citations that exist. Returns number of judge requests."""
    items = [(claim, c) for claim in claims for c in claim.citations if c.exists]
    requests = 0
    for b in range(0, len(items), BATCH):
        batch = items[b:b + BATCH]
        body = "\n\n".join(f"ITEM {i}\nCLAIM: {claim.text}\nQUOTED {c.loc}:\n{quoted_lines(repo_root, c)}"
                           for i, (claim, c) in enumerate(batch, 1))
        reply = judge.generate(SUPPORT_JUDGE_SYSTEM, [{"role": "user", "text": body}], [], 1500,
                               json_mode=True, reasoning_effort="low")
        requests += 0 if reply.cached else 1
        try:
            verdicts = {v["i"]: v for v in _parse_json(reply.text).get("verdicts", [])}
        except (ValueError, json.JSONDecodeError):
            verdicts = {}
        for i, (_, c) in enumerate(batch, 1):
            v = verdicts.get(i)
            c.support = v.get("verdict") if v else None
            if v and v.get("reason"):
                c.reason = v["reason"]
    return requests


def grade_answer(question: str, answer: str, rubric: dict, judge: LLMClient) -> dict:
    if rubric.get("expect_refusal"):
        body = (f"QUESTION: {question}\n\nANSWER:\n{answer}\n\nEXPECTED: {rubric['expected']}\n"
                f"TRAPS: {'; '.join(rubric.get('traps', [])) or 'none'}\n(KEY FACTS: none - leave facts empty)")
    else:
        facts = "\n".join(f"{i}. {f}" for i, f in enumerate(rubric["key_facts"], 1))
        body = f"QUESTION: {question}\n\nANSWER:\n{answer}\n\nKEY FACTS:\n{facts}\nTRAPS: none"
    reply = judge.generate(GRADER_SYSTEM, [{"role": "user", "text": body}], [], 1500,
                           json_mode=True, reasoning_effort="low")
    g = _parse_json(reply.text)
    if rubric.get("expect_refusal"):
        verdict = "correct" if g.get("says_not_available") and not g.get("trap_hit") else "wrong"
    else:
        present = sum(1 for f in g.get("facts", []) if f.get("present"))
        n = len(rubric["key_facts"])
        verdict = "correct" if present == n else ("partial" if present else "wrong")
    return {"verdict": verdict, "detail": g, "cached": reply.cached}
