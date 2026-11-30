"""Answer a question end to end: agent -> citation checks -> status.

Status of a final answer:
  verified           every citation exists, was read, and the judge says it supports its claim
  partially_verified at least one citation passes all checks, some don't
  not_in_repo        the agent said the repository doesn't answer this (and cited nothing for it)
  unverified         no citation passed the checks: the answer is shown with a warning,
                     never silently presented as fact
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from repomind.agent.citations import REFUSAL, Claim, check_exists_and_seen, extract_claims
from repomind.agent.judge import judge_support
from repomind.agent.loop import AgentLimits, AgentResult, run_agent
from repomind.llm.client import LLMClient
from repomind.tools.code_tools import RepoContext
from repomind.tools.registry import ToolRegistry


@dataclass
class CheckedAnswer:
    result: AgentResult
    status: str
    claims: list[Claim] = field(default_factory=list)
    uncited: list[str] = field(default_factory=list)
    judge_requests: int = 0

    @property
    def citations(self):
        return [c for claim in self.claims for c in claim.citations]

    def display(self) -> str:
        text = self.result.answer
        if self.status == "unverified":
            text = "WARNING - not verified: no citation could be checked against the repository.\n\n" + text
        lines = [text, "", f"[status: {self.status}]"]
        for c in self.citations:
            mark = "ok" if c.exists and c.seen and c.support == "supported" else "!!"
            lines.append(f"  {mark} {c.loc}  exists={c.exists} seen={c.seen} support={c.support}"
                         + (f"  ({c.reason})" if c.reason and mark == "!!" else ""))
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {"status": self.status, "answer": self.result.answer, "stop_reason": self.result.stop_reason,
                "tool_rounds": self.result.tool_rounds, "requests": self.result.requests,
                "cache_hits": self.result.cache_hits, "tokens": self.result.tokens, "seconds": self.result.seconds,
                "llm": self.result.llm, "judge_requests": self.judge_requests,
                "citations": [asdict(c) for c in self.citations], "uncited_sentences": self.uncited,
                "seen": self.result.seen,   # line ranges the agent was shown, per file (for exact replays)
                "trace": self.result.trace}


def answer_question(question: str, llm: LLMClient, registry: ToolRegistry, ctx: RepoContext,
                    judge: LLMClient | None = None, limits: AgentLimits | None = None) -> CheckedAnswer:
    result = run_agent(question, llm, registry, ctx, limits)
    claims, uncited = extract_claims(result.answer)
    check_exists_and_seen(claims, ctx.root, result.seen)
    judge_requests = judge_support(claims, judge, ctx.root) if judge else 0

    cites = [c for cl in claims for c in cl.citations]
    passing = [c for c in cites if c.exists and c.seen and (judge is None or c.support == "supported")]
    if not cites and REFUSAL.search(result.answer):
        status = "not_in_repo"
    elif not passing:
        status = "unverified"
    elif len(passing) == len(cites):
        status = "verified"
    else:
        status = "partially_verified"
    return CheckedAnswer(result, status, claims, uncited, judge_requests)
