"""The agent loop: our own, ~60 lines, no framework.

    messages = [question]
    for step in 1..max_steps:
        reply = llm(messages, tools)            # one request
        if reply has no tool calls: done        # stop 1: the model answered
        run the tool calls, append the results
        stop if the same calls repeat           # stop 2: loop guard
        stop if over the token budget           # stop 3: token budget
    (falling out of the loop)                   # stop 4: max steps
    if stopped by 2/3/4: one last request with tools disabled -> forced answer

Every request, tool call and result is recorded in `trace`, so a run can be
inspected step by step.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

from repomind.agent.prompts import AGENT_SYSTEM, FORCE_FINAL
from repomind.llm.base import QuotaExhausted
from repomind.llm.client import LLMClient
from repomind.tools.code_tools import RepoContext
from repomind.tools.registry import ToolRegistry


@dataclass
class AgentLimits:
    max_steps: int = 4            # tool rounds; requests per question <= max_steps + 1
    token_budget: int = 120_000   # input + output + thinking, summed over the run
    max_output_tokens: int = 4096


@dataclass
class AgentResult:
    question: str
    answer: str
    stop_reason: str              # answered | max_steps | token_budget | loop_guard | quota
    tool_rounds: int
    trace: list[dict] = field(default_factory=list)
    requests: int = 0
    cache_hits: int = 0
    tokens: int = 0
    seconds: float = 0.0
    llm: str = ""
    seen: dict = field(default_factory=dict)


def _clip(obj, max_str: int = 4000, max_items: int = 15):
    """Shrink a tool result for storage in the trace: long strings and lists are cut, marked with '…'."""
    if isinstance(obj, str):
        return obj if len(obj) <= max_str else obj[:max_str] + "…"
    if isinstance(obj, list):
        out = [_clip(x, max_str, max_items) for x in obj[:max_items]]
        return out + ["…"] if len(obj) > max_items else out
    if isinstance(obj, dict):
        return {k: _clip(v, max_str, max_items) for k, v in obj.items()}
    return obj


def run_agent(question: str, llm: LLMClient, registry: ToolRegistry, ctx: RepoContext,
              limits: AgentLimits | None = None) -> AgentResult:
    limits = limits or AgentLimits()
    ctx.reset_seen()
    system = AGENT_SYSTEM.format(repo=ctx.name, commit=ctx.commit[:7], not_answered="The repository does not answer this.")
    messages: list[dict] = [{"role": "user", "text": question}]
    tools = registry.specs()
    trace: list[dict] = []
    start_requests, start_hits = llm.stats.requests, llm.stats.cache_hits
    t0, tokens, rounds, answer, stop = time.perf_counter(), 0, 0, "", None
    previous_calls = None

    try:
        for _ in range(limits.max_steps):
            reply = llm.generate(system, messages, tools, limits.max_output_tokens)
            tokens += sum(reply.usage.get(k, 0) for k in ("input", "output", "thinking"))
            messages.append({"role": "assistant", "text": reply.text, "tool_calls": reply.tool_calls, "raw": reply.raw})
            if not reply.tool_calls:
                answer, stop = reply.text, "answered"
                trace.append({"type": "answer", "text": reply.text, "usage": reply.usage, "cached": reply.cached})
                break

            rounds += 1
            results = []
            for call in reply.tool_calls:
                seen_before = {p: len(r) for p, r in ctx.seen.items()}
                result = registry.call(call.name, call.args)
                results.append({"id": call.id, "name": call.name, "content": result})
                trace.append({"type": "tool", "round": rounds, "name": call.name, "args": call.args,
                              "result_chars": len(json.dumps(result)), "error": result.get("error"),
                              "thought_text": reply.text or None, "cached": reply.cached,
                              # What the tool returned (clipped) and which line ranges it showed,
                              # so a run can be replayed exactly later without re-running tools.
                              "result": _clip(result),
                              "seen_added": {p: [list(x) for x in r[seen_before.get(p, 0):]]
                                             for p, r in ctx.seen.items() if len(r) > seen_before.get(p, 0)}})
            messages.append({"role": "tool", "results": results})

            calls_now = json.dumps([[c.name, c.args] for c in reply.tool_calls], sort_keys=True)
            if calls_now == previous_calls:
                stop = "loop_guard"
                break
            previous_calls = calls_now
            if tokens > limits.token_budget:
                stop = "token_budget"
                break
        else:
            stop = "max_steps"

        if stop != "answered":
            messages.append({"role": "user", "text": FORCE_FINAL})
            reply = llm.generate(system, messages, tools, limits.max_output_tokens, tool_choice="none")
            tokens += sum(reply.usage.get(k, 0) for k in ("input", "output", "thinking"))
            answer = reply.text
            trace.append({"type": "forced_answer", "after": stop, "text": reply.text, "cached": reply.cached})
    except QuotaExhausted as e:
        stop = "quota"
        answer = answer or f"[stopped: {e}]"

    return AgentResult(
        question=question, answer=answer, stop_reason=stop, tool_rounds=rounds, trace=trace,
        requests=llm.stats.requests - start_requests, cache_hits=llm.stats.cache_hits - start_hits,
        tokens=tokens, seconds=round(time.perf_counter() - t0, 1), llm=llm.label,
        seen={p: list(r) for p, r in ctx.seen.items()},
    )
