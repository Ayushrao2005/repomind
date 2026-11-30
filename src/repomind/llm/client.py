"""LLMClient: wraps a provider with pacing, retries, caching and quota accounting.

What happens on every `generate()` call:

  1. Cache lookup (if enabled). The key is a SHA-256 of everything that affects
     the answer: provider, model, system prompt, messages, tools, settings.
     A hit returns the stored reply and costs zero requests.
  2. Budget check: refuse if this run already used `max_requests` real requests.
  3. Pacing: wait so requests are at least `min_interval` seconds apart. Cheaper
     than hitting 429s.
  4. Call the provider, with retries:
       - Overloaded (5xx):              wait 5, 10, 20... s (+ jitter), retry
       - RateLimited per minute (429):  wait what the server says, retry
       - RateLimited per DAY (429):     no retry; record the limit we learned,
                                        raise QuotaExhausted
  5. Log the request (data/llm/usage.jsonl) and store it in the cache.

Free-tier limits Google doesn't publish are learned from 429 details and kept in
data/llm/limits.json.
"""

from __future__ import annotations

import hashlib
import json
import random
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from repomind.llm.base import (LLMError, LLMProvider, LLMReply, Overloaded, QuotaExhausted,
                               RateLimited, ToolCall, ToolSpec)

PACIFIC = ZoneInfo("America/Los_Angeles")  # Gemini daily quotas reset at midnight Pacific


@dataclass
class RetryPolicy:
    max_attempts: int = 4
    base_delay: float = 5.0
    max_delay: float = 60.0


@dataclass
class RunStats:
    requests: int = 0        # real (billable-to-quota) requests that succeeded
    cache_hits: int = 0
    failed_attempts: int = 0  # 429/5xx attempts (normally not counted against quota)
    input_tokens: int = 0
    output_tokens: int = 0
    thinking_tokens: int = 0
    waited_seconds: float = 0.0


class LLMClient:
    def __init__(self, provider: LLMProvider, state_dir: Path = Path("data/llm"),
                 use_cache: bool = False, max_requests: int | None = None,
                 min_interval: float = 4.0, retry: RetryPolicy | None = None, log=print):
        self.provider = provider
        self.state_dir = state_dir
        self.use_cache = use_cache
        self.max_requests = max_requests
        self.min_interval = min_interval
        self.retry = retry or RetryPolicy()
        self.log = log
        self.stats = RunStats()
        self._last_request = 0.0
        (state_dir / "cache").mkdir(parents=True, exist_ok=True)

    @property
    def label(self) -> str:
        return f"{self.provider.name}:{self.provider.model}"

    def generate(self, system: str, messages: list[dict], tools: list[ToolSpec],
                 max_output_tokens: int = 4096, **extra) -> LLMReply:
        key = _cache_key(self.label, system, messages, tools, max_output_tokens, extra)
        cache_file = self.state_dir / "cache" / f"{key}.json"
        if self.use_cache and cache_file.exists():
            self.stats.cache_hits += 1
            return _reply_from_json(json.loads(cache_file.read_text(encoding="utf-8")))

        if self.max_requests is not None and self.stats.requests >= self.max_requests:
            raise QuotaExhausted(f"run budget of {self.max_requests} requests used up")

        reply = self._call_with_retries(system, messages, tools, max_output_tokens, extra)
        self.stats.requests += 1
        for k, attr in (("input", "input_tokens"), ("output", "output_tokens"), ("thinking", "thinking_tokens")):
            setattr(self.stats, attr, getattr(self.stats, attr) + reply.usage.get(k, 0))
        self._log_usage(reply)
        if self.use_cache:
            cache_file.write_text(json.dumps(_reply_to_json(reply)), encoding="utf-8")
        return reply

    def _call_with_retries(self, system, messages, tools, max_output_tokens, extra) -> LLMReply:
        for attempt in range(1, self.retry.max_attempts + 1):
            self._pace()
            try:
                return self.provider.generate(system, messages, tools, max_output_tokens, **extra)
            except RateLimited as e:
                self.stats.failed_attempts += 1
                if e.quota:
                    self._record_limit(e)
                if e.daily:
                    raise QuotaExhausted(f"daily quota hit for {self.label}: {e.quota}") from None
                wait = e.retry_after or self._backoff(attempt)
                self.log(f"  [{self.label}] 429 rate limited; waiting {wait:.0f}s (attempt {attempt})")
            except Overloaded as e:
                self.stats.failed_attempts += 1
                wait = self._backoff(attempt)
                self.log(f"  [{self.label}] overloaded ({str(e)[:60]}); waiting {wait:.0f}s (attempt {attempt})")
            if attempt == self.retry.max_attempts:
                raise LLMError(f"{self.label}: still failing after {attempt} attempts")
            self._sleep(wait)
        raise AssertionError("unreachable")

    def _backoff(self, attempt: int) -> float:
        return min(self.retry.max_delay, self.retry.base_delay * 2 ** (attempt - 1)) + random.uniform(0, 1)

    def _pace(self) -> None:
        gap = time.monotonic() - self._last_request
        if gap < self.min_interval:
            self._sleep(self.min_interval - gap)
        self._last_request = time.monotonic()

    def _sleep(self, seconds: float) -> None:
        self.stats.waited_seconds += seconds
        time.sleep(seconds)

    # -- persistence --------------------------------------------------------- #

    def _log_usage(self, reply: LLMReply) -> None:
        now = datetime.now(timezone.utc)
        row = {"ts": now.isoformat(timespec="seconds"), "pacific_date": now.astimezone(PACIFIC).date().isoformat(),
               "llm": self.label, **reply.usage}
        with (self.state_dir / "usage.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")

    def _record_limit(self, e: RateLimited) -> None:
        path = self.state_dir / "limits.json"
        limits = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        limits.setdefault(self.label, {})[e.quota.get("quota_id") or "unknown"] = {
            **e.quota, "seen_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        path.write_text(json.dumps(limits, indent=2), encoding="utf-8")

    def requests_today(self) -> int:
        """Real requests logged today (Pacific date) for this provider:model."""
        path = self.state_dir / "usage.jsonl"
        if not path.exists():
            return 0
        today = datetime.now(PACIFIC).date().isoformat()
        return sum(1 for line in path.open(encoding="utf-8")
                   if (r := json.loads(line))["llm"] == self.label and r["pacific_date"] == today)


# --------------------------------------------------------------------------- #
# Cache helpers
# --------------------------------------------------------------------------- #


def _jsonable(obj):
    if isinstance(obj, ToolCall):
        return asdict(obj)
    if isinstance(obj, ToolSpec):
        return asdict(obj)
    raise TypeError(type(obj))


def _cache_key(label, system, messages, tools, max_output_tokens, extra) -> str:
    payload = json.dumps({"llm": label, "system": system, "messages": messages, "tools": tools,
                          "max_output_tokens": max_output_tokens, "extra": extra},
                         sort_keys=True, default=_jsonable)
    return hashlib.sha256(payload.encode()).hexdigest()


def _reply_to_json(r: LLMReply) -> dict:
    d = asdict(r)
    d["tool_calls"] = [asdict(c) for c in r.tool_calls]
    return d


def _reply_from_json(d: dict) -> LLMReply:
    d = dict(d)
    d["tool_calls"] = [ToolCall(**c) for c in d["tool_calls"]]
    d["cached"] = True
    return LLMReply(**d)
