"""The provider-neutral contract every LLM adapter implements.

Messages are kept in our own simple format, so the agent loop never touches a
provider SDK:

    {"role": "user", "text": "..."}
    {"role": "assistant", "text": "...", "tool_calls": [ToolCall...], "raw": {...}}
    {"role": "tool", "results": [{"id": ..., "name": ..., "content": {...}}]}

`raw` holds the provider's own copy of an assistant turn. Adapters send it back
verbatim on the next request. That matters for Gemini 3+/4: its replies carry
"thought signatures" (encrypted reasoning state) that must be returned unchanged,
or tool calling degrades or fails.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass
class ToolCall:
    id: str
    name: str
    args: dict


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: dict  # JSON Schema (type: object)


@dataclass
class LLMReply:
    text: str
    tool_calls: list[ToolCall]
    raw: dict                     # provider-native assistant turn, JSON-serialisable
    usage: dict = field(default_factory=dict)  # input / output / thinking tokens
    provider: str = ""
    model: str = ""
    finish_reason: str = ""
    cached: bool = False


class LLMProvider(Protocol):
    name: str
    model: str

    def generate(self, system: str, messages: list[dict], tools: list[ToolSpec],
                 max_output_tokens: int, tool_choice: str = "auto") -> LLMReply: ...


# --------------------------------------------------------------------------- #
# Errors the retry layer understands
# --------------------------------------------------------------------------- #


class LLMError(Exception):
    """Non-retryable provider error (bad request, auth, safety block...)."""


class Overloaded(Exception):
    """5xx / 'model overloaded': temporary, retry with backoff."""


class RateLimited(Exception):
    """429. `daily=True` means a per-day quota: waiting seconds won't help."""

    def __init__(self, message: str, retry_after: float | None = None, daily: bool = False,
                 quota: dict | None = None):
        super().__init__(message)
        self.retry_after = retry_after
        self.daily = daily
        self.quota = quota or {}


class QuotaExhausted(Exception):
    """Raised by the client when a daily quota is hit or the run's request budget is spent."""
