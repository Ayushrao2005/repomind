"""Groq adapter (OpenAI-style chat.completions with `tools`).

Free-tier facts that shape this adapter (console.groq.com/docs/rate-limits):
gpt-oss-120b: 30 requests/min, 1K/day, 8K tokens/min, 200K tokens/day.
8K tokens/min means one request larger than ~8K tokens can never succeed, so
callers must keep Groq requests small (the citation judge sends short snippets).

On 429 Groq sends `retry-after` (seconds) and x-ratelimit-* headers; the
"requests" headers refer to the per-DAY limit, the "tokens" ones to per-minute.
"""

from __future__ import annotations

import json

import groq

from repomind.llm.base import LLMError, LLMReply, Overloaded, RateLimited, ToolCall, ToolSpec


class GroqProvider:
    name = "groq"

    def __init__(self, model: str, api_key: str):
        self.model = model
        self._client = groq.Groq(api_key=api_key, max_retries=0)  # our retry layer decides
        self.last_headers: dict = {}

    def generate(self, system: str, messages: list[dict], tools: list[ToolSpec],
                 max_output_tokens: int, tool_choice: str = "auto", json_mode: bool = False,
                 reasoning_effort: str | None = None) -> LLMReply:
        kwargs = dict(model=self.model, messages=self._to_messages(system, messages),
                      max_completion_tokens=max_output_tokens)
        if tools:
            kwargs["tools"] = [{"type": "function", "function": {
                "name": t.name, "description": t.description, "parameters": t.parameters}} for t in tools]
            kwargs["tool_choice"] = tool_choice
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        if reasoning_effort:
            kwargs["reasoning_effort"] = reasoning_effort  # gpt-oss: low/medium/high; reasoning tokens count toward TPM
        try:
            raw_resp = self._client.chat.completions.with_raw_response.create(**kwargs)
        except groq.RateLimitError as e:
            h = e.response.headers
            retry_after = float(h.get("retry-after", 0) or 0) or None
            daily = h.get("x-ratelimit-remaining-requests") == "0"
            raise RateLimited(f"429: {e.message}", retry_after=retry_after, daily=daily,
                              quota={"limit_requests_per_day": h.get("x-ratelimit-limit-requests"),
                                     "limit_tokens_per_minute": h.get("x-ratelimit-limit-tokens")}) from None
        except groq.InternalServerError as e:
            raise Overloaded(str(e)) from None
        except groq.APIStatusError as e:
            if e.status_code in (502, 503, 504):
                raise Overloaded(str(e)) from None
            raise LLMError(f"{e.status_code}: {e.message}") from None
        self.last_headers = {k: v for k, v in raw_resp.headers.items() if k.startswith("x-ratelimit")}
        resp = raw_resp.parse()
        msg = resp.choices[0].message
        calls = []
        for c in msg.tool_calls or []:
            try:
                args = json.loads(c.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {"_unparseable_arguments": c.function.arguments}
            calls.append(ToolCall(id=c.id, name=c.function.name, args=args))
        raw_msg = {"role": "assistant", "content": msg.content or ""}
        if msg.tool_calls:
            raw_msg["tool_calls"] = [{"id": c.id, "type": "function", "function": {
                "name": c.function.name, "arguments": c.function.arguments}} for c in msg.tool_calls]
        u = resp.usage
        return LLMReply(
            text=(msg.content or "").strip(), tool_calls=calls,
            raw={"provider": self.name, "message": raw_msg},
            usage={"input": u.prompt_tokens, "output": u.completion_tokens, "thinking": 0} if u else {},
            provider=self.name, model=self.model, finish_reason=resp.choices[0].finish_reason or "",
        )

    def _to_messages(self, system: str, messages: list[dict]) -> list[dict]:
        out = [{"role": "system", "content": system}]
        for m in messages:
            if m["role"] == "user":
                out.append({"role": "user", "content": m["text"]})
            elif m["role"] == "assistant":
                raw = m.get("raw") or {}
                if raw.get("provider") == self.name:
                    out.append(raw["message"])
                else:
                    msg = {"role": "assistant", "content": m.get("text") or ""}
                    if m.get("tool_calls"):
                        msg["tool_calls"] = [{"id": c.id, "type": "function", "function": {
                            "name": c.name, "arguments": json.dumps(c.args)}} for c in m["tool_calls"]]
                    out.append(msg)
            elif m["role"] == "tool":
                for r in m["results"]:
                    out.append({"role": "tool", "tool_call_id": r["id"], "name": r["name"],
                                "content": json.dumps(r["content"], ensure_ascii=False)})
        return out
