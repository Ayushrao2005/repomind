"""Gemini adapter (google-genai SDK, generate_content with function declarations).

We disable the SDK's *automatic* function calling: the SDK would otherwise run
Python functions for us in a hidden loop. RepoMind runs its own loop so every
step is visible.

Rate-limit detection: a 429 from Gemini carries structured details:
  - RetryInfo.retryDelay  -> how long to wait
  - QuotaFailure.violations[].quotaId / quotaValue -> WHICH limit was hit
    (e.g. "...PerDay..." with value "250"). That is how we learn the free-tier
    limits the docs don't publish.
"""

from __future__ import annotations

import re

from google import genai
from google.genai import errors, types

from repomind.llm.base import LLMError, LLMReply, Overloaded, RateLimited, ToolCall, ToolSpec


class GeminiProvider:
    name = "gemini"

    def __init__(self, model: str, api_key: str):
        self.model = model
        self._client = genai.Client(api_key=api_key)

    # -- request ------------------------------------------------------------- #

    def generate(self, system: str, messages: list[dict], tools: list[ToolSpec],
                 max_output_tokens: int, tool_choice: str = "auto") -> LLMReply:
        config = types.GenerateContentConfig(
            system_instruction=system,
            max_output_tokens=max_output_tokens,
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            tools=[types.Tool(function_declarations=[
                types.FunctionDeclaration(name=t.name, description=t.description,
                                          parameters_json_schema=t.parameters)
                for t in tools])] if tools else None,
            # "none": tools stay declared (the history contains tool calls) but the
            # model must answer in text. Used for the loop's final, forced answer.
            tool_config=types.ToolConfig(function_calling_config=types.FunctionCallingConfig(mode="NONE"))
            if tools and tool_choice == "none" else None,
        )
        try:
            resp = self._client.models.generate_content(
                model=self.model, contents=self._to_contents(messages), config=config)
        except errors.APIError as e:
            raise _translate(e) from None
        return self._parse(resp)

    def _to_contents(self, messages: list[dict]) -> list[types.Content]:
        out: list[types.Content] = []
        for m in messages:
            if m["role"] == "user":
                out.append(types.Content(role="user", parts=[types.Part(text=m["text"])]))
            elif m["role"] == "assistant":
                raw = m.get("raw") or {}
                if raw.get("provider") == self.name:
                    # Replay exactly what the model sent, thought signatures included.
                    out.append(types.Content.model_validate(raw["content"]))
                else:
                    parts = [types.Part(text=m["text"])] if m.get("text") else []
                    parts += [types.Part(function_call=types.FunctionCall(id=c.id, name=c.name, args=c.args))
                              for c in m.get("tool_calls", [])]
                    out.append(types.Content(role="model", parts=parts))
            elif m["role"] == "tool":
                out.append(types.Content(role="user", parts=[
                    types.Part(function_response=types.FunctionResponse(
                        id=r["id"], name=r["name"], response=r["content"]))
                    for r in m["results"]]))
        return out

    # -- response ------------------------------------------------------------ #

    def _parse(self, resp) -> LLMReply:
        cands = resp.candidates or []
        if not cands or cands[0].content is None:
            reason = getattr(resp.prompt_feedback, "block_reason", None) if resp.prompt_feedback else None
            raise LLMError(f"Gemini returned no content (block_reason={reason})")
        content = cands[0].content
        text_parts, calls = [], []
        for i, part in enumerate(content.parts or []):
            if part.function_call is not None:
                fc = part.function_call
                calls.append(ToolCall(id=fc.id or f"call_{i}", name=fc.name, args=dict(fc.args or {})))
            elif part.text and not part.thought:
                text_parts.append(part.text)
        u = resp.usage_metadata
        return LLMReply(
            text="".join(text_parts).strip(),
            tool_calls=calls,
            raw={"provider": self.name, "content": content.model_dump(mode="json", exclude_none=True)},
            usage={"input": u.prompt_token_count or 0, "output": u.candidates_token_count or 0,
                   "thinking": getattr(u, "thoughts_token_count", 0) or 0} if u else {},
            provider=self.name, model=self.model,
            finish_reason=str(cands[0].finish_reason or ""),
        )


def _translate(e: errors.APIError) -> Exception:
    msg = f"{e.code} {e.status}: {e.message}"
    if e.code == 429:
        retry_after, quota = None, {}
        details = ((e.details or {}).get("error", {}) if isinstance(e.details, dict) else {}).get("details", [])
        for d in details or []:
            kind = d.get("@type", "")
            if kind.endswith("RetryInfo"):
                m = re.match(r"([\d.]+)s", d.get("retryDelay", ""))
                retry_after = float(m.group(1)) if m else None
            elif kind.endswith("QuotaFailure"):
                for v in d.get("violations", []):
                    quota = {"quota_id": v.get("quotaId"), "limit": v.get("quotaValue"),
                             "metric": v.get("quotaMetric")}
        daily = "PerDay" in (quota.get("quota_id") or "")
        return RateLimited(msg, retry_after=retry_after, daily=daily, quota=quota)
    if e.code in (500, 502, 503, 504):
        return Overloaded(msg)
    return LLMError(msg)
