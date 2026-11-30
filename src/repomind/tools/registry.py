"""A tiny tool registry, shared by the agent loop now and the MCP server later.

Each tool is: name + description + JSON Schema for its arguments + a plain Python
function returning JSON-serialisable data. Nothing here knows about Gemini, Groq
or MCP; adapters convert `specs()` into whatever format they need.

Errors are *returned*, not raised: a bad path or an unknown symbol comes back as
{"error": "..."} so the model can read it and correct itself, instead of the
whole run crashing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from repomind.llm.base import ToolSpec


class ToolError(Exception):
    """Raised by tool functions for problems the caller (model) should see and fix."""


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict
    fn: Callable[..., dict]


class ToolRegistry:
    def __init__(self, tools: list[Tool]):
        self.tools = {t.name: t for t in tools}

    def specs(self) -> list[ToolSpec]:
        return [ToolSpec(t.name, t.description, t.parameters) for t in self.tools.values()]

    def call(self, name: str, args: dict) -> dict:
        tool = self.tools.get(name)
        if tool is None:
            return {"error": f"unknown tool {name!r}; available: {sorted(self.tools)}"}
        props = tool.parameters.get("properties", {})
        missing = [p for p in tool.parameters.get("required", []) if p not in args]
        if missing:
            return {"error": f"missing required argument(s): {missing}"}
        unknown = [a for a in args if a not in props]
        if unknown:
            return {"error": f"unknown argument(s): {unknown}; expected {sorted(props)}"}
        try:
            clean = {k: _coerce(v, props[k].get("type")) for k, v in args.items()}
            return tool.fn(**clean)
        except ToolError as e:
            return {"error": str(e)}
        except (TypeError, ValueError) as e:
            return {"error": f"bad arguments: {e}"}


def _coerce(value, json_type: str | None):
    """Models sometimes send numbers as strings or floats ("12", 12.0); accept those."""
    if json_type == "integer" and not isinstance(value, bool):
        return int(float(value))
    if json_type == "boolean" and isinstance(value, str):
        return value.strip().lower() in ("true", "1", "yes")
    return value
