"""Pick a provider from a one-line spec like "gemini:gemini-4-hydrogen".

Keys are read from .env (never printed, never logged). Adding Claude later means
one adapter file plus one entry in PROVIDERS, e.g. "claude:claude-opus-5-5"
reading ANTHROPIC_API_KEY.

Model roles (decided 2026-11-30, see README):
  - DEV_LLM   gemini-3.5-flash-lite: development / debugging runs (`repomind ask`)
  - EVAL_LLM  gemini-4-hydrogen: the scored agent eval only, so scores never mix models.
              Free tier: 20 requests/day per project (learned from a 429).
  - JUDGE_LLM groq gpt-oss-120b: independent citation judge and grader.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import dotenv_values

from repomind.llm.client import RetryPolicy

DEV_LLM = "gemini:gemini-3.5-flash-lite"
EVAL_LLM = "gemini:gemini-4-hydrogen"
JUDGE_LLM = "groq:openai/gpt-oss-120b"

# provider -> (module, class, env var with the key, min seconds between requests, retry policy)
PROVIDERS = {
    # Gemini: failed 503 attempts appear to count against the 20/day quota, so retry
    # little and wait long: 2 retries, after 30 s and 60 s.
    "gemini": ("repomind.llm.gemini", "GeminiProvider", "GEMINI_API_KEY", 4.0,
               RetryPolicy(max_attempts=3, base_delay=30.0, max_delay=60.0)),
    # Groq: 30 requests/min -> keep >= 2 s apart; quick retries are cheap (1K/day).
    "groq": ("repomind.llm.groq", "GroqProvider", "GROQ_API_KEY", 2.5,
             RetryPolicy(max_attempts=4, base_delay=5.0, max_delay=60.0)),
}


def _key(name: str, env_file: Path) -> str:
    value = os.environ.get(name) or dotenv_values(env_file).get(name)
    if not value:
        raise RuntimeError(f"{name} is not set (put it in {env_file})")
    return value


def make_provider(spec: str, env_file: Path = Path(".env")):
    """Returns (provider, min seconds between requests, retry policy)."""
    import importlib

    provider_name, _, model = spec.partition(":")
    if provider_name not in PROVIDERS or not model:
        raise ValueError(f"unknown LLM spec {spec!r}; expected one of {list(PROVIDERS)} as 'provider:model'")
    module, cls, key_name, interval, retry = PROVIDERS[provider_name]
    provider_cls = getattr(importlib.import_module(module), cls)
    return provider_cls(model=model, api_key=_key(key_name, env_file)), interval, retry
