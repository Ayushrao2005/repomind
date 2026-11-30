"""Parse citations out of an answer and check them.

Three checks per citation:
  1. exists     the file is in the repo and the line range is inside it
  2. seen       at least half of the cited lines were actually shown to the agent
                during this run (read_lines output or a search preview). Catches
                citations made up from memory.
  3. supported  an independent model (Groq, not the answering model) reads the
                claim plus the quoted lines and says supported / partial /
                unsupported. See judge.py.

A "claim" is the sentence or bullet a citation appears in.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

_BRACKET = re.compile(r"\[([^\[\]]*?\.[A-Za-z0-9]+:\d+[^\[\]]*)\]")
_LOC = re.compile(r"([\w./\-]+\.[A-Za-z0-9]+):(\d+)(?:\s*[-–]\s*(\d+))?")
_BARE_RANGE = re.compile(r"(\d+)(?:\s*[-–]\s*(\d+))?")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z`*_(\[])")
REFUSAL = re.compile(r"repository does not answer this|does not (?:contain|include|provide|have|offer) (?:a |any )?"
                     r"(?:built-in|native)|no built-in|not (?:found|present) in the repository", re.I)


@dataclass
class Citation:
    path: str
    start: int
    end: int
    exists: bool = False
    seen: bool = False
    support: str | None = None      # supported | partial | unsupported | None (not judged)
    reason: str = ""

    @property
    def loc(self) -> str:
        return f"{self.path}:{self.start}-{self.end}"


@dataclass
class Claim:
    text: str
    citations: list[Citation] = field(default_factory=list)


def extract_claims(answer: str) -> tuple[list[Claim], list[str]]:
    """Returns (claims with citations, uncited sentences that look like factual claims)."""
    claims, uncited = [], []
    for block in answer.splitlines():
        block = block.strip()
        if not block:
            continue
        for sentence in _SENTENCE_SPLIT.split(block):
            cites = []
            for bracket in _BRACKET.findall(sentence):
                path = None
                # "[a.py:1-5, 9-12; b.py:3]": a bare range reuses the last path seen
                for token in re.split(r"[,;]", bracket):
                    token = token.strip()
                    m = _LOC.fullmatch(token)
                    if m:
                        path, start, end = m.group(1).lstrip("./"), int(m.group(2)), m.group(3)
                    elif path and (b := _BARE_RANGE.fullmatch(token)):
                        start, end = int(b.group(1)), b.group(2)
                    else:
                        continue
                    end = int(end) if end else start
                    cites.append(Citation(path, min(start, end), max(start, end)))
            clean = _BRACKET.sub("", sentence).strip(" -*•")
            if cites:
                claims.append(Claim(clean, cites))
            elif _looks_factual(clean):
                uncited.append(clean)
    return claims, uncited


def _looks_factual(s: str) -> bool:
    if len(s) < 25 or s.endswith(":") or s.startswith("#"):
        return False
    return not s.lower().startswith(("general knowledge", "i searched", "searched", "the repository does not answer"))


def check_exists_and_seen(claims: list[Claim], repo_root: Path, seen: dict[str, list]) -> None:
    line_counts: dict[str, int | None] = {}
    for claim in claims:
        for c in claim.citations:
            if c.path not in line_counts:
                f = (repo_root / c.path).resolve()
                ok = repo_root.resolve() in f.parents and f.is_file()
                line_counts[c.path] = len(f.read_text(encoding="utf-8", errors="replace").splitlines()) if ok else None
            total = line_counts[c.path]
            c.exists = total is not None and 1 <= c.start <= c.end <= total
            if not c.exists:
                c.reason = "file not in repo" if total is None else f"lines out of range (file has {total})"
                continue
            shown = set()
            for s, e in seen.get(c.path, []):
                shown.update(range(s, e + 1))
            cited = range(c.start, c.end + 1)
            c.seen = sum(1 for n in cited if n in shown) >= len(cited) / 2
            if not c.seen:
                c.reason = "agent never read these lines"


def quoted_lines(repo_root: Path, c: Citation, max_lines: int = 40, max_chars: int = 2000) -> str:
    lines = (repo_root / c.path).read_text(encoding="utf-8", errors="replace").splitlines()
    out, size = [], 0
    for n in range(c.start, min(c.end, c.start + max_lines - 1) + 1):
        row = f"{n}| {lines[n - 1]}"
        if size + len(row) > max_chars:
            out.append("... (truncated)")
            break
        out.append(row)
        size += len(row) + 1
    return "\n".join(out)
