"""Markdown chunker: one chunk per heading section.

- Headings inside fenced code blocks (``` / ~~~) are ignored, so a `# comment`
  in a Python example doesn't start a new section.
- A heading with no body of its own (immediately followed by a sub-heading) is
  merged into the next section rather than emitted as an empty chunk.
- `qualified_name` is the heading path, e.g. "Dependencies > Classes as Dependencies".
- mkdocs anchors like `{ #first-steps }` are stripped from titles.
- FastAPI-style include directives `{* ../../docs_src/x.py *}` are recorded in
  `references` (raw here; the pipeline resolves them to repo paths). This links a
  doc section to the example code it shows.
"""

from __future__ import annotations

import posixpath
import re

from repomind.ingest.models import Chunk, FileChunks
from repomind.ingest.source import SourceText
from repomind.ingest.splitting import split_range

_HEADING = re.compile(r"^(#{1,6})[ \t]+(.+?)[ \t]*#*[ \t]*$")
_ANCHOR = re.compile(r"\s*\{\s*#[^}]*\}\s*$")
_FENCE = re.compile(r"^\s*(`{3,}|~{3,})")
_INCLUDE = re.compile(r"\{\*\s*([^\s*]+)")


class MarkdownChunker:
    language = "markdown"

    def __init__(self, max_chars: int = 6000):
        self.max_chars = max_chars

    def chunk(self, path: str, source: bytes) -> FileChunks:
        src = SourceText(source)
        headings, break_cost = _scan(src)
        sections = _sections(src, headings, posixpath.splitext(posixpath.basename(path))[0])

        chunks: list[Chunk] = []
        for start, end, titles in sections:
            trimmed = src.trim(start, end)
            if trimmed is None:
                continue
            start, end = trimmed
            if src.size(start, end) <= self.max_chars:
                ranges = [(start, end)]
            else:
                ranges = [r for s, e in split_range(src.line_lengths, start, end, self.max_chars, break_cost)
                          if (r := src.trim(s, e))]
            for i, (s, e) in enumerate(ranges):
                text = src.slice(s, e)
                chunks.append(
                    Chunk(
                        path=path,
                        language="markdown",
                        type="doc_section",
                        symbol=titles[-1],
                        qualified_name=" > ".join(titles),
                        parent=" > ".join(titles[:-1]) or None,
                        start_line=s,
                        end_line=e,
                        part=i + 1,
                        num_parts=len(ranges),
                        references=list(dict.fromkeys(_INCLUDE.findall(text))),
                        text=text,
                    )
                )
        return FileChunks(chunks=chunks)


def _scan(src: SourceText) -> tuple[list[tuple[int, int, str]], dict[int, float]]:
    """Find headings (outside code fences) and good split points."""
    headings: list[tuple[int, int, str]] = []
    cost: dict[int, float] = {}
    fence: str | None = None
    prev_blank = True
    for ln in range(1, src.n + 1):
        line = src.line(ln)
        m = _FENCE.match(line)
        if fence:
            if m and m.group(1)[0] == fence[0] and len(m.group(1)) >= len(fence):
                fence = None
            elif prev_blank and line.strip():
                cost[ln] = 3  # paragraph inside a code block: acceptable, not ideal
        elif m:
            fence = m.group(1)
            cost[ln] = 1
        elif h := _HEADING.match(line):
            headings.append((ln, len(h.group(1)), _ANCHOR.sub("", h.group(2)).strip()))
        elif prev_blank and line.strip():
            cost[ln] = 1  # start of a paragraph
        prev_blank = not line.strip()
    return headings, cost


def _sections(src: SourceText, headings, default_title: str) -> list[tuple[int, int, list[str]]]:
    raw: list[tuple[int, int, list[str], bool]] = []  # (start, end, titles, is_heading)
    first = headings[0][0] if headings else src.n + 1
    if first > 1:
        raw.append((1, first - 1, [default_title], False))
    stack: list[tuple[int, str]] = []
    for i, (ln, level, title) in enumerate(headings):
        end = headings[i + 1][0] - 1 if i + 1 < len(headings) else src.n
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, title))
        raw.append((ln, end, [t for _, t in stack], True))

    out: list[tuple[int, int, list[str]]] = []
    pending: int | None = None
    for idx, (s, e, titles, is_heading) in enumerate(raw):
        body_start = s + 1 if is_heading else s
        has_body = any(not src.is_blank(k) for k in range(body_start, e + 1))
        if is_heading and not has_body and idx + 1 < len(raw):
            pending = pending or s  # fold this bare heading into the next section
            continue
        out.append((pending or s, e, titles))
        pending = None
    return out
