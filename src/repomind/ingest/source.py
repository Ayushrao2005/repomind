"""Line-oriented view of a source file.

Line numbers are the backbone of citations, so all line handling goes through
this one class. Notably it normalises CRLF: git on Windows checks files out with
\\r\\n, and we never want a stray \\r in chunk text or an off-by-one from it.
"""

from __future__ import annotations


class SourceText:
    def __init__(self, raw: bytes):
        self.raw = raw
        byte_lines = raw.split(b"\n")
        self.byte_lines = [b[:-1] if b.endswith(b"\r") else b for b in byte_lines]
        self.lines = [b.decode("utf-8", errors="replace") for b in self.byte_lines]
        if self.lines and self.lines[0].startswith("﻿"):
            self.lines[0] = self.lines[0][1:]
        self.n = len(self.lines)
        # line_lengths[i] = chars in line i (1-based) incl. newline; index 0 unused.
        self.line_lengths = [0] + [len(line) + 1 for line in self.lines]

    def line(self, n: int) -> str:
        return self.lines[n - 1]

    def slice(self, start: int, end: int) -> str:
        """Lines start..end, 1-based inclusive."""
        return "\n".join(self.lines[start - 1 : end])

    def is_blank(self, n: int) -> bool:
        return not self.lines[n - 1].strip()

    def indent_bytes(self, row0: int) -> int:
        """Byte column of the first non-whitespace char on a 0-based row."""
        b = self.byte_lines[row0]
        return len(b) - len(b.lstrip(b" \t"))

    def size(self, start: int, end: int) -> int:
        return sum(self.line_lengths[start : end + 1])

    def trim(self, start: int, end: int) -> tuple[int, int] | None:
        """Drop blank lines at both ends; None if nothing but blanks."""
        while start <= end and self.is_blank(start):
            start += 1
        while end >= start and self.is_blank(end):
            end -= 1
        return (start, end) if start <= end else None
