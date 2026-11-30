"""The interface every language chunker implements.

Adding a language (e.g. TypeScript) means writing one class with this shape and
registering its file extension in pipeline.py; nothing else changes.
"""

from __future__ import annotations

from typing import Protocol

from repomind.ingest.models import FileChunks


class Chunker(Protocol):
    language: str

    def chunk(self, path: str, source: bytes) -> FileChunks:
        """`path` is repo-relative (forward slashes); `source` is the raw file bytes."""
        ...
