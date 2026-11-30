"""The Chunk record: one retrievable unit plus everything needed to cite it."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass(kw_only=True)
class Chunk:
    # Filled in by the pipeline after chunking.
    id: str = ""
    repo: str = ""
    commit: str = ""

    # Where it lives.
    path: str                      # repo-relative, forward slashes
    language: str                  # "python" | "markdown"
    role: str = ""                 # source | test | example | script | docs | other

    # What it is.
    type: str                      # function | method | class_skeleton | class_attributes | module | doc_section
    symbol: str                    # short name, e.g. "post"
    qualified_name: str            # e.g. "APIRouter.post" or "Tutorial > Dependencies"
    parent: str | None = None      # enclosing class / heading path

    # Citation range: 1-based, inclusive. For every type except class_skeleton,
    # `text` is exactly these source lines.
    start_line: int
    end_line: int
    part: int = 1                  # oversized symbols are split into parts
    num_parts: int = 1

    signature: str | None = None
    docstring: str | None = None
    decorators: list[str] = field(default_factory=list)
    references: list[str] = field(default_factory=list)  # docs -> docs_src includes

    token_estimate: int = 0
    content_hash: str = ""
    near_duplicate_of: str | None = None
    near_duplicate_score: float | None = None

    text: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class FileChunks:
    """What a chunker returns for one file."""

    chunks: list[Chunk]
    warnings: list[str] = field(default_factory=list)
