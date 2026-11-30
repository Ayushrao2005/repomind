"""What we index for each chunk, and how text is split into search terms.

index_text(): a one-line header (path, kind, name, signature) + the chunk text.
  - BM25 can then match a file path or a symbol name even if the body never
    repeats it.
  - Embedding models see *what* the code is before *how* it works; if a model
    truncates long input, what gets cut is the end of the body, not the identity.

tokenize(): code-aware terms. Every identifier is kept whole *and* split into its
words, so both `get_request_handler` and "request handler" match it:
    get_request_handler  -> get_request_handler, get, request, handler
    OAuth2PasswordBearer -> oauth2passwordbearer, oauth2, password, bearer
    HTTPBasic            -> httpbasic, http, basic
"""

from __future__ import annotations

import re

_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+")
_CAMEL_LOWER_UPPER = re.compile(r"([a-z0-9])([A-Z])")      # passwordBearer -> password Bearer
_CAMEL_ACRONYM = re.compile(r"([A-Z]{2,})([A-Z][a-z])")    # HTTPBasic -> HTTP Basic (but not OAuth)

# Deliberately small: BM25's IDF already discounts common words; this just drops
# question filler that would otherwise match every docs chunk.
STOPWORDS = frozenset("""
a an and are as at be by can do does for from how i if in is it its me my of on or so
that the this to was what when where which who why will with you your
""".split())

_HEADER_TYPES = {"function", "method", "class_skeleton"}


def index_text(chunk: dict) -> str:
    if chunk["type"] == "doc_section":
        header = f"{chunk['path']} | docs: {chunk['qualified_name']}"
    else:
        kind = chunk["type"].replace("_", " ")
        header = f"{chunk['path']} | {kind} {chunk['qualified_name']}"
        if chunk["type"] in _HEADER_TYPES and chunk.get("signature"):
            header += f" | {chunk['signature'][:200]}"
    return f"{header}\n{chunk['text']}"


def split_identifier(ident: str) -> list[str]:
    spaced = _CAMEL_ACRONYM.sub(r"\1 \2", _CAMEL_LOWER_UPPER.sub(r"\1 \2", ident))
    return [p.lower() for p in re.split(r"[\s_]+", spaced) if p]


def tokenize(text: str) -> list[str]:
    out: list[str] = []
    for ident in _IDENT.findall(text):
        whole = ident.lower().strip("_")
        parts = split_identifier(ident)
        if whole and whole not in STOPWORDS and len(whole) > 1:
            out.append(whole)
        if len(parts) > 1:
            out.extend(p for p in parts if len(p) > 1 and p not in STOPWORDS and p != whole)
    return out
