"""The four RepoMind tools: search, read_lines, find_definition, find_callers.

All of them work on a RepoContext: the processed chunks (Phase 1), the hybrid
searcher (Phase 2) and the checked-out repository on disk.

`seen` records which line ranges were actually *shown* to the caller (read_lines
output and search-result previews). The citation checker uses it to catch
citations of code the agent never looked at.
"""

from __future__ import annotations

import json
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from repomind.retrieval.hybrid import Searcher
from repomind.tools.registry import Tool, ToolError, ToolRegistry

MAX_READ_LINES = 200
MAX_READ_CHARS = 12_000
PREVIEW_LINES = 6
_CODE_TYPES = {"function", "method", "class_skeleton"}


@dataclass
class RepoContext:
    name: str
    root: Path
    commit: str
    searcher: Searcher
    seen: dict[str, list[tuple[int, int]]] = field(default_factory=dict)

    @property
    def chunks(self) -> list[dict]:
        return self.searcher.chunks

    @property
    def indexed_paths(self) -> frozenset[str]:
        """Files read_lines may open: exactly the files Phase 1 chunked (.py and .md)."""
        if getattr(self, "_indexed", None) is None:
            self._indexed = frozenset(c["path"] for c in self.chunks)
        return self._indexed

    def mark_seen(self, path: str, start: int, end: int) -> None:
        self.seen.setdefault(path, []).append((start, end))

    def reset_seen(self) -> None:
        self.seen = {}


def load_repo(name: str, processed_dir: Path = Path("data/processed"), index_dir: Path = Path("data/index"),
              repos_dir: Path = Path("data/repos"), check_commit: bool = True) -> RepoContext:
    manifest = json.loads((processed_dir / name / "manifest.json").read_text(encoding="utf-8"))
    root = Path(manifest["source_path"]) if Path(manifest["source_path"]).exists() else repos_dir / name
    if check_commit and manifest.get("commit"):
        head = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        if head != manifest["commit"]:
            raise RuntimeError(f"{root} is at {head[:7]} but the index was built at {manifest['commit'][:7]}; "
                               "line numbers would not match. Re-run `repomind ingest` and `repomind index`.")
    searcher = Searcher(processed_dir / name / "chunks.jsonl", index_dir / name)
    return RepoContext(name=name, root=root.resolve(), commit=manifest.get("commit") or "", searcher=searcher)


# --------------------------------------------------------------------------- #
# Tool implementations
# --------------------------------------------------------------------------- #


def _loc(c: dict) -> str:
    return f"{c['path']}:{c['start_line']}-{c['end_line']}"


def make_tools(ctx: RepoContext, search_model: str = "bge-small") -> ToolRegistry:
    def search(query: str, k: int = 6) -> dict:
        k = max(1, min(k, 10))
        hits = ctx.searcher.search(query, k=k, mode="hybrid", model=search_model)
        results = []
        for h in hits:
            c = h.chunk
            lines = c["text"].splitlines()
            preview_n = min(PREVIEW_LINES, len(lines))
            if c["type"] != "class_skeleton":
                ctx.mark_seen(c["path"], c["start_line"], c["start_line"] + preview_n - 1)
            results.append({"location": _loc(c), "type": c["type"], "name": c["qualified_name"],
                            "role": c["role"], "preview": "\n".join(lines[:preview_n])})
        return {"query": query, "results": results,
                "note": "previews show only the first lines; use read_lines before citing anything else"}

    def read_lines(path: str, start: int, end: int) -> dict:
        # Security: these tools are exposed to other AI clients over MCP (Phase 4), so the
        # checks must hold whatever the caller asks for:
        #   1. resolve() follows "..", absolute paths and symlinks; the result must stay in the repo
        #   2. never anything under .git/ (a remote URL can embed an access token)
        #   3. only files that were indexed (.py/.md): a stray .env or key file in the repo is never readable
        target = (ctx.root / path).resolve()
        if ctx.root not in target.parents or not target.is_file():
            raise ToolError(f"no such file in the repository: {path!r} (use repo-relative paths like 'fastapi/routing.py')")
        rel = target.relative_to(ctx.root).as_posix()
        if ".git" in rel.split("/"):
            raise ToolError("reading inside .git/ is not allowed")
        if rel not in ctx.indexed_paths:
            raise ToolError(f"{rel!r} is not an indexed file; only the {len(ctx.indexed_paths)} indexed "
                            ".py/.md files can be read (use search or find_definition to locate them)")
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        total = len(lines)
        if start < 1 or start > total:
            raise ToolError(f"start={start} out of range; {path} has {total} lines")
        end = min(max(end, start), total, start + MAX_READ_LINES - 1)
        width = len(str(end))
        out, size = [], 0
        for n in range(start, end + 1):   # also cap by characters, so long lines can't blow the context
            row = f"{n:>{width}}| {lines[n - 1]}"
            if out and size + len(row) > MAX_READ_CHARS:
                break
            out.append(row)
            size += len(row) + 1
        shown_end = start + len(out) - 1
        ctx.mark_seen(rel, start, shown_end)   # only what was actually shown counts as "seen"
        return {"path": rel, "start": start, "end": shown_end, "total_lines": total, "text": "\n".join(out),
                "truncated": shown_end < end or (end < total and end == start + MAX_READ_LINES - 1)}

    def find_definition(name: str) -> dict:
        name = name.strip().removesuffix("()")
        matches = [c for c in ctx.chunks if c["type"] in _CODE_TYPES and c["part"] == 1 and (
            c["qualified_name"] == name or c["symbol"] == name or c["qualified_name"].endswith("." + name))]
        rank = {"source": 0, "docs": 1, "example": 2, "script": 3, "test": 4}
        matches.sort(key=lambda c: (c["qualified_name"] != name, rank.get(c["role"], 9), c["path"]))
        out = []
        for c in matches[:10]:
            entry = {"location": _loc(c), "type": c["type"], "name": c["qualified_name"], "role": c["role"],
                     "signature": c.get("signature")}
            if c["num_parts"] > 1:
                last = next(x for x in ctx.chunks if x["path"] == c["path"] and
                            x["qualified_name"] == c["qualified_name"] and x["part"] == x["num_parts"])
                entry["location"] = f"{c['path']}:{c['start_line']}-{last['end_line']}"
            out.append(entry)
        if not out:
            return {"name": name, "definitions": [], "note": "no definition found; try search()"}
        return {"name": name, "definitions": out, "total_matches": len(matches)}

    def find_callers(name: str, include_tests: bool = False) -> dict:
        name = name.strip().removesuffix("()").split(".")[-1]
        call_re = re.compile(rf"(?<![\w]){re.escape(name)}\s*\(")
        def_re = re.compile(rf"\b(def|class)\s+{re.escape(name)}\b")
        roles = {"source"} | ({"test"} if include_tests else set())
        hits = []
        for c in ctx.chunks:
            if c["language"] != "python" or c["role"] not in roles or c["type"] == "class_skeleton":
                continue
            for offset, line in enumerate(c["text"].splitlines()):
                if call_re.search(line) and not def_re.search(line):
                    hits.append({"location": f"{c['path']}:{c['start_line'] + offset}",
                                 "in": c["qualified_name"], "line": line.strip()[:160]})
        return {"name": name, "callers": hits[:30], "total": len(hits),
                "note": "text match on 'name(' — not a type-aware call graph; same-named functions are mixed in"}

    return ToolRegistry([
        Tool("search",
             "Hybrid keyword+semantic search over the repository's code and docs. Returns locations "
             "(path:start-end), names and a short preview. Use it to find candidates, then read_lines.",
             {"type": "object", "properties": {
                 "query": {"type": "string", "description": "What to look for, in words or identifiers"},
                 "k": {"type": "integer", "description": "Number of results (1-10, default 6)"}},
              "required": ["query"]},
             search),
        Tool("read_lines",
             f"Read exact source lines (with line numbers) from a repository file. Max {MAX_READ_LINES} lines "
             "per call. You must read lines before citing them.",
             {"type": "object", "properties": {
                 "path": {"type": "string", "description": "Repo-relative path, e.g. fastapi/routing.py"},
                 "start": {"type": "integer", "description": "First line (1-based)"},
                 "end": {"type": "integer", "description": "Last line (inclusive)"}},
              "required": ["path", "start", "end"]},
             read_lines),
        Tool("find_definition",
             "Find where a function, method or class is defined, by name (e.g. 'solve_dependencies' or "
             "'APIRouter.include_router'). Exact lookup; returns locations and signatures.",
             {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]},
             find_definition),
        Tool("find_callers",
             "Find lines in the library source that call a function or method by name ('name(' text match). "
             "Useful for 'where is X used'.",
             {"type": "object", "properties": {
                 "name": {"type": "string"},
                 "include_tests": {"type": "boolean", "description": "Also search tests (default false)"}},
              "required": ["name"]},
             find_callers),
    ])
