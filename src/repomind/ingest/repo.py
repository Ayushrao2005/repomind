"""Getting a repository onto disk and deciding which files to chunk."""

from __future__ import annotations

import os
import re
import subprocess
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from repomind.config import IngestConfig

CHUNKABLE_EXTENSIONS = {".py", ".md"}
_LANG_DIR = re.compile(r"^[a-z]{2}(-[a-z]{2,4})?$")  # en, pt, zh-hant ...
_GITHUB = re.compile(r"github\.com[:/]([^/]+)/([^/]+?)(?:\.git)?/?$")


@dataclass
class RepoFile:
    rel: str       # repo-relative, forward slashes
    abs: Path


def parse_repo_name(url: str) -> str | None:
    m = _GITHUB.search(url.strip())
    return f"{m.group(1)}/{m.group(2)}" if m else None


def clone_or_reuse(url: str, repos_dir: Path) -> Path:
    """Shallow-clone `url` into repos_dir/<name>, or reuse an existing checkout."""
    name = (parse_repo_name(url) or url.rstrip("/").rsplit("/", 1)[-1]).split("/")[-1]
    dest = repos_dir / name
    if not (dest / ".git").exists():
        repos_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--depth", "1", url, str(dest)], check=True)
    return dest


def _git(root: Path, *args: str) -> str | None:
    try:
        out = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, check=True)
        return out.stdout.strip() or None
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def git_commit(root: Path) -> str | None:
    return _git(root, "rev-parse", "HEAD")


def repo_name(root: Path) -> str:
    url = _git(root, "remote", "get-url", "origin")
    return (url and parse_repo_name(url)) or root.name


def classify_role(rel: str) -> str:
    """Coarse role from the path; used later to boost/filter at retrieval time."""
    parts = rel.lower().split("/")
    name = parts[-1]
    dirs = set(parts[:-1])
    if dirs & {"tests", "test"} or name.startswith("test_") or name.endswith("_test.py") or name == "conftest.py":
        return "test"
    if dirs & {"docs_src", "examples", "example"}:
        return "example"
    if dirs & {"scripts"}:
        return "script"
    if name.endswith(".md") or "docs" in dirs:
        return "docs"
    if name.endswith(".py"):
        return "source"
    return "other"


def walk_files(root: Path, cfg: IngestConfig) -> tuple[list[RepoFile], Counter]:
    """Deterministic (sorted) list of files to chunk, plus counts of what was skipped and why."""
    files: list[RepoFile] = []
    skipped: Counter = Counter()
    for dirpath, dirnames, filenames in os.walk(root):
        # Prune in place: hidden dirs (.git, .github, .agents) and build/vendor dirs.
        dirnames[:] = sorted(d for d in dirnames if not d.startswith(".") and d not in cfg.exclude_dirs)
        for fname in sorted(filenames):
            path = Path(dirpath) / fname
            rel = path.relative_to(root).as_posix()
            ext = path.suffix.lower()
            if ext not in CHUNKABLE_EXTENSIONS:
                skipped[f"extension:{ext or '(none)'}"] += 1
                continue
            parts = rel.split("/")
            if ext == ".md" and parts[0] == "docs" and len(parts) > 2 and _LANG_DIR.match(parts[1]) \
                    and parts[1] not in cfg.doc_languages:
                skipped["non_english_docs"] += 1
                continue
            size = path.stat().st_size
            if size > cfg.max_file_bytes:
                skipped["too_large"] += 1
                continue
            if size == 0:
                skipped["empty"] += 1
                continue
            with path.open("rb") as fh:
                if b"\0" in fh.read(8192):
                    skipped["binary"] += 1
                    continue
            files.append(RepoFile(rel=rel, abs=path))
    return files, skipped


def resolve_reference(root: Path, from_rel: str, ref: str) -> str | None:
    """Resolve a relative include like '../../docs_src/x.py' found in `from_rel`.

    mkdocs resolves includes relative to its docs dir, not the .md file, so we try
    the file's directory and then each ancestor until the target exists.
    """
    base = Path(from_rel).parent
    for ancestor in [base, *base.parents]:
        candidate = (root / ancestor / ref).resolve()
        try:
            rel = candidate.relative_to(root.resolve()).as_posix()
        except ValueError:
            continue
        if candidate.is_file():
            return rel
    return None
