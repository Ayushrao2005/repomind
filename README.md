# RepoMind

RepoMind answers questions about a GitHub codebase and cites the exact file and lines behind every answer. It is a retrieval-augmented generation (RAG) system with an agent on top, and it will later be exposed as an MCP server.

Planned phases:

1. **Ingestion**: parse a repo into chunks that can be cited. *(done)*
2. Embeddings and index
3. Retrieval
4. Agent that answers with citations
5. MCP server

## Phase 1: Ingestion

The ingester does not cut code into fixed-size text windows. It splits along the syntax tree, using [tree-sitter](https://tree-sitter.github.io/), so each chunk is a real unit of code that a human would recognize and cite.

| Chunk type | What it cites |
|---|---|
| `function` / `method` | The whole definition, including decorators and the comment block directly above it. Nested functions stay inside their parent. |
| `class_skeleton` | The class header and docstring only. Its text also lists the class members with their line numbers. |
| `class_attributes` | Class-level fields and variables. |
| `module` | Imports, constants and other top-level code, such as an `if TYPE_CHECKING:` block. |
| `doc_section` | One Markdown heading section. |

Guarantees:

- **Exact citations.** For every type except `class_skeleton`, the chunk text is exactly the lines it cites. Every non-blank Python line is cited by exactly one chunk.
- **Size budget.** Chunks larger than about 1,500 tokens are split into parts at statement boundaries.
- **Near-duplicates are flagged, never removed.** Detection uses MinHash and LSH, then confirms each match with exact Jaccard similarity (threshold 0.85). Each flagged chunk gets a `near_duplicate_of` field.
- **Role tags.** Each chunk is tagged with a `role` (`source`, `test`, `example`, `docs` or `script`) so retrieval can weight or filter by it.

### Results on [fastapi/fastapi](https://github.com/fastapi/fastapi) (commit `05e6df7`)

Ingestion took about 6 seconds and produced **10,481 chunks from 1,236 files**:

| Type | Count | | Role | Count |
|---|---|---|---|---|
| function | 5,195 | | test | 5,870 |
| doc_section | 2,197 | | docs | 2,060 |
| module | 1,484 | | example | 1,576 |
| class_skeleton | 674 | | source | 757 |
| class_attributes | 555 | | script | 218 |
| method | 376 | | | |

- **108** oversized symbols were split into parts. The largest chunks are parts of `FastAPI.get`, `FastAPI.put` and `FastAPI.post`, each at the 1,500-token cap.
- **706** chunks were flagged as near-duplicates, in 419 groups. Examples: `APIRouter.put`, `post` and `patch` are 0.98–1.0 similar to `FastAPI.get`, and many tests have `_py39` / `_py310` variants.

## Usage

Requires Python 3.11+ and git.

```bash
python -m venv .venv
.venv/Scripts/activate        # Windows; on macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"

pytest                                                 # run the fixture tests
repomind ingest https://github.com/fastapi/fastapi     # clones into data/repos/
```

Output is written to `data/processed/<repo>/`:

- **`chunks.jsonl`**: one chunk per line, with `path`, `start_line`, `end_line`, `type`, `symbol`, `qualified_name`, `signature`, `docstring`, `role`, `near_duplicate_of` and `text`.
- **`manifest.json`**: the commit, the config used, counts by type and role, skipped files and the largest chunks.

## Layout

```
src/repomind/
├── cli.py                 # `repomind ingest`
├── config.py              # chunk budget, dedup thresholds
└── ingest/
    ├── repo.py            # clone, file walking and filtering, role tagging
    ├── chunkers/          # python.py (tree-sitter), markdown.py
    ├── splitting.py       # budget-based splitting at clean boundaries
    ├── dedup.py           # MinHash + LSH near-duplicate detection
    └── pipeline.py        # walk → chunk → ids → dedup → write
tests/                     # fixture files with exact expected line ranges
```
