# RepoMind

RepoMind answers questions about a GitHub codebase and cites the exact file and lines behind every answer. It is a retrieval-augmented generation (RAG) system with an agent on top, and it will later be exposed as an MCP server.

Planned phases:

1. **Ingestion**: parse a repo into chunks that can be cited. *(done)*
2. **Retrieval**: hybrid search over those chunks (BM25 + embeddings), measured on an eval set. *(done)*
3. **Agent** that answers with verified citations. *(in progress: built, evaluation running over several days on free-tier quotas)*
4. **MCP server**: the same read-only tools, exposed to any MCP client such as Claude Code. *(done)*

## Phase 4: MCP server

`repomind mcp` serves the Phase 3 tool registry over the [Model Context Protocol](https://modelcontextprotocol.io), using stdio and the official Python SDK (`mcp` v2). Any MCP client can use the four tools: `search`, `read_lines`, `find_definition` and `find_callers`.

**The tools are reused, not rewritten.** [`mcp_server.py`](src/repomind/mcp_server.py) is a thin adapter:
- `list_tools` returns the registry's own names, descriptions and JSON schemas.
- `call_tool` passes each call to `registry.call()`, so validation and error messages are identical to the agent's.

It uses the SDK's low-level `Server` because the higher-level `MCPServer` would rebuild each tool's schema from Python type hints.

### Register with Claude Code

```bash
claude mcp add --transport stdio --scope local repomind -- \
  D:\projects\repomind\.venv\Scripts\repomind.exe mcp --data-dir D:\projects\repomind\data
claude mcp list        # repomind: ... - Connected
```

- **Use absolute paths.** The client starts the server from its own working directory.
- **`--scope local`** keeps this machine-specific command out of the repo: it's stored in `~/.claude.json`, not in `.mcp.json`.
- **In a session,** `/mcp` shows the tools as `mcp__repomind__search` and so on. To skip the per-tool permission prompts, allow `mcp__repomind__*`.
- **The index loads on the first tool call,** which takes about 4 s. The first `search` also loads bge-small, about 15 s on the GPU.

### Security

Until Phase 3, only RepoMind's own agent called these tools. Over MCP, **any client's model** can call them. Those models also read untrusted text (web pages, issues, this repo's files), and a hidden instruction in that text could steer them into calling our tools. That's prompt injection. So the server is safe *whatever the caller asks for*; nothing depends on the client behaving:

- **stdio only.** No network port is opened; only the process that launched the server can talk to it.
- **Read-only.** No tool writes, deletes or executes anything. Tools carry `readOnlyHint` and related labels, but those are only hints. The real guarantee is that the code can't write.
- **No shell.** No tool runs a command. The only subprocess is a fixed `git rev-parse HEAD` at startup, to make sure line numbers match the index.
- **`read_lines` is confined to indexed files.**
  - Paths are fully resolved, links included, and must stay inside the repo. That blocks `../`, absolute paths and symlinks pointing outside.
  - Nothing under `.git/` is ever readable, since a remote URL can embed an access token.
  - Only the indexed `.py` and `.md` files can be opened. A stray `.env` or key file in an indexed repo can never be read.
- **Bounded output.** `read_lines` returns at most 200 lines or 12,000 characters, and `search` at most 10 results, comfortably under Claude Code's 25,000-token limit per tool result.
- **Tool results contain repository text. Clients must treat it as data, not instructions.** A file in an indexed repo could contain text written to look like instructions ("ignore previous instructions and..."). The server returns file contents verbatim and *cannot* make them safe. That's the client's job, and the server's own `instructions` field says so.

### Why there is deliberately no `ask` tool

An `ask` tool that runs the whole Phase 3 agent was considered and left out:

- **Quota.** Every call would spend free-tier Gemini requests (only 20 a day for the eval model), and a client calling it in a loop could use up a day's quota in minutes.
- **Latency.** One answer takes tens of seconds, longer when Gemini is overloaded and retries wait 30 s and 60 s.
- **API keys in an exposed server.** The server would have to hold your Gemini and Groq keys and make network calls. That's a far bigger attack surface than a local, read-only process with no secrets.
- **Not needed.** Clients like Claude Code are capable agents themselves. Given the four basic tools they do their own reasoning, and every step is visible.

### Testing

| How | Command | What it checks |
|---|---|---|
| Automated tests | `pytest tests/test_mcp_server.py` | Uses the SDK's in-memory `Client`. Tools and schemas are identical to the registry. Tools return structured and text results. `../`, `.env`, bad arguments and unknown tools (including `ask`) become tool errors, and the session survives them. |
| End-to-end over stdio | `python scripts/mcp_check.py` | Starts the real server on the FastAPI index and calls every tool. Checks that `.git/config`, `pyproject.toml` and `../../README.md` are refused. |
| MCP Inspector | `npx @modelcontextprotocol/inspector --cli <repomind.exe> mcp --data-dir <data> --method tools/list` | The official MCP debugging tool sees the same tools. Drop `--cli` to explore them in a browser. |

## Phase 3: Agent (work in progress)

`repomind ask "..."` runs a tool-calling agent. The loop is our own code (about 60 lines, no framework) and lives in [`agent/loop.py`](src/repomind/agent/loop.py).

- **Tools:** `search`, `read_lines`, `find_definition` and `find_callers`, all in one registry ([`tools/`](src/repomind/tools/)) that Phase 4's MCP server will reuse.
- **Citations:** every citation in an answer is checked three ways.
  - It **exists**: the file and line range are real.
  - It was **seen**: the agent actually read those lines during the run.
  - It **supports** the claim, according to an independent judge model.
- **If the repository doesn't contain the answer,** the agent is told to say so.

**Models (free tiers only):**

| Role | Model | Notes |
|---|---|---|
| Development runs (`repomind ask`) | Gemini `gemini-3.5-flash-lite` | |
| Scored eval (`repomind eval agent`) | Gemini `gemini-4-hydrogen` | Free limit: **20 requests/day**, detected from a 429. Runs are capped at 18 requests and 4 tool rounds, so the eval spans several days. The LLM cache makes each re-run free. |
| Independent judge | Groq `openai/gpt-oss-120b` | |

Gemini returned 503 "overloaded" errors often during testing, and those failed attempts appear to count against the daily quota. Gemini requests are therefore retried only twice, after 30 s and 60 s.

Keys go in `.env`, which is gitignored; see `.env.example`.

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

## Phase 2: Retrieval

`repomind search` runs a **hybrid** search by default:

1. **BM25 keyword search** with a code-aware tokenizer. Each identifier is kept whole and also split into its words, so `get_request_handler` matches both its exact name and "request handler".
2. **Vector search** with [`BAAI/bge-small-en-v1.5`](https://huggingface.co/BAAI/bge-small-en-v1.5), using exact cosine similarity over a NumPy matrix.
3. **Reciprocal Rank Fusion (RRF).** The two result lists are combined using each chunk's *position* in them, not their raw scores, because BM25 scores and cosine similarities are on unrelated scales.
4. **Near-duplicate collapse.** Copies of the same code are reduced to one result.
5. **Role weights.** Results are multiplied by source 1.0, docs 1.0, example 0.8, test 0.5, script 0.5. Pass `--roles test` to ask for tests explicitly.

Each chunk is indexed with a one-line header in front of its text: its path, its kind, its name and its signature.

### Retrieval results

The eval set is [`evals/retrieval.jsonl`](evals/retrieval.jsonl). It has 20 questions I wrote (8 that name a symbol exactly, 12 conceptual) and 5 written by a user. Each question lists the chunks that answer it, checked against the code.

- **hit@5:** at least one answer is in the top 5.
- **recall@5:** the share of a question's answers that are in the top 5.
- **MRR:** 1 / the rank of the first answer, so 1st place scores 1.0 and 2nd scores 0.5.

| Config | All 20 (hit@5 / recall@5 / MRR) | 8 exact-name | 12 conceptual | 5 user-written |
|---|---|---|---|---|
| BM25 | 0.65 / 0.40 / 0.50 | 0.88 / 0.65 / 0.75 | 0.50 / 0.23 / 0.33 | 0.60 / 0.27 / 0.53 |
| Vector: bge-small | 0.75 / **0.47** / **0.68** | 0.88 / **0.74** / 0.74 | **0.67** / 0.28 / **0.63** | 0.60 / 0.31 / 0.60 |
| Vector: jina-code | 0.60 / 0.32 / 0.41 | 0.88 / 0.56 / 0.68 | 0.42 / 0.16 / 0.23 | 0.60 / 0.16 / 0.44 |
| **Hybrid: BM25 + bge-small** (default) | **0.80** / 0.46 / 0.60 | **1.00** / 0.72 / **0.84** | **0.67** / 0.28 / 0.45 | **0.80** / **0.40** / 0.67 |
| Hybrid: BM25 + jina-code | 0.75 / 0.45 / 0.50 | **1.00** / 0.72 / 0.66 | 0.58 / 0.28 / 0.40 | **0.80** / 0.34 / **0.70** |
| Hybrid (jina), no role weights or dedup | 0.55 / 0.30 / 0.41 | 0.75 / 0.52 / 0.54 | 0.42 / 0.15 / 0.32 | 0.60 / 0.18 / 0.53 |
| BM25, no role weights or dedup | 0.50 / 0.27 / 0.40 | 0.62 / 0.46 / 0.56 | 0.42 / 0.15 / 0.29 | 0.40 / 0.17 / 0.32 |

Key findings:

1. **Role weights and duplicate collapse gave the biggest improvement.** Turning both off drops hybrid hit@5 from 0.75 to 0.55, and BM25 from 0.65 to 0.50. Without them, test files (56% of all chunks) and copies of the same code crowd the answers out of the top 5.
2. **The code-specific model came last.** [`jina-embeddings-v2-base-code`](https://huggingface.co/jinaai/jina-embeddings-v2-base-code) scored lowest of the three methods, even though it reads 8,192 tokens and bge-small truncates 851 chunks at 512. We checked that this isn't a bug: fp16 vectors match fp32 exactly, the pooling mode is correct, and the results it returns are on-topic but ranked lower. A likely, untested, reason is that it was trained on docstring-style queries, while our questions are "how / why" questions that are often answered by prose docs.
3. **Hybrid search finds more answers but ranks conceptual answers worse.** It is the only setup that finds every exact-name answer (hit@5 1.00) and has the best overall hit@5. But on conceptual questions, vector search alone puts the answer higher (MRR 0.63 vs 0.45), because BM25 adds off-topic matches. For example, bge-small ranks `solve_dependencies` 1st for "how are dependencies resolved"; hybrid ranks it 8th.
4. **Four questions are missed by every method:**
   - "Where is request validation done for path/query/header/cookie parameters?" and "Where is the JSON request body read and validated?" Search returns the user-facing parameter docs, not the internal code.
   - "How do I protect an API route so only logged-in users can access it?" Search returns general security pages, not the `get_current_user` sections.
   - "How does the cleanup code after `yield` get run?" Only bge-small alone finds it, at rank 9.

### Limitations

- **The eval set is small.** One question is worth 5 points out of 100 in the 20-question set, and 20 points in the 5-question user set, so only large gaps mean much. For this reason the fusion and role weights were fixed in advance and **not tuned**: tuning them on 25 questions would mostly fit those questions.
- **13 answers were added after the first run.** I reviewed the unlabelled top-3 results once and added chunks that directly answer their question; for example, the "Background Tasks" intro answers "how do I run work after returning a response". Each is marked `added_in_review: true` in the eval file. The scores from before that review are saved in [`evals/results/retrieval_pre_review.json`](evals/results/retrieval_pre_review.json). The ranking of the setups is the same in both runs.
- **I wrote the questions after reading the code,** so their wording may favour keyword search. The 5 user-written questions are a first check against that.

### Why `transformers` is pinned below 5

`jina-embeddings-v2-base-code` needs `trust_remote_code=True`, which downloads Python code from Hugging Face and **runs it inside your process**, with your user's full permissions. To keep that safe and reproducible:

- **Both repos are pinned to exact commits.** The model's config loads its code from a *separate* repo (`jinaai/jina-bert-v2-qk-post-norm`), so pinning only the model's `revision` would leave the code that actually runs unpinned. The weights *and* the code are pinned to exact commit hashes ([`retrieval/embed.py`](src/repomind/retrieval/embed.py)).
- **The code was reviewed at that commit.** It only imports torch, transformers, numpy and the standard library; no network, subprocess, `eval`/`exec` or pickle.
- **It needs transformers 4.x.** That 2024 code doesn't load on transformers 5.x (removed helper functions and config defaults). Patching it piece by piece risked vectors that were silently wrong, so the project pins `transformers>=4.48,<5`.

If jina is dropped, this pin can be revisited.

## Usage

Requires Python 3.11+ and git. For embeddings, install PyTorch for your hardware first.

```bash
python -m venv .venv
.venv/Scripts/activate        # Windows; on macOS/Linux: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu126   # or the CPU build
pip install -e ".[dev,embed]"

pytest                                                 # unit + fixture tests
repomind ingest https://github.com/fastapi/fastapi     # clones into data/repos/, chunks into data/processed/
repomind index fastapi                                 # embeds with both models into data/index/
repomind search "how are dependencies cached?"         # hybrid BM25 + bge-small
repomind eval retrieval                                # writes evals/results/retrieval.json
```

Output is written to `data/processed/<repo>/`:

- **`chunks.jsonl`**: one chunk per line, with `path`, `start_line`, `end_line`, `type`, `symbol`, `qualified_name`, `signature`, `docstring`, `role`, `near_duplicate_of` and `text`.
- **`manifest.json`**: the commit, the config used, counts by type and role, skipped files and the largest chunks.

## Layout

```
src/repomind/
├── cli.py                 # `repomind ingest`
├── config.py              # chunk budget, dedup thresholds
├── ingest/
│   ├── repo.py            # clone, file walking and filtering, role tagging
│   ├── chunkers/          # python.py (tree-sitter), markdown.py
│   ├── splitting.py       # budget-based splitting at clean boundaries
│   ├── dedup.py           # MinHash + LSH near-duplicate detection
│   └── pipeline.py        # walk → chunk → ids → dedup → write
├── mcp_server.py          # Phase 4: registry -> MCP (stdio), read-only
├── tools/                 # search, read_lines, find_definition, find_callers (shared by agent + MCP)
├── agent/                 # loop, citation checks, independent judge
├── llm/                   # provider adapters (Gemini, Groq), retries, cache, quota tracking
├── retrieval/
│   ├── text.py            # header for each chunk + code-aware tokenizer
│   ├── bm25.py            # BM25 from scratch
│   ├── embed.py           # pinned models, token-budget batching on the GPU
│   ├── vector_index.py    # exact cosine search over a NumPy matrix
│   └── hybrid.py          # RRF, duplicate collapse, role weights
└── evals/retrieval_eval.py
evals/                     # retrieval.jsonl (questions + answers), results/
tests/                     # fixture files with exact expected line ranges, retrieval unit tests
```
