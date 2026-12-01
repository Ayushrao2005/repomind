# RepoMind

RepoMind answers questions about a GitHub codebase and backs every answer with **file and line citations that are checked**. Under the hood it is:
- a code-aware ingestion pipeline,
- a hybrid search engine,
- a tool-calling agent,
- and an MCP server, so Claude Code and other AI clients can use the same tools.

It was built and evaluated on [fastapi/fastapi](https://github.com/fastapi/fastapi) using **free tiers only**.

**Why this is hard:**
- **Ordinary chunking breaks code.** RAG systems usually split text into fixed-size pieces, which cuts functions in half and loses which class a line belongs to.
- **Questions are asked two ways.** Some name an exact symbol (`Depends`); others describe behaviour ("how are dependencies cached?"). No single search method handles both.
- **Tests outnumber source code** in a real repo (56% of FastAPI's chunks), so they crowd out the real answers.
- **A citation is only useful if it's real.** The cited lines must exist, must have been read, and must actually support the claim.

**Highlights:**
- **Search:** hybrid BM25 + embeddings finds an answer in the top 5 for **80%** of eval questions, against 65% for keyword search alone. Down-weighting tests and collapsing duplicate code was the biggest single improvement.
- **Agent:** on the 4 questions that *every* search method missed, the agent (free `gemini-3.5-flash-lite`) answered 2 correctly and 1 partially. Overall, hand-graded: 5 correct, 4 partial and 2 wrong out of 11. Only 17 of its 33 citations passed all three checks, and the checks are what catch that.
- **MCP:** Claude Code calls RepoMind's read-only tools and answers with correct citations ([demo](#demo)).

```mermaid
flowchart LR
    R[(GitHub repo)] --> I["Ingest<br/>tree-sitter chunks<br/>+ near-dup flags"]
    I --> X["Index<br/>BM25 + bge-small vectors"]
    X --> S["Hybrid search<br/>RRF + role weights<br/>+ dup collapse"]
    S --> T{{"Tools: search, read_lines,<br/>find_definition, find_callers"}}
    T --> A["Agent loop<br/>Gemini, own loop"]
    A --> V["Citation checks<br/>exists, read, supported<br/>(Groq judge)"]
    T --> M["MCP server (stdio)"]
    M --> C["Claude Code / any MCP client"]
```

## Quickstart

Requires Python 3.11+ and git. Embeddings need PyTorch: install the build for your hardware first.

```bash
python -m venv .venv && .venv/Scripts/activate      # macOS/Linux: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu126   # or the CPU build
pip install -e ".[dev,embed,agent,mcp]"
cp .env.example .env                                  # add GEMINI_API_KEY and GROQ_API_KEY (free tiers)

repomind ingest https://github.com/fastapi/fastapi   # clone + chunk         -> data/processed/fastapi/
repomind index fastapi                               # embed                 -> data/index/fastapi/
repomind search "how are dependencies cached?"       # hybrid search, no LLM
repomind ask "how are dependencies cached?"          # agent answer with checked citations
repomind mcp --data-dir /abs/path/to/data            # MCP server over stdio (see below)
pytest                                               # 44 tests; no network or API keys needed
```

Any other Python repo works the same way (`ingest <github-url>`, then `index <name>`, then `ask ... --repo <name>`). These steps were tested end to end on [Flask](https://github.com/pallets/flask), a repo RepoMind had never seen: the answer came back verified, with 4/4 citations passing all checks.

## Results

### Retrieval: 25 questions, no LLM involved

There are 20 questions I wrote (8 name a symbol exactly, 12 are conceptual) and 5 written by a user ([`evals/retrieval.jsonl`](evals/retrieval.jsonl)). Each question lists the chunks that answer it, checked against the code.

- **hit@5:** at least one answer is in the top 5 results.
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

**Findings:**
1. **Role weights and duplicate collapse gave the biggest improvement** (hybrid hit@5 0.55 → 0.75).
2. **The code-specific model, jina-code, came last.** It isn't a bug: fp16 matches fp32 and the pooling mode is correct. A likely but untested reason is that it was trained on docstring-style queries, while ours are "how / why" questions.
3. **Hybrid finds more but ranks conceptual answers lower.** On conceptual questions, vector search alone has an MRR of 0.63 against hybrid's 0.45, because BM25 adds off-topic matches.
4. **Four questions are missed by every search method** (q02, q03, q06, u02). These became the agent's test cases.

### Agent: 11 questions, answers graded

**Setup:**
- **Agent model:** `gemini-3.5-flash-lite`, the development model, with at most 4 tool rounds per question.
- **Judge:** Groq `gpt-oss-120b`, for the citation checks and a first-pass grade.
- **Grades:** **checked by hand.** The hand grades are final ([`…_hand_grades.json`](evals/results/agent_gemini_gemini-3.5-flash-lite_hand_grades.json)).
- **The scored `gemini-4-hydrogen` run is pending.** It spans several days at 20 requests/day, and its results will be reported separately, never mixed with these.
- **\* marks the 4 questions that every search method missed.**

| Q | Question | Plain search hit@5 | Agent cited right code | **Grade (hand)** | Judge agrees (run 1 / 2) | Citations passing all 3 checks | Tool rounds | Requests |
|---|---|---|---|---|---|---|---|---|
| q02 | Where is param validation done? \* | **no** | yes | partial | no / yes | 1/6 | 4 | 5 |
| q03 | Where is the JSON body read/validated? \* | **no** | no | wrong | yes / yes | 0/0 | 4 | 5 |
| q06 | How does cleanup after `yield` run? \* | **no** | yes | correct | yes / yes | 1/2 | 4 | 5 |
| u02 | Protect a route for logged-in users \* | **no** | no¹ | correct | yes / yes | 3/7 | 3 | 4 |
| q01 | How are dependencies resolved? | **no** | no | wrong | yes / yes | 0/0 | 4 | 5 |
| q07 | Is a `def` endpoint run in a threadpool? | yes | no | partial | yes / yes | 1/1 | 4 | 5 |
| q14 | How does OAuth2PasswordBearer get the token? | yes | yes | correct | yes / yes | 5/5 | 3 | 4 |
| u03 | Connect to PostgreSQL (indirect) | yes | yes | partial | yes / no | 4/5 | 4 | 5 |
| u05 | Handle errors so the app doesn't crash | yes | yes | partial | yes / yes | 2/7 | 4 | 5 |
| n01 | Kafka integration? (not in repo) | n/a | n/a | correct | no / yes | 0/0 | 2 | 3 |
| n02 | Built-in per-minute rate limiting? (not in repo) | n/a | n/a | correct | no / no | 0/0 | 1 | 2 |
| | **Total** | | | **5 correct, 4 partial, 2 wrong** | 8/11, 9/11 | **17/33** | 3.4 avg | 48 |

¹ The u02 answer is correct, but it cites the `docs_src` example code rather than the docs sections labelled as answers.

**Findings:**
1. **The agent recovers most of what search missed.** Of the 4 questions every search method missed, it answered q06 and u02 correctly and q02 partially. Reading code with `read_lines`, and following exact names with `find_definition`, gets further than one search can.
2. **Its main failure is giving up, not making things up.** On q01 and q03 it used all 4 tool rounds and then said *"The repository does not answer this"*, even though the repository does. That's an honest failure, not a made-up answer, but it's still wrong. The stronger `gemini-4-hydrogen` run will show whether a better model fixes this.
3. **Both unanswerable questions were declined correctly.** Neither fell into a trap: the agent did not present `max_body_size` (a request *size* limit) or `Depends(max_concurrency=...)` as rate limiting.
4. **Citation checking is essential.** All 33 citations pointed at real lines, but **9 covered lines the agent never read** (typically citing a whole function after reading part of it), and **12 were judged only partly or not supported**. Only 17/33 passed all three checks. Without the checks, these answers would look fully sourced.
5. **The judge model is inconsistent, so grades are checked by hand.** Grading the same answers twice, the judge agreed with my hand grades 8/11 and then 9/11, and changed its mind on 3 questions. One error was my fault: the grader prompt didn't define "declined", which I fixed between the two gradings. Both raw gradings are kept ([run 1](evals/results/agent_gemini_gemini-3.5-flash-lite_grader_v1.json), [run 2](evals/results/agent_gemini_gemini-3.5-flash-lite.json)).

**Cost:** 48 Gemini requests and 34 Groq requests (23 for citation checks, 11 for re-grading), all free tier. `gemini-3.5-flash-lite` did not hit a daily limit at 49 requests.

## Demo

![Claude Code calling the repomind MCP tools: find_definition, search, read_lines, then an answer with file:line citations](docs/demo.gif)

<sub>waiting time sped up 3x</sub>

Claude Code with RepoMind registered as an MCP server, asked *"Where does FastAPI cache dependencies within a request?"* The text below is the same question from a separate session, with the tool calls trimmed.

```text
> find_definition(name="solve_dependencies")
  fastapi/dependencies/utils.py:671-829   async def solve_dependencies(*, request, dependant, ..., dependency_cache, ...)

> search(query="dependency cache use_cache within a request", k=4)
  docs/en/docs/tutorial/dependencies/sub-dependencies.md:57-89   "Using the same dependency multiple times"
  fastapi/dependencies/models.py:87-101                          _get_cache_key
  fastapi/params.py:791-792                                      class Depends  (use_cache: bool = True)
  ...

> read_lines(path="fastapi/dependencies/utils.py", start=698, end=776)
  700|     if dependency_cache is None:
  701|         dependency_cache = {}
  ...
  742|         sub_dependant_cache_key = _get_cache_key(
  746|         if sub_dependant.use_cache and sub_dependant_cache_key in dependency_cache:
  747|             solved = dependency_cache[sub_dependant_cache_key]
  ...
  774|         if sub_dependant_cache_key not in dependency_cache:
  775|             dependency_cache[sub_dependant_cache_key] = solved

> read_lines(path="fastapi/dependencies/models.py", start=87, end=101)
   97|     return (
   98|         dependant.call,
   99|         scopes_for_cache,
  100|         _get_computed_scope(dependant=dependant) or "",
```

> **Answer:** The cache is a plain dict that `solve_dependencies` creates when it isn't given one [fastapi/dependencies/utils.py:700-701]. It passes the same dict down into every recursive call for sub-dependencies, so one request shares one cache [fastapi/dependencies/utils.py:726-737]. Each dependency is keyed by its callable, its OAuth scopes and its computed scope [fastapi/dependencies/models.py:97-101]. If `use_cache` is on and the key is already present, the stored value is reused instead of calling the dependency again [fastapi/dependencies/utils.py:746-747]. Otherwise the result is stored after the first call [fastapi/dependencies/utils.py:774-775].

## Design decisions

- **tree-sitter, not fixed-size chunks.** Chunks follow the syntax tree: functions, methods, class skeletons, and module-level code. Every citation is therefore a unit a person recognises, and for every chunk type except class skeletons, the chunk text is *exactly* the cited lines (that's tested). tree-sitter rather than Python's `ast` module: it handles many languages, keeps comments, and still parses files with syntax errors.
- **No weight tuning on 25 questions.** The fusion constant and role weights were fixed before any results were seen. Tuning them on an eval set this small would mostly fit these particular questions. Labels added after the first run are flagged, and the pre-review scores are kept.
- **Our own agent loop, no framework.** The loop is about 60 lines ([`agent/loop.py`](src/repomind/agent/loop.py)), so every request, tool call and stop condition is visible. It stops on any of four conditions: the model answers, a limit on tool rounds, a token budget, or a guard against repeating the same call. If it stops for any reason other than answering, it makes one last forced-answer call.
- **Citations are verified, not trusted.** Each citation must exist, must overlap lines the agent actually read during the run, and must be judged to support its claim by a **different** model (Groq `gpt-oss-120b`, not the Gemini model that answered). An answer with no checkable citation is shown with a warning instead of being presented as fact.
- **One tool registry for the agent and MCP.** The MCP server is a thin adapter over the same registry, with the same schemas and the same validation. **No `ask` tool** is exposed: it would spend free-tier quota on every call, take tens of seconds, and put API keys inside a server that other AI clients can call.
- **Built around free-tier limits.**
  - Gemini's free daily limits aren't published, so they're learned from 429 error details: `gemini-4-hydrogen` allows **20 requests/day**.
  - Failed 503 attempts appear to count against that limit, so retries are few and slow (twice, after 30 s and 60 s).
  - Every LLM response is cached, so re-running an eval costs nothing.
  - Scored runs are capped per day, and each model's scores are kept separate.

## Limitations

- **Small eval sets.** The retrieval eval has 25 questions and the agent eval has 11, so one question can move a score by 5–20 points. I wrote most questions after reading the code, which may favour keyword search; the 5 user-written questions are a partial check on that.
- **13 retrieval labels were added after the first run.** They're flagged `added_in_review` in the eval file, and the pre-review scores are in [`evals/results/retrieval_pre_review.json`](evals/results/retrieval_pre_review.json).
- **Agent grades are my own hand grades.** The Groq judge agreed with them only 8–9 times out of 11 and wasn't consistent between runs. The per-citation "supported" verdicts come from the same judge and were *not* all checked by hand, so treat them as approximate.
- **The current agent results use the development model,** `gemini-3.5-flash-lite`. The scored `gemini-4-hydrogen` run is pending: it spans several days at 20 requests/day, and the two are never mixed.
- **"Agent cited right code" only counts the chunks labelled as answers.** An answer can be correct while citing other valid code, as in u02.
- **`find_callers` is text matching** (`name(`), not a real call graph, so different functions with the same name get mixed together.
- **Prompt injection.** Tool results contain repository text verbatim. MCP clients must treat it as data, not instructions; the server can't make it safe.
- **Single repo, Python and Markdown only.** Only FastAPI at commit `05e6df7` was tested, and other file types aren't indexed.
- **One security test is skipped on this machine.** The symlink-escape test needs Developer Mode or admin to create symlinks on Windows; the protection is in the code but untested here.

---

## Details by phase

### Phase 1: Ingestion

[tree-sitter](https://tree-sitter.github.io/) splits each Python file along its syntax tree; Markdown is split by headings.

| Chunk type | What it cites |
|---|---|
| `function` / `method` | The whole definition, including decorators and the comment block directly above it. Nested functions stay inside their parent. |
| `class_skeleton` | The class header and docstring only. Its text also lists the class members with their line numbers. |
| `class_attributes` | Class-level fields and variables. |
| `module` | Imports, constants and other top-level code. |
| `doc_section` | One Markdown heading section (English docs only). |

- **Every non-blank Python line is cited by exactly one chunk.**
- **Chunks over about 1,500 tokens are split at statement boundaries.**
- **Near-duplicates are flagged, never removed.** Detection uses MinHash and LSH, confirmed with exact Jaccard similarity ≥ 0.85, and stored in `near_duplicate_of`.
- **Every chunk gets a `role`:** `source`, `test`, `example`, `docs` or `script`.
- **On FastAPI:** 10,481 chunks from 1,236 files in about 6 s, with 706 chunks flagged as near-duplicates. Output is `data/processed/<repo>/chunks.jsonl` plus `manifest.json`.

### Phase 2: Retrieval

`repomind search` combines five steps:

1. **BM25** with a code-aware tokenizer: `get_request_handler` matches both its exact name and "request handler".
2. **Vector search** with [`BAAI/bge-small-en-v1.5`](https://huggingface.co/BAAI/bge-small-en-v1.5), using exact cosine similarity over a NumPy matrix.
3. **Reciprocal Rank Fusion,** which combines result *positions*, never raw scores.
4. **Near-duplicate collapse.**
5. **Role weights:** source and docs 1.0, example 0.8, test and script 0.5. Pass `--roles test` to ask for tests explicitly.

**Why `transformers` is pinned below 5:** `jina-embeddings-v2-base-code` needs `trust_remote_code=True`, which runs Python code downloaded from Hugging Face inside your process.
- **Both the weights and the code repo are pinned to exact commits,** and the code was reviewed at that commit. The code lives in a *separate* repo, so pinning only the model wouldn't pin what actually runs.
- **That 2024 code doesn't load on transformers 5.x.** Patching it piece by piece risked vectors that were silently wrong, so the project pins `transformers>=4.48,<5`.

### Phase 3: Agent

`repomind ask "..."` runs the agent loop with four tools: `search`, `read_lines`, `find_definition` and `find_callers`. It checks every citation and labels the answer `verified`, `partially_verified`, `not_in_repo` or `unverified`. `repomind eval agent` scores it on [`evals/agent.jsonl`](evals/agent.jsonl), which holds key facts for each question, plus two questions the repo can't answer, each with "trap" answers that must not be given. A question the agent never answered, because the model kept failing or the quota ran out, is marked `not_run` and left out of the scores. The summary reports "answered X of N" separately.

| Role | Model (free tier) | Limits |
|---|---|---|
| Development (`ask`) | Gemini `gemini-3.5-flash-lite` | Daily limit unknown: not reached at 49 requests in one day. Fast (about 1 s), no thinking tokens. |
| Scored eval | Gemini `gemini-4-hydrogen` | 20 requests/day (learned from a 429); runs capped at 18 requests and 4 tool rounds |
| Independent judge | Groq `openai/gpt-oss-120b` | 1,000 requests/day, 8,000 tokens/min |

Keys go in `.env` (gitignored); see `.env.example`. The provider is chosen with one `provider:model` string, so adding Claude later means writing one adapter file.

### Phase 4: MCP server

`repomind mcp` serves the tool registry over stdio, using the official MCP Python SDK (`mcp` v2, low-level `Server`, which keeps our JSON schemas exactly).

**Register with Claude Code** (user scope):

```bash
claude mcp add --transport stdio --scope user repomind -- \
  D:\projects\repomind\.venv\Scripts\repomind.exe mcp --data-dir D:\projects\repomind\data
claude mcp list        # repomind: ... - Connected
```

- **Use absolute paths.** The client starts the server from its own working directory.
- **Use `--scope user`.** A `--scope local` registration showed up in `claude mcp list` but **not in the VS Code extension's MCP panel**, while a user-scope one does. User scope lives in `~/.claude.json`, outside this repo.
- **In a new session,** `/mcp` lists the tools as `mcp__repomind__*`. Allow `mcp__repomind__*` to skip the per-tool permission prompts.
- **The index loads on the first tool call** (about 4 s). The first `search` also loads bge-small (about 15 s on the GPU).

**Security.** Over MCP, *any* client's model can call these tools, and those models can be steered by prompt injection. So the server is safe whatever the caller asks for:
- **stdio only,** no network port.
- **Read-only tools, no shell.** The only subprocess is a fixed `git rev-parse HEAD` at startup.
- **`read_lines` opens only indexed `.py`/`.md` files,** never `.git/`, and paths must stay inside the repo after `..` and symlinks are resolved.
- **Bounded outputs.**
- **Tool results contain repository text, which clients must treat as data, not instructions.** The server's `instructions` say so too.

**Testing:**

| How | Command |
|---|---|
| Automated tests (in-memory SDK `Client`) | `pytest tests/test_mcp_server.py` |
| End-to-end over real stdio | `python scripts/mcp_check.py` |
| Official MCP Inspector | `npx @modelcontextprotocol/inspector --cli <repomind.exe> mcp --data-dir <data> --method tools/list` |

## Layout

```
src/repomind/
├── cli.py              # ingest | index | search | ask | eval | mcp
├── ingest/             # tree-sitter + markdown chunkers, splitting, MinHash dedup, pipeline
├── retrieval/          # tokenizer, BM25, pinned embeddings, NumPy index, hybrid RRF
├── tools/              # search, read_lines, find_definition, find_callers (agent + MCP)
├── agent/              # loop, prompts, citation checks, Groq judge
├── llm/                # Gemini / Groq adapters, retries, cache, quota tracking
├── evals/              # retrieval + agent eval runners
└── mcp_server.py       # registry -> MCP over stdio
evals/                  # retrieval.jsonl, agent.jsonl, results/
site/                   # project website (static: HTML/CSS/JS, self-hosted fonts, no build step)
render.yaml             # Render Blueprint for the website (static site + security headers)
scripts/export_site_data.py  # eval results -> site/data/*.json (no hand-typed numbers; --check for staleness)
scripts/serve_site.py   # local preview with the same headers as production
scripts/check_site.py   # headless-Edge QA: errors, CSP, interactions, mobile, screenshots
scripts/mcp_check.py    # end-to-end MCP check
tests/                  # 44 tests, no network needed
```
