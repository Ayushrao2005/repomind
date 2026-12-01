"""Agent, LLM client and tool tests with a scripted fake provider: no network, no quota."""

from pathlib import Path

import pytest

from repomind.agent.citations import check_exists_and_seen, extract_claims
from repomind.agent.loop import AgentLimits, run_agent
from repomind.llm.base import LLMReply, Overloaded, QuotaExhausted, RateLimited, ToolCall
from repomind.llm.client import LLMClient
from repomind.tools.code_tools import RepoContext, make_tools
from repomind.tools.registry import Tool, ToolRegistry


class FakeProvider:
    """Replays a script of replies (or exceptions) and records what it was sent."""
    name, model = "fake", "scripted"

    def __init__(self, script):
        self.script = list(script)
        self.calls = []

    def generate(self, system, messages, tools, max_output_tokens, tool_choice="auto"):
        self.calls.append({"messages": [dict(m) for m in messages], "tool_choice": tool_choice})
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def reply(text="", calls=()):
    return LLMReply(text=text, tool_calls=[ToolCall(f"c{i}", n, a) for i, (n, a) in enumerate(calls)],
                    raw={"provider": "fake"}, usage={"input": 10, "output": 5, "thinking": 0},
                    provider="fake", model="scripted")


class FakeSearcher:
    def __init__(self, chunks):
        self.chunks = chunks

    def search(self, query, **kw):
        return []


@pytest.fixture
def ctx(tmp_path):
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "mod.py").write_text("\n".join(f"line {i}" for i in range(1, 51)) + "\n", encoding="utf-8")
    (tmp_path.parent / "secret.txt").write_text("nope", encoding="utf-8")
    chunks = [{"path": "pkg/mod.py", "type": "function", "qualified_name": "helper", "symbol": "helper",
               "role": "source", "part": 1, "num_parts": 1, "start_line": 3, "end_line": 6, "language": "python",
               "signature": "def helper()", "text": "def helper():\n    return run(1)\n    x = helper (2)\n    pass"}]
    return RepoContext(name="demo", root=tmp_path.resolve(), commit="abc1234", searcher=FakeSearcher(chunks))


def client(provider, tmp_path, **kw):
    c = LLMClient(provider, state_dir=tmp_path / "llm", min_interval=0, log=lambda *_: None, **kw)
    c._sleep = lambda s: None  # tests never really wait
    return c


# -- loop --------------------------------------------------------------------- #

def test_answers_immediately(ctx, tmp_path):
    p = FakeProvider([reply("It is X [pkg/mod.py:1-2].")])
    r = run_agent("q?", client(p, tmp_path), make_tools(ctx), ctx)
    assert r.stop_reason == "answered" and r.tool_rounds == 0 and r.requests == 1


def test_tool_round_then_answer_records_seen_lines(ctx, tmp_path):
    p = FakeProvider([reply(calls=[("read_lines", {"path": "pkg/mod.py", "start": 10, "end": 12})]),
                      reply("Done [pkg/mod.py:10-12].")])
    r = run_agent("q?", client(p, tmp_path), make_tools(ctx), ctx)
    assert r.stop_reason == "answered" and r.tool_rounds == 1 and r.requests == 2
    assert r.seen == {"pkg/mod.py": [(10, 12)]}
    step = next(t for t in r.trace if t["type"] == "tool")
    assert step["result"]["text"].startswith("10| line 10")        # tool output is stored now
    assert step["seen_added"] == {"pkg/mod.py": [[10, 12]]}          # and which lines it showed
    tool_msg = p.calls[1]["messages"][-1]
    assert tool_msg["role"] == "tool" and "10| line 10" in tool_msg["results"][0]["content"]["text"]


def test_max_steps_forces_final_answer_without_tools(ctx, tmp_path):
    calls = [reply(calls=[("search", {"query": f"x{i}"})]) for i in range(3)]
    p = FakeProvider(calls + [reply("Best effort.")])
    r = run_agent("q?", client(p, tmp_path), make_tools(ctx), ctx, AgentLimits(max_steps=3))
    assert r.stop_reason == "max_steps" and r.answer == "Best effort." and r.requests == 4
    assert p.calls[-1]["tool_choice"] == "none"


def test_loop_guard_stops_repeated_identical_calls(ctx, tmp_path):
    same = ("find_definition", {"name": "helper"})
    p = FakeProvider([reply(calls=[same]), reply(calls=[same]), reply("Answer.")])
    r = run_agent("q?", client(p, tmp_path), make_tools(ctx), ctx)
    assert r.stop_reason == "loop_guard" and r.requests == 3


# -- client: retries, quota, cache -------------------------------------------- #

def test_retries_overload_then_succeeds(tmp_path):
    p = FakeProvider([Overloaded("503"), Overloaded("503"), reply("ok")])
    c = client(p, tmp_path)
    assert c.generate("s", [{"role": "user", "text": "hi"}], []).text == "ok"
    assert c.stats.requests == 1 and c.stats.failed_attempts == 2


def test_gemini_retry_policy_two_retries_at_30_and_60_seconds(tmp_path):
    from repomind.llm.base import LLMError
    from repomind.llm.config import PROVIDERS

    policy = PROVIDERS["gemini"][4]
    p = FakeProvider([Overloaded("503")] * 3)
    c = LLMClient(p, state_dir=tmp_path / "llm", min_interval=0, retry=policy, log=lambda *_: None)
    waits = []
    c._sleep = waits.append
    with pytest.raises(LLMError):
        c.generate("s", [{"role": "user", "text": "hi"}], [])
    assert len(p.calls) == 3                                   # 1 try + 2 retries
    assert [round(w) // 10 * 10 for w in waits] == [30, 60]    # (+ up to 1 s jitter)


def test_daily_quota_stops_immediately_and_records_limit(tmp_path):
    p = FakeProvider([RateLimited("429", daily=True, quota={"quota_id": "GenerateRequestsPerDay-FreeTier", "limit": "50"})])
    c = client(p, tmp_path)
    with pytest.raises(QuotaExhausted):
        c.generate("s", [{"role": "user", "text": "hi"}], [])
    assert len(p.calls) == 1   # no pointless retries
    assert '"limit": "50"' in (tmp_path / "llm" / "limits.json").read_text()


def test_cache_makes_reruns_free(tmp_path):
    msgs = [{"role": "user", "text": "hi"}]
    c1 = client(FakeProvider([reply("ok")]), tmp_path, use_cache=True)
    c1.generate("s", msgs, [])
    c2 = client(FakeProvider([]), tmp_path, use_cache=True)   # empty script: any real call would fail
    assert c2.generate("s", msgs, []).text == "ok"
    assert c2.stats.requests == 0 and c2.stats.cache_hits == 1


def test_run_budget(tmp_path):
    c = client(FakeProvider([reply("a"), reply("b")]), tmp_path, max_requests=1)
    c.generate("s", [{"role": "user", "text": "1"}], [])
    with pytest.raises(QuotaExhausted):
        c.generate("s", [{"role": "user", "text": "2"}], [])


# -- tools ---------------------------------------------------------------------- #

def test_read_lines_blocks_paths_outside_repo(ctx):
    tools = make_tools(ctx)
    assert "error" in tools.call("read_lines", {"path": "../secret.txt", "start": 1, "end": 1})
    assert "error" in tools.call("read_lines", {"path": "pkg/mod.py", "start": 99, "end": 100})
    ok = tools.call("read_lines", {"path": "pkg/mod.py", "start": "2", "end": 3.0})  # coerced
    assert ok["text"].splitlines() == ["2| line 2", "3| line 3"]


def test_read_lines_only_opens_indexed_files(ctx):
    (ctx.root / "pkg" / ".env").write_text("SECRET_KEY=hunter2\n", encoding="utf-8")
    (ctx.root / "pkg" / "notes.txt").write_text("hello\n", encoding="utf-8")
    tools = make_tools(ctx)
    for path in ("pkg/.env", "pkg/notes.txt"):
        r = tools.call("read_lines", {"path": path, "start": 1, "end": 1})
        assert "not an indexed file" in r["error"] and "hunter2" not in str(r)


def test_read_lines_never_reads_git_dir(ctx):
    git = ctx.root / ".git"
    git.mkdir()
    (git / "config").write_text('[remote "origin"]\n  url = https://user:TOKEN@github.com/x/y\n', encoding="utf-8")
    ctx.searcher.chunks.append(dict(ctx.chunks[0], path=".git/config"))  # even if it were somehow indexed
    ctx._indexed = None
    r = make_tools(ctx).call("read_lines", {"path": ".git/config", "start": 1, "end": 2})
    assert r["error"] == "reading inside .git/ is not allowed" and "TOKEN" not in str(r)


def test_read_lines_rejects_symlink_escaping_repo(ctx, tmp_path_factory):
    outside = tmp_path_factory.mktemp("outside") / "secret.py"
    outside.write_text("x = 1\n", encoding="utf-8")
    link = ctx.root / "pkg" / "link.py"
    try:
        link.symlink_to(outside)
    except OSError:
        pytest.skip("creating symlinks needs Developer Mode or admin on Windows")
    r = make_tools(ctx).call("read_lines", {"path": "pkg/link.py", "start": 1, "end": 1})
    assert "no such file in the repository" in r["error"]


def test_registry_reports_bad_calls_instead_of_crashing():
    reg = ToolRegistry([Tool("t", "d", {"type": "object", "properties": {"a": {"type": "integer"}},
                                        "required": ["a"]}, lambda a: {"a": a})])
    assert "unknown tool" in reg.call("nope", {})["error"]
    assert "missing" in reg.call("t", {})["error"]
    assert "unknown argument" in reg.call("t", {"a": 1, "b": 2})["error"]
    assert reg.call("t", {"a": "7"}) == {"a": 7}


def test_find_definition_and_callers(ctx):
    tools = make_tools(ctx)
    d = tools.call("find_definition", {"name": "helper()"})
    assert d["definitions"][0]["location"] == "pkg/mod.py:3-6"
    callers = tools.call("find_callers", {"name": "helper"})
    assert [c["location"] for c in callers["callers"]] == ["pkg/mod.py:5"]   # 'def helper(' excluded


# -- citations ------------------------------------------------------------------ #

def test_bare_ranges_reuse_the_previous_path():
    claims, _ = extract_claims("Done in X [a/b.py:776-795, 832-841; c/d.py:9, 12-14].")
    assert [c.loc for c in claims[0].citations] == ["a/b.py:776-795", "a/b.py:832-841", "c/d.py:9-9", "c/d.py:12-14"]


def test_extract_and_check_citations(ctx):
    answer = ("Validation happens in X [pkg/mod.py:10-12]. It also does Y [pkg/mod.py:40-41; pkg/mod.py:2].\n"
              "- Made up [pkg/nope.py:1-2]\n"
              "General knowledge (not from the repo): frameworks often do this.\n"
              "This sentence states a fact without any citation at all.")
    claims, uncited = extract_claims(answer)
    locs = [c.loc for cl in claims for c in cl.citations]
    assert locs == ["pkg/mod.py:10-12", "pkg/mod.py:40-41", "pkg/mod.py:2-2", "pkg/nope.py:1-2"]
    assert uncited == ["This sentence states a fact without any citation at all."]
    check_exists_and_seen(claims, ctx.root, {"pkg/mod.py": [(9, 12)]})
    flags = {c.loc: (c.exists, c.seen) for cl in claims for c in cl.citations}
    assert flags == {"pkg/mod.py:10-12": (True, True), "pkg/mod.py:40-41": (True, False),
                     "pkg/mod.py:2-2": (True, False), "pkg/nope.py:1-2": (False, False)}


# -- agent eval ---------------------------------------------------------------- #

def test_eval_marks_unanswered_questions_not_run_and_scores_only_answered(ctx, tmp_path):
    import json

    from repomind.evals.agent_eval import format_summary, run_agent_eval
    from repomind.llm.client import RetryPolicy

    qs = tmp_path / "agent.jsonl"
    qs.write_text("".join(json.dumps({"qid": q, "question": f"question {q}?"}) + "\n"
                          for q in ("a1", "a2", "a3", "a4")), encoding="utf-8")
    retrieval = tmp_path / "retrieval.jsonl"
    retrieval.write_text("", encoding="utf-8")
    provider = FakeProvider([
        reply("It is in pkg/mod.py."),                         # a1: answered
        Overloaded("503"),                                    # a2: model error after all retries
        RateLimited("429", daily=True, quota={"quota_id": "RequestsPerDay"}),  # a3: daily quota
    ])                                                        # a4: must never reach the provider
    llm = client(provider, tmp_path, retry=RetryPolicy(max_attempts=1))
    res = run_agent_eval(ctx, make_tools(ctx), llm, None, qs, tmp_path / "out.json",
                         retrieval_eval=retrieval, retrieval_results=tmp_path / "none.json", log=lambda *_: None)

    rows = res["questions"]
    assert rows["a1"]["status"] != "not_run"
    assert (rows["a2"]["status"], rows["a2"]["reason"]) == ("not_run", "error")
    assert (rows["a3"]["status"], rows["a3"]["reason"]) == ("not_run", "quota")
    assert (rows["a4"]["status"], rows["a4"]["reason"]) == ("not_run", "quota")
    assert len(provider.calls) == 3                           # a4 was skipped, not sent
    s = res["summary"]
    assert (s["total"], s["answered"], s["not_run"]) == (4, 1, {"error": 1, "quota": 2})
    assert s["grades"]["wrong"] == 0                          # not_run never counts as wrong
    assert format_summary(s).startswith("Answered 1 of 4")
    assert json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))["summary"] == s
