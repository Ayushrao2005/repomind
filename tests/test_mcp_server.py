"""MCP server tests with the SDK's in-memory Client: no subprocess, no models, no network."""

import json

import pytest
from mcp import Client

from repomind.mcp_server import build_server
from repomind.tools.code_tools import RepoContext, make_tools


class FakeSearcher:
    def __init__(self, chunks):
        self.chunks = chunks

    def search(self, query, **kw):
        class Hit:
            def __init__(self, c):
                self.chunk = c
        return [Hit(c) for c in self.chunks if query.lower() in c["text"].lower()]


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def registry(tmp_path):
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "mod.py").write_text("def helper():\n    return run(1)\n", encoding="utf-8")
    (tmp_path / "pkg" / ".env").write_text("SECRET=hunter2\n", encoding="utf-8")
    chunks = [{"path": "pkg/mod.py", "type": "function", "qualified_name": "helper", "symbol": "helper",
               "role": "source", "part": 1, "num_parts": 1, "start_line": 1, "end_line": 2,
               "language": "python", "signature": "def helper()", "text": "def helper():\n    return run(1)"}]
    ctx = RepoContext(name="demo", root=tmp_path.resolve(), commit="abc1234", searcher=FakeSearcher(chunks))
    return make_tools(ctx)


@pytest.fixture
def server(registry):
    return build_server(lambda: registry, repo="demo", commit="abc1234")


@pytest.mark.anyio
async def test_lists_exactly_the_registry_tools_with_identical_schemas(server, registry):
    async with Client(server, raise_exceptions=True) as client:
        tools = (await client.list_tools()).tools
    assert [t.name for t in tools] == [s.name for s in registry.specs()]
    for t, s in zip(tools, registry.specs()):
        assert t.input_schema == s.parameters and t.description == s.description
        assert t.annotations.read_only_hint is True and t.annotations.destructive_hint is False


@pytest.mark.anyio
async def test_tools_return_structured_and_text_content(server):
    async with Client(server, raise_exceptions=True) as client:
        res = await client.call_tool("read_lines", {"path": "pkg/mod.py", "start": 1, "end": 2})
        found = await client.call_tool("find_definition", {"name": "helper"})
    assert not res.is_error
    assert res.structured_content["text"] == "1| def helper():\n2|     return run(1)"
    assert json.loads(res.content[0].text) == res.structured_content     # spec: send both forms
    assert found.structured_content["definitions"][0]["location"] == "pkg/mod.py:1-2"


@pytest.mark.anyio
@pytest.mark.parametrize("args, message", [
    ({"path": "../outside.py", "start": 1, "end": 1}, "no such file in the repository"),
    ({"path": "pkg/.env", "start": 1, "end": 1}, "not an indexed file"),
    ({"path": "pkg/mod.py"}, "missing required argument"),
    ({"path": "pkg/mod.py", "start": 1, "end": 1, "mode": "w"}, "unknown argument"),
])
async def test_unsafe_or_bad_calls_are_tool_errors_not_crashes(server, args, message):
    async with Client(server, raise_exceptions=True) as client:
        res = await client.call_tool("read_lines", args)
        still_alive = await client.call_tool("find_definition", {"name": "helper"})
    assert res.is_error and message in res.content[0].text and "hunter2" not in res.content[0].text
    assert not still_alive.is_error


@pytest.mark.anyio
async def test_unknown_tool_and_no_ask_tool(server):
    async with Client(server, raise_exceptions=True) as client:
        names = {t.name for t in (await client.list_tools()).tools}
        res = await client.call_tool("ask", {"question": "anything"})
    assert "ask" not in names                       # deliberately not exposed
    assert res.is_error and "unknown tool" in res.content[0].text


@pytest.mark.anyio
async def test_loader_exception_is_reported_not_fatal(registry):
    calls = {"n": 0}

    def flaky():
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("index missing")
        return registry

    srv = build_server(flaky, tool_specs=registry)
    async with Client(srv, raise_exceptions=True) as client:
        first = await client.call_tool("find_definition", {"name": "helper"})
        second = await client.call_tool("find_definition", {"name": "helper"})
    assert first.is_error and "index missing" in first.content[0].text
    assert not second.is_error
