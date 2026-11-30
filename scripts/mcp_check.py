"""End-to-end check of the MCP server over real stdio (the same path Claude Code uses).

Usage:  python scripts/mcp_check.py [--data-dir D:/projects/repomind/data]

Starts `repomind mcp` as a subprocess, lists its tools, calls each one on the real
indexed repo, and checks that forbidden reads are refused.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

import anyio
from mcp import Client
from mcp.client.stdio import StdioServerParameters


def _exe() -> str:
    found = shutil.which("repomind") or str(Path(sys.executable).with_name("repomind.exe"))
    return found


async def main(data_dir: Path) -> int:
    params = StdioServerParameters(command=_exe(), args=["mcp", "--data-dir", str(data_dir.resolve())])
    failures = 0

    def check(label: str, ok: bool, detail: str = "") -> None:
        nonlocal failures
        failures += 0 if ok else 1
        print(f"  [{'PASS' if ok else 'FAIL'}] {label}{(' - ' + detail) if detail else ''}")

    t0 = time.perf_counter()
    async with Client(params, read_timeout_seconds=180) as client:
        print(f"connected to {client.server_info.name} {client.server_info.version} in {time.perf_counter() - t0:.1f}s")
        tools = (await client.list_tools()).tools
        print("tools:", ", ".join(t.name for t in tools))
        check("4 read-only tools", len(tools) == 4 and all(t.annotations.read_only_hint for t in tools))

        t = time.perf_counter()
        r = await client.call_tool("find_definition", {"name": "solve_dependencies"})
        loc = r.structured_content["definitions"][0]["location"] if not r.is_error else r.content[0].text
        check("find_definition(solve_dependencies)", loc.startswith("fastapi/dependencies/utils.py:671"),
              f"{loc} (first call loads the index: {time.perf_counter() - t:.1f}s)")

        r = await client.call_tool("read_lines", {"path": "fastapi/dependencies/utils.py", "start": 746, "end": 748})
        check("read_lines(utils.py:746-748)", not r.is_error and "dependency_cache" in r.structured_content["text"],
              r.structured_content["text"].splitlines()[0].strip() if not r.is_error else r.content[0].text)

        t = time.perf_counter()
        r = await client.call_tool("search", {"query": "where are dependencies cached per request", "k": 3})
        top = [x["location"] for x in r.structured_content["results"]] if not r.is_error else r.content[0].text
        check("search(...)", not r.is_error and len(top) == 3, f"{top} ({time.perf_counter() - t:.1f}s, loads bge-small)")

        r = await client.call_tool("find_callers", {"name": "request_params_to_args"})
        check("find_callers(request_params_to_args)", not r.is_error and r.structured_content["total"] >= 4,
              f"{r.structured_content['total']} call sites" if not r.is_error else r.content[0].text)

        for path in (".git/config", "pyproject.toml", "../../README.md"):
            r = await client.call_tool("read_lines", {"path": path, "start": 1, "end": 5})
            check(f"refuses read_lines({path})", r.is_error, r.content[0].text[:90])

    print(f"\n{'ALL CHECKS PASSED' if not failures else f'{failures} CHECK(S) FAILED'} "
          f"({time.perf_counter() - t0:.1f}s total)")
    return 1 if failures else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parents[1] / "data")
    sys.exit(anyio.run(main, ap.parse_args().data_dir))
