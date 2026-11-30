from pathlib import Path

import pytest

from repomind.ingest.chunkers.python import PythonChunker
from repomind.ingest.source import SourceText

FIXTURE = Path(__file__).parent / "fixtures" / "sample_module.py"
PATH = "pkg/sample_module.py"


@pytest.fixture(scope="module")
def chunks():
    return PythonChunker().chunk(PATH, FIXTURE.read_bytes()).chunks


def summary(chunks):
    return [(c.type, c.qualified_name, c.start_line, c.end_line) for c in chunks]


def test_exact_symbols_and_line_ranges(chunks):
    assert summary(chunks) == [
        ("module", "pkg.sample_module", 1, 4),
        ("function", "add", 7, 10),               # leading comment attached
        ("class_skeleton", "Greeter", 13, 18),    # decorator + header + docstring only
        ("class_attributes", "Greeter", 20, 20),
        ("method", "Greeter.greet", 22, 25),      # nested `inner` stays inside
        ("method", "Greeter.agreet", 27, 28),
        ("module", "pkg.sample_module", 31, 31),  # the `if` line itself
        ("function", "maybe", 32, 33),            # def inside a module-level if
    ]


def test_text_matches_cited_lines(chunks):
    """The citation invariant: text is exactly the cited lines (except skeletons)."""
    src = SourceText(FIXTURE.read_bytes())
    for c in chunks:
        if c.type != "class_skeleton":
            assert c.text == src.slice(c.start_line, c.end_line), c.qualified_name


def test_every_nonblank_line_cited_exactly_once(chunks):
    src = SourceText(FIXTURE.read_bytes())
    counts = [0] * (src.n + 1)
    for c in chunks:
        for ln in range(c.start_line, c.end_line + 1):
            counts[ln] += 1
    for ln in range(1, src.n + 1):
        expected = 0 if src.is_blank(ln) else 1
        assert counts[ln] == expected or (expected == 0 and counts[ln] <= 1), f"line {ln}"


def test_metadata(chunks):
    by = {(c.type, c.qualified_name): c for c in chunks}
    add = by[("function", "add")]
    assert add.signature == "def add(a, b)"
    assert add.docstring == "Return a + b."
    assert add.parent is None

    skel = by[("class_skeleton", "Greeter")]
    assert skel.decorators == ["@decorator"]
    assert skel.signature == "class Greeter(Base)"
    assert skel.docstring == "Greets people.\n\nLonger description."
    assert 'greeting: str = "hello"  # L20' in skel.text
    assert "def greet(self, name): ...  # L22-25" in skel.text
    assert "async def agreet(self, name): ...  # L27-28" in skel.text

    assert by[("method", "Greeter.greet")].parent == "Greeter"
    modules = [c for c in chunks if c.type == "module"]
    assert modules[0].docstring == "Sample module used by the chunker tests."
    assert modules[1].docstring is None


def test_crlf_gives_identical_results(chunks):
    crlf = FIXTURE.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
    crlf_chunks = PythonChunker().chunk(PATH, crlf).chunks
    assert summary(crlf_chunks) == summary(chunks)
    assert all("\r" not in c.text for c in crlf_chunks)


def test_oversized_function_is_split_at_statement_boundaries():
    body = "".join(f"    value_{i} = compute({i})\n" for i in range(60))
    source = f"def big():\n{body}".encode()
    out = PythonChunker(max_chars=300).chunk("big.py", source).chunks
    src = SourceText(source)

    assert len(out) > 1
    assert all(c.qualified_name == "big" and c.num_parts == len(out) for c in out)
    assert [c.part for c in out] == list(range(1, len(out) + 1))
    assert out[0].start_line == 1 and out[-1].end_line == 61
    for prev, nxt in zip(out, out[1:]):
        assert nxt.start_line == prev.end_line + 1            # contiguous, no overlap
    for c in out:
        assert len(c.text) + 1 <= 300                          # within budget
        assert c.text == src.slice(c.start_line, c.end_line)
        assert c.signature == "def big()"                      # every part knows its symbol


def test_syntax_error_is_tolerated():
    source = b"def good():\n    return 1\n\n\ndef bad(:\n    pass\n\n\ndef also_good():\n    return 2\n"
    result = PythonChunker().chunk("broken.py", source)
    names = {(c.qualified_name, c.start_line, c.end_line) for c in result.chunks if c.type == "function"}
    assert ("good", 1, 2) in names
    assert ("also_good", 9, 10) in names
    assert result.warnings
