from repomind.ingest.dedup import flag_near_duplicates
from repomind.ingest.models import Chunk
from repomind.ingest.repo import classify_role


def make(id_, path, text, role="source"):
    return Chunk(id=id_, path=path, language="python", role=role, type="function",
                 symbol="f", qualified_name="f", start_line=1, end_line=1, text=text)


def http_method(verb: str) -> str:
    lines = [f"def {verb.lower()}(self, path, *, response_model=None, status_code=None):"]
    lines.append(f'    """Add a path operation using an HTTP {verb} operation."""')
    for i in range(30):
        lines.append(f"    option_{i} = configure(path, response_model, status_code, index={i})")
    lines.append(f'    return self.api_route(path, methods=["{verb}"], response_model=response_model)')
    return "\n".join(lines)


def test_near_duplicates_flagged_not_removed():
    post = make("a", "routing.py", http_method("POST"))
    put = make("b", "routing.py", http_method("PUT"))
    other = make("c", "other.py", "\n".join(f"x{i} = load_settings('{i}') or default" for i in range(40)))
    tiny1 = make("d", "t1.py", "def f():\n    return 1")
    tiny2 = make("e", "t2.py", "def f():\n    return 1")
    chunks = [post, put, other, tiny1, tiny2]

    stats = flag_near_duplicates(chunks)

    assert len(chunks) == 5                       # nothing deleted
    assert post.near_duplicate_of is None         # canonical
    assert put.near_duplicate_of == "a"
    assert 0.85 <= put.near_duplicate_score < 1.0
    assert other.near_duplicate_of is None
    assert tiny1.near_duplicate_of is None and tiny2.near_duplicate_of is None  # below min size
    assert stats["flagged_chunks"] == 1


def test_canonical_prefers_source_over_tests():
    test_copy = make("t", "a_tests.py", http_method("POST"), role="test")
    source = make("s", "z_source.py", http_method("POST"), role="source")
    flag_near_duplicates([test_copy, source])
    assert source.near_duplicate_of is None
    assert test_copy.near_duplicate_of == "s"


def test_no_transitive_chaining():
    """A~B and B~C but A!~C: C must not be flagged as a duplicate of A."""
    def line(i, changed=False):
        return (f"other_{i} = transform_{i}(delta_{i}, beta, gamma)" if changed
                else f"value_{i} = compute_{i}(alpha_{i}, beta, gamma)")
    a = [line(i) for i in range(60)]
    b = [line(i, i < 3) for i in range(60)]
    c = [line(i, i < 3 or i >= 57) for i in range(60)]
    A, B, C = (make(n, f"{n}.py", "\n".join(t)) for n, t in (("a", a), ("b", b), ("c", c)))

    flag_near_duplicates([A, B, C])

    assert A.near_duplicate_of is None
    assert B.near_duplicate_of == "a" and B.near_duplicate_score >= 0.85
    assert C.near_duplicate_of is None  # only B is close to C, and B is itself flagged


def test_roles():
    assert classify_role("fastapi/routing.py") == "source"
    assert classify_role("tests/test_routing.py") == "test"
    assert classify_role("docs_src/first_steps/tutorial001_py39.py") == "example"
    assert classify_role("scripts/docs.py") == "script"
    assert classify_role("docs/en/docs/index.md") == "docs"
    assert classify_role("README.md") == "docs"
