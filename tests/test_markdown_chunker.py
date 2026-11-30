from pathlib import Path

from repomind.ingest.chunkers.markdown import MarkdownChunker
from repomind.ingest.source import SourceText

FIXTURE = Path(__file__).parent / "fixtures" / "sample_doc.md"


def test_sections_merge_empty_headings_and_ignore_code_fences():
    out = MarkdownChunker().chunk("docs/en/docs/page.md", FIXTURE.read_bytes()).chunks
    assert [(c.qualified_name, c.start_line, c.end_line) for c in out] == [
        ("Title", 1, 3),
        ("Title > Empty heading > Real section", 5, 16),  # bare heading folded in; "# not a heading" ignored
        ("Title > Last", 18, 20),                         # mkdocs anchor stripped
    ]
    assert out[1].symbol == "Real section"
    assert out[1].parent == "Title > Empty heading"
    assert out[1].references == ["../../docs_src/example/tutorial001.py"]
    src = SourceText(FIXTURE.read_bytes())
    for c in out:
        assert c.type == "doc_section"
        assert c.text == src.slice(c.start_line, c.end_line)


def test_oversized_section_splits_on_paragraphs():
    paras = "\n\n".join(f"Paragraph {i} " + "word " * 20 for i in range(20))
    source = f"# Big\n\n{paras}\n".encode()
    out = MarkdownChunker(max_chars=400).chunk("big.md", source).chunks
    assert len(out) > 1
    for c in out[1:]:
        assert c.text.startswith("Paragraph")
