"""Python chunker built on tree-sitter.

Strategy (per file):
  1. Walk the syntax tree and emit one chunk per *symbol*:
       - function / method: the whole definition incl. decorators and the comment
         block directly above it. Nested functions stay inside their parent.
       - class_skeleton: cites only the class header + docstring. Its text also
         carries an outline of the members (with line numbers) so the class can be
         understood at a glance; the bodies live in their own chunks.
     Definitions inside module-level `if`/`try`/`with` blocks are found too.
  2. Every non-blank line not covered by step 1 is "residual" code. Contiguous
     residual runs become `module` chunks (imports, constants, `if TYPE_CHECKING:`)
     or, inside a class, `class_attributes` chunks (fields, class variables).
     Result: every non-blank line is cited by exactly one chunk.
  3. Anything over the size budget is split into parts at statement boundaries.
"""

from __future__ import annotations

import ast
import inspect
from dataclasses import dataclass, field

import tree_sitter_python as tspython
from tree_sitter import Language, Node, Parser

from repomind.ingest.models import Chunk, FileChunks
from repomind.ingest.source import SourceText
from repomind.ingest.splitting import split_range

PY_LANGUAGE = Language(tspython.language())

_MAX_SIGNATURE = 300
_MAX_DECORATOR = 200
_MAX_DOCSTRING = 2000


@dataclass
class _Symbol:
    type: str
    symbol: str
    qualified_name: str
    parent: str | None
    start: int          # 1-based inclusive
    end: int
    signature: str | None = None
    docstring: str | None = None
    decorators: list[str] = field(default_factory=list)
    text: str | None = None  # only set for class_skeleton (synthesised text)


class PythonChunker:
    language = "python"

    def __init__(self, max_chars: int = 6000):
        self.max_chars = max_chars
        self._parser = Parser(PY_LANGUAGE)

    def chunk(self, path: str, source: bytes) -> FileChunks:
        src = SourceText(source)
        tree = self._parser.parse(source)
        warnings = []
        if tree.root_node.has_error:
            # tree-sitter still gives us a usable tree; we just record it.
            warnings.append("syntax errors present; chunked with error recovery")
        symbols = _PythonFile(path, src, tree.root_node).collect()
        chunks = _to_chunks(path, src, tree.root_node, symbols, self.max_chars)
        return FileChunks(chunks=chunks, warnings=warnings)


# --------------------------------------------------------------------------- #
# Step 1 + 2: find symbols and residual code
# --------------------------------------------------------------------------- #


class _PythonFile:
    def __init__(self, path: str, src: SourceText, root: Node):
        self.path = path
        self.src = src
        self.root = root
        self.symbols: list[_Symbol] = []
        self.class_extents: list[tuple[str, int, int]] = []  # (qname, start, end)

    def collect(self) -> list[_Symbol]:
        self._visit_statements(self.root, parent=None, in_class=False)
        self.symbols.extend(self._residual())
        self.symbols.sort(key=lambda s: (s.start, s.end))
        return self.symbols

    # -- tree walk ---------------------------------------------------------- #

    def _visit_statements(self, node: Node, parent: str | None, in_class: bool) -> None:
        for child in node.named_children:
            self._visit_statement(child, parent, in_class)

    def _visit_statement(self, node: Node, parent: str | None, in_class: bool) -> None:
        outer = node
        decorators: list[Node] = []
        if node.type == "decorated_definition":
            decorators = [d for d in node.named_children if d.type == "decorator"]
            inner = node.child_by_field_name("definition")
            if inner is None:
                return
            node = inner

        if node.type == "function_definition":
            self._add_function(node, outer, decorators, parent, in_class)
        elif node.type == "class_definition":
            self._add_class(node, outer, decorators, parent)
        elif node.type in ("block", "ERROR"):
            self._visit_statements(node, parent, in_class)
        else:
            # Compound statements (if/try/with/for/match...): definitions can hide
            # in their blocks and clauses (elif/else/except/finally/case).
            for sub in node.named_children:
                if sub.type in ("block", "ERROR") or sub.type.endswith("_clause"):
                    self._visit_statement(sub, parent, in_class)

    def _add_function(self, node, outer, decorators, parent, in_class) -> None:
        name = _text(node.child_by_field_name("name")) or "<anonymous>"
        body = node.child_by_field_name("body")
        start, end = self._range(outer)
        self.symbols.append(
            _Symbol(
                type="method" if in_class else "function",
                symbol=name,
                qualified_name=f"{parent}.{name}" if parent else name,
                parent=parent,
                start=start,
                end=end,
                signature=self._header(node, body),
                docstring=_docstring(body)[1] if body is not None else None,
                decorators=[_collapse(_text(d), _MAX_DECORATOR) for d in decorators],
            )
        )

    def _add_class(self, node, outer, decorators, parent) -> None:
        name = _text(node.child_by_field_name("name")) or "<anonymous>"
        qname = f"{parent}.{name}" if parent else name
        body = node.child_by_field_name("body")
        start, full_end = self._range(outer)

        # Citation range = header (possibly multi-line) + docstring, nothing more.
        colon = _first_child(node, ":")
        header_end = (colon.end_point[0] if colon else node.start_point[0]) + 1
        doc_node, doc = _docstring(body) if body is not None else (None, None)
        skel_end = max(header_end, doc_node.end_point[0] + 1 if doc_node else 0)

        text = self.src.slice(start, skel_end)
        outline = self._outline(body, doc_node) if body is not None else []
        if outline:
            text += "\n" + "\n".join(outline)

        self.symbols.append(
            _Symbol(
                type="class_skeleton",
                symbol=name,
                qualified_name=qname,
                parent=parent,
                start=start,
                end=skel_end,
                signature=self._header(node, body),
                docstring=doc,
                decorators=[_collapse(_text(d), _MAX_DECORATOR) for d in decorators],
                text=text,
            )
        )
        self.class_extents.append((qname, start, full_end))
        if body is not None:
            self._visit_statements(body, parent=qname, in_class=True)

    # -- helpers ------------------------------------------------------------ #

    def _range(self, outer: Node) -> tuple[int, int]:
        s0, e0 = outer.start_point[0], outer.end_point[0]
        if outer.end_point[1] == 0 and e0 > s0:
            e0 -= 1
        s0 = self._attach_leading_comments(s0)
        return s0 + 1, e0 + 1

    def _attach_leading_comments(self, row0: int) -> int:
        """Extend upwards over a comment block directly above (no blank line, same indent)."""
        line = self.src.lines[row0]
        indent = len(line) - len(line.lstrip())
        r = row0
        while r > 0:
            prev = self.src.lines[r - 1]
            stripped = prev.lstrip()
            if stripped.startswith("#") and not stripped.startswith("#!") and len(prev) - len(stripped) == indent:
                r -= 1
            else:
                break
        return r

    def _header(self, node: Node, body: Node | None) -> str:
        """`def f(a, b) -> int` / `class A(B)`: source up to the colon, whitespace-collapsed."""
        colon = _first_child(node, ":")
        end = colon.start_byte if colon else (body.start_byte if body else node.end_byte)
        return _collapse(self.src.raw[node.start_byte : end].decode("utf-8", "replace"), _MAX_SIGNATURE)

    def _outline(self, body: Node, doc_node: Node | None) -> list[str]:
        out: list[str] = []
        for st in body.named_children:
            if st.type == "comment" or (doc_node is not None and st.start_byte == doc_node.start_byte):
                continue
            s, e = st.start_point[0] + 1, st.end_point[0] + 1
            line = self.src.line(s)
            indent = line[: len(line) - len(line.lstrip())]
            loc = f"L{s}" if s == e else f"L{s}-{e}"
            inner, decos = st, []
            if st.type == "decorated_definition":
                decos = [d for d in st.named_children if d.type == "decorator"]
                inner = st.child_by_field_name("definition") or st
            if inner.type in ("function_definition", "class_definition"):
                for d in decos:
                    out.append(indent + _text(d).splitlines()[0])
                out.append(f"{indent}{_short_header(inner)}: ...  # {loc}")
            else:
                more = " ..." if e > s else ""
                out.append(f"{indent}{line.strip()}{more}  # {loc}")
        if out:
            first_indent = out[0][: len(out[0]) - len(out[0].lstrip())]
            out.insert(0, f"{first_indent}# --- members (outline only; bodies are separate chunks) ---")
        return out

    def _residual(self) -> list[_Symbol]:
        n = self.src.n
        covered = [False] * (n + 2)
        for s in self.symbols:
            for ln in range(s.start, s.end + 1):
                covered[ln] = True
        owner: list[str | None] = [None] * (n + 2)
        for qname, s, e in sorted(self.class_extents, key=lambda x: x[1]):
            for ln in range(s, e + 1):
                owner[ln] = qname  # inner classes start later, so they overwrite

        runs: list[list] = []
        for ln in range(1, n + 1):
            if covered[ln]:
                continue
            if runs and runs[-1][1] == ln - 1 and runs[-1][2] == owner[ln]:
                runs[-1][1] = ln
            else:
                runs.append([ln, ln, owner[ln]])

        module_name = _module_name(self.path)
        module_doc_line, module_doc = self._module_docstring()
        out = []
        for s, e, cls in runs:
            trimmed = self.src.trim(s, e)
            if trimmed is None:
                continue
            s, e = trimmed
            if cls is None:
                doc = module_doc if module_doc_line and s <= module_doc_line <= e else None
                out.append(_Symbol("module", module_name, module_name, None, s, e, docstring=doc))
            else:
                short = cls.rsplit(".", 1)[-1]
                out.append(_Symbol("class_attributes", short, cls, cls, s, e))
        return out

    def _module_docstring(self) -> tuple[int | None, str | None]:
        node, doc = _docstring(self.root)
        return (node.start_point[0] + 1 if node else None), doc


# --------------------------------------------------------------------------- #
# Step 3: symbols -> chunks (with size-budget splitting)
# --------------------------------------------------------------------------- #


def _to_chunks(path, src: SourceText, root: Node, symbols: list[_Symbol], max_chars: int) -> list[Chunk]:
    depths: dict[int, int] | None = None
    chunks: list[Chunk] = []
    for sym in symbols:
        if sym.type == "class_skeleton":
            ranges = [(sym.start, sym.end)]
        elif src.size(sym.start, sym.end) <= max_chars:
            ranges = [(sym.start, sym.end)]
        else:
            if depths is None:
                depths = _line_depths(root, src)
            ranges = []
            for s, e in split_range(src.line_lengths, sym.start, sym.end, max_chars, depths):
                trimmed = src.trim(s, e)
                if trimmed:
                    ranges.append(trimmed)

        for i, (s, e) in enumerate(ranges):
            chunks.append(
                Chunk(
                    path=path,
                    language="python",
                    type=sym.type,
                    symbol=sym.symbol,
                    qualified_name=sym.qualified_name,
                    parent=sym.parent,
                    start_line=s,
                    end_line=e,
                    part=i + 1,
                    num_parts=len(ranges),
                    signature=sym.signature,
                    docstring=sym.docstring if i == 0 else None,
                    decorators=sym.decorators,
                    text=sym.text if sym.text is not None else src.slice(s, e),
                )
            )
    return chunks


def _line_depths(root: Node, src: SourceText) -> dict[int, int]:
    """{line: depth of the shallowest syntax node that *starts* that line}.

    Used as the break cost for splitting: a line where a shallow node (e.g. a
    statement directly in the function body) begins is a cleaner cut than one
    deep inside an expression. We don't descend into strings so we never cut a
    docstring in half, and only multi-line nodes can start other lines.
    """
    depth: dict[int, int] = {}
    stack = [(root, 0)]
    while stack:
        node, d = stack.pop()
        r, c = node.start_point
        if node.is_named and c == src.indent_bytes(r):
            row = r + 1
            if d < depth.get(row, 1 << 30):
                depth[row] = d
        if node.type != "string" and node.end_point[0] > r:
            stack.extend((ch, d + 1) for ch in node.children)
    return depth


# --------------------------------------------------------------------------- #
# Small pure helpers
# --------------------------------------------------------------------------- #


def _text(node: Node | None) -> str:
    return node.text.decode("utf-8", "replace") if node is not None and node.text is not None else ""


def _collapse(s: str, limit: int) -> str:
    s = " ".join(s.split())
    return s if len(s) <= limit else s[: limit - 1] + "…"


def _first_child(node: Node, type_: str) -> Node | None:
    for c in node.children:
        if c.type == type_:
            return c
    return None


def _docstring(body: Node) -> tuple[Node | None, str | None]:
    """First statement of a block/module, if it is a bare string literal."""
    for st in body.named_children:
        if st.type == "comment":
            continue
        if st.type == "expression_statement" and st.named_child_count == 1 and st.named_children[0].type == "string":
            raw = _text(st.named_children[0])
            try:
                value = ast.literal_eval(raw)
                doc = inspect.cleandoc(value) if isinstance(value, str) else raw
            except (ValueError, SyntaxError):
                doc = raw.strip("\"'")
            return st, doc[:_MAX_DOCSTRING]
        return None, None
    return None, None


def _short_header(node: Node) -> str:
    """Compact one-line header for the class outline: `async def f(a, b)` / `class X(Base)`."""
    name = _text(node.child_by_field_name("name"))
    if node.type == "class_definition":
        kw, params = "class", node.child_by_field_name("superclasses")
    else:
        kw = "async def" if any(c.type == "async" for c in node.children) else "def"
        params = node.child_by_field_name("parameters")
    ptxt = ""
    if params is not None:
        raw = _text(params)
        ptxt = raw if "\n" not in raw and len(raw) <= 100 else "(...)"
    return f"{kw} {name}{ptxt}"


def _module_name(path: str) -> str:
    p = path[:-3] if path.endswith(".py") else path
    parts = p.split("/")
    if parts[-1] == "__init__" and len(parts) > 1:
        parts = parts[:-1]
    return ".".join(parts)
