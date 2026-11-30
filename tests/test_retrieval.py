"""Unit tests for the retrieval building blocks (no model downloads needed)."""

from repomind.evals.retrieval_eval import question_metrics
from repomind.retrieval.bm25 import BM25
from repomind.retrieval.embed import token_budget_batches
from repomind.retrieval.hybrid import collapse_and_weight, rrf_fuse
from repomind.retrieval.text import index_text, tokenize


def test_tokenize_keeps_identifiers_whole_and_split():
    assert tokenize("get_request_handler") == ["get_request_handler", "get", "request", "handler"]
    assert tokenize("OAuth2PasswordBearer") == ["oauth2passwordbearer", "oauth2", "password", "bearer"]
    assert tokenize("HTTPBasic") == ["httpbasic", "http", "basic"]
    assert tokenize("How does the Depends work?") == ["depends", "work"]  # stopwords dropped


def test_index_text_header():
    chunk = {"path": "fastapi/routing.py", "type": "method", "qualified_name": "APIRouter.put",
             "signature": "def put(self, path)", "text": "body"}
    assert index_text(chunk) == "fastapi/routing.py | method APIRouter.put | def put(self, path)\nbody"
    doc = {"path": "docs/x.md", "type": "doc_section", "qualified_name": "A > B", "text": "t"}
    assert index_text(doc).startswith("docs/x.md | docs: A > B")


def test_bm25_prefers_rare_terms_and_ignores_missing():
    docs = [["self", "return", "value"], ["self", "dependency_cache", "lookup"], ["self", "self", "self"]]
    bm = BM25(docs)
    top = bm.top(["dependency_cache", "self"], n=3)
    assert top[0][0] == 1                       # rare term dominates
    assert bm.top(["nonexistent"], n=3) == []   # no positive score -> no results


def test_rrf_rewards_agreement():
    scores = rrf_fuse([[1, 2, 3], [2, 1, 4]], k=60)
    assert scores[2] == scores[1] > scores[3] > 0
    assert abs(scores[1] - (1 / 61 + 1 / 62)) < 1e-12


def test_collapse_keeps_best_and_role_weights_apply():
    scores = {0: 0.03, 1: 0.05, 2: 0.04}
    representative = [0, 0, 2]                  # chunk 1 is a near-duplicate of chunk 0
    roles = ["source", "test", "test"]
    out = collapse_and_weight(scores, representative, roles, {"source": 1.0, "test": 0.5})
    assert out == {0: 0.05, 2: 0.02}


def test_token_budget_batches_sorted_and_within_budget():
    lengths = [10, 500, 30, 2000, 40, 1000]
    batches = token_budget_batches(lengths, budget=2048)
    flat = [i for b in batches for i in b]
    assert sorted(flat) == list(range(len(lengths)))
    assert [lengths[i] for i in flat] == sorted(lengths, reverse=True)   # longest first
    for b in batches:
        assert len(b) * max(lengths[i] for i in b) <= 2048 or len(b) == 1


def test_metrics():
    m = question_metrics(["x", "a", "y", "z", "b", "c"], {"a", "b", "q"})
    assert m["recall@5"] == 2 / 3 and m["hit@5"] == 1.0 and m["mrr@10"] == 0.5
    assert question_metrics(["x"], {"a"})["mrr@10"] == 0.0
