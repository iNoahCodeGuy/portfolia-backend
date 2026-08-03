"""Unit tests for PgVectorRetriever threshold plumbing.

Hermetic: the OpenAI embed step and the Supabase RPC are both faked, so
these verify what the retriever sends to `match_kb_chunks` and how it maps
results: the default comes from retrieval_constants (one permissive recall
pass; the strict check is validate_grounding's gate), the threshold is
overridable per call, and an empty RPC result maps to an empty list.
"""

from typing import Any, Dict, List

import pytest

from assistant.retrieval.pgvector_retriever import PgVectorRetriever
from assistant.retrieval.retrieval_constants import RETRIEVAL_SIMILARITY_THRESHOLD


class FakeRpcResult:
    def __init__(self, data):
        self.data = data

    def execute(self):
        return self


class FakeSupabase:
    def __init__(self, data: List[Dict[str, Any]]):
        self._data = data
        self.calls: List[Dict[str, Any]] = []

    def rpc(self, fn_name: str, params: Dict[str, Any]):
        self.calls.append({"fn": fn_name, "params": params})
        return FakeRpcResult(self._data)


@pytest.fixture
def retriever(monkeypatch: pytest.MonkeyPatch) -> PgVectorRetriever:
    r = PgVectorRetriever()
    monkeypatch.setattr(r, "embed", lambda text: [0.1] * 1536)
    return r


def _wire(retriever: PgVectorRetriever, data: List[Dict[str, Any]]) -> FakeSupabase:
    fake = FakeSupabase(data)
    retriever.supabase_client = fake
    return fake


def test_default_threshold_comes_from_the_constants_module(retriever):
    """No second number: the RPC gets exactly RETRIEVAL_SIMILARITY_THRESHOLD.

    A literal default in the retriever is what let 0.50 and 0.7 drift away
    from the canonical constant and contradict it in the same file.
    """
    fake = _wire(retriever, [{"content": "x", "similarity": 0.9}])
    retriever.retrieve("what did noah build?")

    call = fake.calls[0]
    assert call["fn"] == "match_kb_chunks"
    assert call["params"]["match_threshold"] == pytest.approx(RETRIEVAL_SIMILARITY_THRESHOLD)


def test_threshold_override_reaches_the_rpc(retriever):
    """A per-call threshold overrides the default all the way to the RPC."""
    fake = _wire(retriever, [{"content": "x", "similarity": 0.35}])
    retriever.retrieve("broad query", threshold=0.45)

    assert fake.calls[0]["params"]["match_threshold"] == pytest.approx(0.45)


def test_empty_rpc_result_returns_empty_list(retriever):
    _wire(retriever, [])
    assert retriever.retrieve("nothing matches this") == []


def test_chunks_are_returned_as_given(retriever):
    rows = [
        {"content": "chunk a", "similarity": 0.91, "section": "career"},
        {"content": "chunk b", "similarity": 0.72, "section": "projects"},
    ]
    _wire(retriever, rows)
    assert retriever.retrieve("noah career") == rows


def test_empty_embedding_short_circuits(retriever, monkeypatch):
    """No embedding → no RPC call, empty result (fail quiet, not crash)."""
    fake = _wire(retriever, [{"content": "x", "similarity": 0.9}])
    monkeypatch.setattr(retriever, "embed", lambda text: [])
    assert retriever.retrieve("query") == []
    assert fake.calls == []
