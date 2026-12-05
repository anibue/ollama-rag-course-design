"""Offline tests for the Ollama rerank postprocessor degrade chain."""
import pytest
import requests
from llama_index.core.schema import NodeWithScore, QueryBundle, TextNode

from src.rag import rerank


def _node(i: int) -> NodeWithScore:
    n = TextNode(id_=f"n{i}", text=f"chunk {i}")
    n.metadata = {"source": f"doc{i}.md"}
    return NodeWithScore(node=n, score=0.1 * i)


@pytest.fixture()
def three_nodes():
    return [_node(i) for i in range(3)]


def _raiser(exc):
    def _post(*args, **kwargs):
        raise exc
    return _post


class _Resp:
    def __init__(self, status_code, payload=None):
        self.status_code = status_code
        self._payload = payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code}")

    def json(self):
        return self._payload


@pytest.mark.parametrize("exc", [requests.ConnectionError, requests.Timeout])
def test_network_failure_degrades_to_original_order(exc, three_nodes, monkeypatch):
    monkeypatch.setattr(rerank.requests, "post", _raiser(exc))
    out = rerank.OllamaRerank(top_n=2)._postprocess_nodes(three_nodes, QueryBundle("q"))
    assert out is three_nodes


def test_http_404_degrades_to_original_order(three_nodes, monkeypatch):
    monkeypatch.setattr(rerank.requests, "post", lambda *a, **k: _Resp(404))
    out = rerank.OllamaRerank(top_n=2)._postprocess_nodes(three_nodes, QueryBundle("q"))
    assert out is three_nodes


def test_success_reorders_and_cuts(three_nodes, monkeypatch):
    payload = {"results": [
        {"index": 2, "relevance_score": 0.9},
        {"index": 0, "relevance_score": 0.5},
    ]}
    monkeypatch.setattr(rerank.requests, "post", lambda *a, **k: _Resp(200, payload))
    out = rerank.OllamaRerank(top_n=2)._postprocess_nodes(three_nodes, QueryBundle("q"))
    assert out[0] is three_nodes[2] and out[1] is three_nodes[0]
    assert len(out) == 2


def test_backend_off_returns_none(monkeypatch):
    monkeypatch.setattr(rerank.config, "RERANK_BACKEND", "off")
    assert rerank.get_rerank_postprocessor() is None


def test_probe_failure_returns_none(monkeypatch):
    monkeypatch.setattr(rerank.config, "RERANK_BACKEND", "auto")
    monkeypatch.setattr(rerank, "ollama_rerank_available", lambda base_url: False)
    assert rerank.get_rerank_postprocessor() is None
