"""Rerank postprocessor backed by Ollama /api/rerank, with silent degradation.

Tier chain (spec 4.3): native endpoint -> plain RRF output. The community
adapter tier stays config-only in P1.
"""
from typing import List, Optional

import requests
from llama_index.core.postprocessor.types import BaseNodePostprocessor
from llama_index.core.schema import NodeWithScore, QueryBundle

from src.rag import config


class OllamaRerank(BaseNodePostprocessor):
    """Reorder fused candidates by the Ollama rerank endpoint; pass through
    unchanged whenever the endpoint is missing, refused, or slow."""

    top_n: int = config.RERANK_TOP_N
    model: str = config.RERANK_MODEL
    timeout: float = 30.0

    def _postprocess_nodes(
        self, nodes: List[NodeWithScore], query_bundle: QueryBundle
    ) -> List[NodeWithScore]:
        if not nodes:
            return nodes
        payload = {
            "model": self.model,
            "query": query_bundle.query_str,
            "documents": [n.node.get_content() for n in nodes],
        }
        try:
            resp = requests.post(
                f"{config.OLLAMA_BASE_URL}/api/rerank", json=payload, timeout=self.timeout
            )
            resp.raise_for_status()
            results = resp.json()["results"]
        except (requests.RequestException, KeyError, ValueError) as exc:
            print(f"rerank unavailable ({exc}); passing through unranked")
            return nodes
        ranked = sorted(results, key=lambda r: r["relevance_score"], reverse=True)
        try:
            return [nodes[r["index"]] for r in ranked[: self.top_n]]
        except (KeyError, IndexError) as exc:
            print(f"rerank response malformed ({exc}); passing through unranked")
            return nodes


def ollama_rerank_available(base_url: str) -> bool:
    """Tiny POST probe: does the native /api/rerank endpoint answer?"""
    try:
        resp = requests.post(
            f"{base_url}/api/rerank",
            json={"model": config.RERANK_MODEL, "query": "probe", "documents": ["probe"]},
            timeout=5,
        )
        return resp.status_code == 200
    except requests.RequestException:
        return False


def get_rerank_postprocessor() -> Optional[OllamaRerank]:
    """Native tier when available; None means keep plain RRF order."""
    if config.RERANK_BACKEND == "off":
        return None
    if not ollama_rerank_available(config.OLLAMA_BASE_URL):
        print("rerank backend unavailable; staying with RRF order")
        return None
    return OllamaRerank()
