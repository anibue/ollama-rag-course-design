"""Offline test doubles shared across the suite (deterministic, zero network)."""
import hashlib

from llama_index.core.embeddings import BaseEmbedding


def _vec(text: str):
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return [b / 255.0 for b in digest]


class MockEmbedder(BaseEmbedding):
    """sha256(text) -> fixed 32-dim vector: same text same vector, no network."""

    def _get_query_embedding(self, query: str):
        return _vec(query)

    def _get_text_embedding(self, text: str):
        return _vec(text)

    async def _aget_query_embedding(self, query: str):
        return _vec(query)

    async def _aget_text_embedding(self, text: str):
        return _vec(text)
