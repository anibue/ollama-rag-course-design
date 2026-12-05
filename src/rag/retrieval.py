"""Hybrid retrieval: jieba BM25 plus vector search, fused with reciprocal rank fusion."""
from typing import List

import jieba
import numpy as np
from llama_index.core.base.base_retriever import BaseRetriever
from llama_index.core.llms import MockLLM
from llama_index.core.retrievers import QueryFusionRetriever
from llama_index.core.schema import NodeWithScore, QueryBundle
from rank_bm25 import BM25Okapi


def _tokenize(text: str) -> List[str]:
    """One tokenizer path shared by corpus and query (spec amendment #2)."""
    return jieba.lcut(text)


class JiebaBM25Retriever(BaseRetriever):
    """BM25 over jieba tokens; corpus and queries go through the same cutter."""

    def __init__(self, nodes, top_k: int = 10):
        self._nodes = list(nodes)
        self._top_k = top_k
        self._bm25 = (
            BM25Okapi([_tokenize(n.get_content()) for n in self._nodes])
            if self._nodes
            else None
        )
        super().__init__()

    def _retrieve(self, query_bundle: QueryBundle) -> List[NodeWithScore]:
        if self._bm25 is None:  # empty corpus: degrade to no hits, not a crash
            return []
        scores = self._bm25.get_scores(_tokenize(query_bundle.query_str))
        order = np.argsort(scores)[::-1][: self._top_k]
        return [
            NodeWithScore(node=self._nodes[i], score=float(scores[i]))
            for i in order
        ]


def build_retrievers(index, fusion_top_k: int):
    """Vector retriever plus jieba BM25 over the same node set."""
    vector_retriever = index.as_retriever(similarity_top_k=fusion_top_k)
    bm25_retriever = JiebaBM25Retriever(
        list(index.docstore.docs.values()), top_k=fusion_top_k
    )
    return vector_retriever, bm25_retriever


def fuse(vector_retriever, bm25_retriever, top_k: int, llm=None) -> QueryFusionRetriever:
    """Two recall paths merged by reciprocal rank fusion (k=60 built in).

    QueryFusionRetriever eagerly resolves a default LLM when llm is None;
    with num_queries=1 the llm is never called, so a core-builtin mock
    satisfies that resolution without the openai extra or any network.
    shortcut: pass a real llm before ever raising num_queries above 1, P4
    """
    return QueryFusionRetriever(
        [vector_retriever, bm25_retriever],
        llm=llm or MockLLM(),
        mode="reciprocal_rerank",
        similarity_top_k=top_k,
        num_queries=1,  # disables LLM query generation (spec §4.1)
    )
