"""Offline tests for hybrid retrieval: jieba BM25 plus vector, fused with RRF."""
import pytest

from src.rag import ingestion, retrieval
from tests.fakes import MockEmbedder

ALPHA_TEXT = "操作系统是管理计算机硬件与软件资源的系统程序，负责进程调度与内存管理。"
BETA_TEXT = "Database systems store and query structured records."
# Ruling: a third doc makes query terms appearing in 1 of 3 docs carry
# positive BM25 idf; with 2 docs, 1-of-2 terms score exactly 0 (idf
# log(N-n+0.5)-log(n+0.5) == 0) and rank order degenerates to a tie.
GAMMA_TEXT = "数据库系统用于存储与检索结构化数据。"


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    data_dir = tmp_path_factory.mktemp("data")
    (data_dir / "alpha.md").write_text(ALPHA_TEXT, encoding="utf-8")
    (data_dir / "beta.md").write_text(BETA_TEXT, encoding="utf-8")
    (data_dir / "gamma.md").write_text(GAMMA_TEXT, encoding="utf-8")
    store = tmp_path_factory.mktemp("store")
    index = ingestion.build_index(
        str(data_dir), MockEmbedder(), str(store), "test_kb"
    )
    return index


def test_chinese_query_hits_relevant_node(built):
    vector, bm25 = retrieval.build_retrievers(built, fusion_top_k=2)
    # Ruling: under a semanticless fake embedder, RRF ranks the two docs in an
    # exact tie (1/61 + 1/62 each), so rank order is asserted on the BM25 leg
    # (deterministic: only alpha contains the query tokens) and membership on
    # the fused result.
    hits = bm25.retrieve("什么是操作系统")
    assert hits[0].node.metadata["source"] == "alpha.md"

    fused = retrieval.fuse(vector, bm25, top_k=4)
    out = fused.retrieve("什么是操作系统")
    sources = {n.node.metadata["source"] for n in out}
    # membership, not full set: each leg recalls only top-2 of 3 docs, so the
    # exact fused set depends on the (semanticless) vector leg's arbitrary
    # ranking; what must hold is that fusion does not drop the relevant doc.
    assert "alpha.md" in sources


def test_one_empty_path_does_not_raise(built):
    vector, bm25 = retrieval.build_retrievers(built, fusion_top_k=2)
    fused = retrieval.fuse(vector, bm25, top_k=4)
    res = fused.retrieve("完全不存在的词")
    assert isinstance(res, list)


def test_corpus_and_query_share_tokenizer(built):
    vector, bm25 = retrieval.build_retrievers(built, fusion_top_k=2)
    fused = retrieval.fuse(vector, bm25, top_k=4)
    r1 = fused.retrieve("数据库和操作系统的区别是什么")
    r2 = fused.retrieve("数据库和操作系统的区别是什么")
    ids1 = [n.node.node_id for n in r1]
    ids2 = [n.node.node_id for n in r2]
    assert ids1 and ids1 == ids2


def test_empty_corpus_returns_empty_not_raise():
    retriever = retrieval.JiebaBM25Retriever([], top_k=4)
    assert retriever.retrieve("任何问题") == []
