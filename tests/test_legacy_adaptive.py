"""P0 修复的离线单元测试：N1（二轮不截断/邻居不竞争）与 N2/A1（参数贯通）。"""
import sys
from pathlib import Path

import pytest

LEGACY_DIR = Path(__file__).resolve().parent.parent / "legacy"
sys.path.insert(0, str(LEGACY_DIR))

import rag_chain  # noqa: E402


def _chunk(cid: str, score: float, onehot: int) -> dict:
    emb = [0.0] * 12
    emb[onehot] = 1.0
    return {
        "id": cid, "content": f"片段 {cid}", "source": "computer_networks.md",
        "page": 0, "char_count": 100, "score": score,
        "embedding": emb, "retrieval_mode": "hybrid",
    }


class _FakeOllama:
    def __init__(self, sufficiency_text: str) -> None:
        self.sufficiency_text = sufficiency_text
        self.retrieve_calls = []
        self.generate_calls = []
        self.expand_calls = 0

    def retrieve(self, question, top_k, mode="hybrid"):
        self.retrieve_calls.append((top_k, mode))
        return [_chunk(f"c{i:02d}", 1.0 - 0.1 * i, i) for i in range(top_k)]

    def generate(self, prompt, model=None, num_predict=None, timeout=None):
        self.generate_calls.append({"prompt": prompt, "num_predict": num_predict})
        if len(self.generate_calls) == 1:
            return self.sufficiency_text
        return "答案正文。"

    def expand(self, chunks, window=1):
        self.expand_calls += 1
        return list(chunks) + [_chunk("neighbor-1", 0.0, 10), _chunk("neighbor-2", 0.0, 11)]


@pytest.fixture
def install_fake(monkeypatch):
    def _install(sufficiency_text: str) -> _FakeOllama:
        fake = _FakeOllama(sufficiency_text)
        monkeypatch.setattr(rag_chain, "retrieve", fake.retrieve)
        monkeypatch.setattr(rag_chain, "generate_with_ollama", fake.generate)
        monkeypatch.setattr(rag_chain, "expand_context", fake.expand)
        return fake
    return _install


def test_round1_default_expansion_appends_neighbors_after_ranked(install_fake):
    fake = install_fake("信息充分，无需补充。")
    result = rag_chain.answer_question_adaptive("Q", top_k=4)
    ids = [s["id"] for s in result["sources"]]
    assert ids[:4] == ["c00", "c01", "c02", "c03"]       # 命中在前
    assert set(ids[4:]) == {"neighbor-1", "neighbor-2"}  # 邻居在后、不挤掉命中
    assert result["retrieval_rounds"] == 1
    assert result["context_expansion"] is True           # None → 回退 config(True)
    assert result["prompt_variant"] == "stepwise"
    assert fake.generate_calls[0]["num_predict"] == 16    # 充分性判断默认 16


def test_round2_keeps_all_eight_candidates_no_retruncation(install_fake):
    fake = install_fake("信息不足，需要补充检索。")
    result = rag_chain.answer_question_adaptive("Q", top_k=4)
    ids = [s["id"] for s in result["sources"]]
    assert fake.retrieve_calls == [(4, "hybrid"), (8, "hybrid")]
    assert ids[:8] == [f"c{i:02d}" for i in range(8)]     # 二轮 8 个全保留，不再 [:4]
    assert result["retrieval_rounds"] == 2
    assert set(ids[8:]) == {"neighbor-1", "neighbor-2"}


def test_expand_context_enabled_false_is_respected(install_fake):
    fake = install_fake("信息不足。")
    result = rag_chain.answer_question_adaptive("Q", top_k=4, expand_context_enabled=False)
    assert fake.expand_calls == 0                         # 旧实现忽略该参数
    assert result["context_expansion"] is False


def test_prompt_variant_passthrough(install_fake, monkeypatch):
    fake = install_fake("信息充分。")
    monkeypatch.setattr(rag_chain, "PROMPT_TEMPLATE_REFLECTIVE", "REF[{context}|{question}]")
    result = rag_chain.answer_question_adaptive("Q", top_k=4, prompt_variant="reflective")
    assert fake.generate_calls[1]["prompt"].startswith("REF[")
    assert result["prompt_variant"] == "reflective"


def test_sufficiency_num_predict_passthrough(install_fake):
    fake = install_fake("信息充分。")
    rag_chain.answer_question_adaptive("Q", top_k=4, sufficiency_num_predict=64)
    assert fake.generate_calls[0]["num_predict"] == 64


def test_merge_with_expansion_edge_cases():
    ranked = [_chunk("c0", 0.9, 0), _chunk("c1", 0.8, 1)]
    assert [c["id"] for c in rag_chain._merge_with_expansion(ranked, [])] == ["c0", "c1"]
    dup = [_chunk("c1", 0.8, 1), _chunk("c2", 0.0, 2)]
    assert [c["id"] for c in rag_chain._merge_with_expansion(ranked, dup)] == ["c0", "c1", "c2"]
