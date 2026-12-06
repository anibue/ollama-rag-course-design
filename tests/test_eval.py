"""Offline tests for the eval harness: question set v2, mapping, runners."""
import csv
from pathlib import Path

import pytest
from llama_index.core.llms import (
    ChatMessage,
    CompletionResponse,
    LLM,
    LLMMetadata,
    MessageRole,
)

from src.rag import eval as rag_eval
from src.rag import ingestion
from tests.fakes import MockEmbedder

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

EXPECTED_HEADER = ["id", "category", "question", "reference_answer", "expected_source"]


def test_questions_v2_structure():
    csv_path = DATA / "eval_questions_v2.csv"
    assert csv_path.exists(), "data/eval_questions_v2.csv must exist"
    with open(csv_path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) >= 55, "30 legacy rows plus ~25 new public_kb rows"
    assert list(rows[0].keys()) == EXPECTED_HEADER
    ids = [r["id"] for r in rows]
    assert len(ids) == len(set(ids)), "ids must be unique"
    for r in rows:
        assert r["question"].strip(), f"empty question on id {r['id']}"
        assert list(DATA.rglob(r["expected_source"])), (
            f"expected_source not found under data/: {r['expected_source']}"
        )


ALPHA_TEXT = "操作系统是管理计算机硬件与软件资源的系统程序，负责进程调度与内存管理。"
BETA_TEXT = "Database systems store and query structured records."
GAMMA_TEXT = "数据库系统用于存储与检索结构化数据。"

Q1 = {
    "id": "1", "category": "t", "question": "什么是操作系统",
    "reference_answer": "管理资源的系统程序", "expected_source": "alpha.md",
}
Q2_BAD = {
    "id": "2", "category": "t", "question": "什么是数据库系统",
    "reference_answer": "存储与检索结构化数据", "expected_source": "missing.md",
}
Q3 = {
    "id": "3", "category": "t", "question": "Database systems 是什么",
    "reference_answer": "store and query structured records", "expected_source": "beta.md",
}


@pytest.fixture(scope="module")
def built_index(tmp_path_factory):
    data_dir = tmp_path_factory.mktemp("data")
    (data_dir / "alpha.md").write_text(ALPHA_TEXT, encoding="utf-8")
    (data_dir / "beta.md").write_text(BETA_TEXT, encoding="utf-8")
    (data_dir / "gamma.md").write_text(GAMMA_TEXT, encoding="utf-8")
    store = tmp_path_factory.mktemp("store")
    return ingestion.build_index(str(data_dir), MockEmbedder(), str(store), "test_kb")


def _write_questions(path, rows):
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=EXPECTED_HEADER)
        writer.writeheader()
        writer.writerows(rows)


def test_source_to_node_ids_maps_filenames(built_index):
    mapping = rag_eval.source_to_node_ids(built_index)
    assert set(mapping) == {"alpha.md", "beta.md", "gamma.md"}
    for node_id in mapping["alpha.md"]:
        assert node_id.startswith("alpha::")


def test_retrieval_rows_written_with_metrics(built_index, tmp_path):
    q_csv = tmp_path / "q.csv"
    _write_questions(q_csv, [Q1, Q3])
    out_csv = tmp_path / "out.csv"
    rag_eval.run_retrieval(
        built_index, MockEmbedder(), rag_eval.load_questions(q_csv), out_csv,
        top_k=4, config_cols={"embed_model": "mock"},
    )
    with open(out_csv, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2
    for row in rows:
        assert row["task"] == "retrieval"
        assert row["success"] == "True"
        assert float(row["hit_rate"]) == 1.0
        for metric in ("hit_rate", "mrr", "recall", "ndcg"):
            assert 0.0 <= float(row[metric]) <= 1.0
        assert row["expected_source_hit"] == "True"


def test_bad_source_row_recorded_not_raised(built_index, tmp_path):
    q_csv = tmp_path / "q.csv"
    _write_questions(q_csv, [Q1, Q2_BAD, Q3])
    out_csv = tmp_path / "out.csv"
    rag_eval.run_retrieval(
        built_index, MockEmbedder(), rag_eval.load_questions(q_csv), out_csv,
        top_k=4, config_cols={"embed_model": "mock"},
    )
    with open(out_csv, encoding="utf-8-sig", newline="") as f:
        by_id = {r["id"]: r for r in csv.DictReader(f) if r["task"] == "retrieval"}
    assert by_id["2"]["success"] == "False"
    assert by_id["2"]["error"]
    assert by_id["1"]["success"] == "True"
    assert by_id["3"]["success"] == "True"


def test_resume_skips_only_successful_rows(built_index, tmp_path):
    q_12 = tmp_path / "q12.csv"
    q_123 = tmp_path / "q123.csv"
    _write_questions(q_12, [Q1, Q2_BAD])
    _write_questions(q_123, [Q1, Q2_BAD, Q3])
    out_csv = tmp_path / "out.csv"
    rag_eval.run_retrieval(
        built_index, MockEmbedder(), rag_eval.load_questions(q_12), out_csv,
        top_k=4, config_cols={"embed_model": "mock"},
    )
    rag_eval.run_retrieval(
        built_index, MockEmbedder(), rag_eval.load_questions(q_123), out_csv,
        top_k=4, config_cols={"embed_model": "mock"}, resume=True,
    )
    with open(out_csv, encoding="utf-8-sig", newline="") as f:
        ids = [r["id"] for r in csv.DictReader(f) if r["task"] == "retrieval"]
    assert ids.count("1") == 1  # already succeeded: skipped
    assert ids.count("2") == 2  # failed before: retried (and failed again)
    assert ids.count("3") == 1  # new row


def test_empty_csv_raises_cleanly(tmp_path):
    q_csv = tmp_path / "empty.csv"
    _write_questions(q_csv, [])
    with pytest.raises(ValueError, match="empty"):
        rag_eval.load_questions(q_csv)


class _FixedLLM(LLM):
    """Offline LLM returning a preset answer, for citation parsing tests."""

    def __init__(self, answer: str):
        super().__init__()  # pydantic wipes attrs set before model init
        self._answer = answer

    @property
    def metadata(self):
        return LLMMetadata(model_name="fixed-llm", context_window=4096)

    def complete(self, prompt_or_messages, **kwargs):
        return CompletionResponse(text=self._answer)

    def stream_complete(self, prompt, **kwargs):
        yield CompletionResponse(text=self._answer, delta=self._answer)

    def chat(self, messages, **kwargs):
        return ChatMessage(role=MessageRole.ASSISTANT, content=self._answer)

    def stream_chat(self, messages, **kwargs):
        yield ChatMessage(role=MessageRole.ASSISTANT, content=self._answer)

    async def acomplete(self, prompt_or_messages, **kwargs):
        return CompletionResponse(text=self._answer)

    async def achat(self, messages, **kwargs):
        return ChatMessage(role=MessageRole.ASSISTANT, content=self._answer)

    async def astream_complete(self, prompt, **kwargs):
        yield CompletionResponse(text=self._answer, delta=self._answer)

    async def astream_chat(self, messages, **kwargs):
        yield ChatMessage(role=MessageRole.ASSISTANT, content=self._answer)


def test_citation_rows_ok_and_out_of_range(tmp_path, built_index):
    questions = tmp_path / "q.csv"
    _write_questions(questions, [Q1])

    ok_csv = tmp_path / "ok.csv"
    rag_eval.run_citation(
        built_index, MockEmbedder(), _FixedLLM("操作系统管理资源 [1]。"),
        rag_eval.load_questions(questions), ok_csv, "stepwise", {},
    )
    with open(ok_csv, encoding="utf-8-sig", newline="") as f:
        row = list(csv.DictReader(f))[0]
    assert row["task"] == "citation"
    assert row["success"] == "True"
    assert row["citation_ok"] == "True"

    bad_csv = tmp_path / "bad.csv"
    rag_eval.run_citation(
        built_index, MockEmbedder(), _FixedLLM("引用越界 [9]。"),
        rag_eval.load_questions(questions), bad_csv, "stepwise", {},
    )
    with open(bad_csv, encoding="utf-8-sig", newline="") as f:
        row = list(csv.DictReader(f))[0]
    assert row["citation_ok"] == "False"
    assert "9" in row["citations"]


def test_judge_yes_scores_pass(tmp_path, built_index):
    questions = tmp_path / "q.csv"
    _write_questions(questions, [Q1])
    out_csv = tmp_path / "judge_yes.csv"
    rag_eval.run_judge(
        built_index, MockEmbedder(), _FixedLLM("yes"),
        rag_eval.load_questions(questions), out_csv, "stepwise",
        {"judge_model": "fake-judge"},
    )
    with open(out_csv, encoding="utf-8-sig", newline="") as f:
        row = list(csv.DictReader(f))[0]
    assert row["task"] == "judge"
    assert row["success"] == "True"
    assert row["faithful"] == "1.0"
    assert row["relevant"] == "1.0"
    assert row["judge_model"] == "fake-judge"


def test_judge_unparseable_output_scores_zero(tmp_path, built_index):
    questions = tmp_path / "q.csv"
    _write_questions(questions, [Q1])
    out_csv = tmp_path / "judge_bad.csv"
    rag_eval.run_judge(
        built_index, MockEmbedder(), _FixedLLM("无法判断"),
        rag_eval.load_questions(questions), out_csv, "stepwise",
        {"judge_model": "fake-judge"},
    )
    with open(out_csv, encoding="utf-8-sig", newline="") as f:
        row = list(csv.DictReader(f))[0]
    # judge parse failure scores 0.0 but the row itself succeeds (spec §5)
    assert row["success"] == "True"
    assert row["faithful"] == "0.0"
    assert row["relevant"] == "0.0"


def test_eval_cli_help_exits_zero():
    import subprocess
    import sys

    proc = subprocess.run(
        [sys.executable, "-m", "src.rag.eval", "--help"],
        capture_output=True, text=True, timeout=120,
    )
    assert proc.returncode == 0
    assert "--tasks" in proc.stdout  # bare module exit 0 must not fake a pass


def test_eval_runners_reset_memory_between_questions(tmp_path, built_index, monkeypatch):
    # review I-1: memory accumulated across rows would have condense rewrite
    # every question after the first; each eval row must be an independent turn
    from src.rag import pipeline as pipeline_mod

    history_lens = []
    orig_chat = pipeline_mod.RAGPipeline.chat

    def spy_chat(self, question, condense_fn=None):
        history_lens.append(len(self._memory.get()))
        return orig_chat(self, question)

    monkeypatch.setattr(pipeline_mod.RAGPipeline, "chat", spy_chat)

    questions = tmp_path / "q2.csv"
    _write_questions(questions, [Q1, Q3])
    out_csv = tmp_path / "reset.csv"
    rag_eval.run_citation(
        built_index, MockEmbedder(), _FixedLLM("答案 [1]。"),
        rag_eval.load_questions(questions), out_csv, "stepwise", {},
    )
    assert history_lens == [0, 0]
