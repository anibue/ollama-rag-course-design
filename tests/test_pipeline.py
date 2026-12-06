"""Offline tests for the citation pipeline: memory, prompts, streaming."""
import pytest

from llama_index.core.llms import (
    ChatMessage,
    CompletionResponse,
    LLM,
    LLMMetadata,
    MessageRole,
)

from src.rag import ingestion
from src.rag.pipeline import RAGPipeline, default_condense
from src.rag.prompts import PROMPT_VARIANTS
from tests.fakes import MockEmbedder

ALPHA_TEXT = "操作系统是管理计算机硬件与软件资源的系统程序，负责进程调度与内存管理。"
BETA_TEXT = "Database systems store and query structured records."
GAMMA_TEXT = "数据库系统用于存储与检索结构化数据。"
FIXED_ANSWER = "操作系统管理计算机硬件与软件资源 [1]。"


class FakeLLM(LLM):
    """Offline stand-in: every call returns the same citation-bearing answer."""

    @property
    def metadata(self) -> LLMMetadata:
        return LLMMetadata(model_name="fake-llm", context_window=4096)

    def complete(self, prompt_or_messages, **kwargs):
        return CompletionResponse(text=FIXED_ANSWER)

    def stream_complete(self, prompt, **kwargs):
        yield CompletionResponse(text=FIXED_ANSWER, delta=FIXED_ANSWER)

    def chat(self, messages, **kwargs):
        return ChatMessage(role=MessageRole.ASSISTANT, content=FIXED_ANSWER)

    def stream_chat(self, messages, **kwargs):
        yield ChatMessage(role=MessageRole.ASSISTANT, content=FIXED_ANSWER)

    # llama-index 0.14 LLM is an ABC: the async surface is mandatory too.
    async def acomplete(self, prompt_or_messages, **kwargs):
        return CompletionResponse(text=FIXED_ANSWER)

    async def achat(self, messages, **kwargs):
        return ChatMessage(role=MessageRole.ASSISTANT, content=FIXED_ANSWER)

    async def astream_complete(self, prompt, **kwargs):
        yield CompletionResponse(text=FIXED_ANSWER, delta=FIXED_ANSWER)

    async def astream_chat(self, messages, **kwargs):
        yield ChatMessage(role=MessageRole.ASSISTANT, content=FIXED_ANSWER)


@pytest.fixture(scope="module")
def built_index(tmp_path_factory):
    data_dir = tmp_path_factory.mktemp("data")
    (data_dir / "alpha.md").write_text(ALPHA_TEXT, encoding="utf-8")
    (data_dir / "beta.md").write_text(BETA_TEXT, encoding="utf-8")
    (data_dir / "gamma.md").write_text(GAMMA_TEXT, encoding="utf-8")
    store = tmp_path_factory.mktemp("store")
    return ingestion.build_index(str(data_dir), MockEmbedder(), str(store), "test_kb")


@pytest.fixture
def pipeline(built_index):
    return RAGPipeline(built_index, FakeLLM(), memory_token_limit=512)


def test_citations_trace_to_source_metadata(pipeline):
    out = pipeline.chat("什么是操作系统")
    assert out["sources"], "retrieved nodes must be reported as sources"
    assert out["sources"][0]["source"].endswith(".md")
    answer = "".join(out["stream"].response_gen)
    assert "[1]" in answer


def test_second_turn_uses_memory(pipeline):
    first = pipeline.chat("什么是操作系统")
    "".join(first["stream"].response_gen)  # materialize: memory is written after the answer lands
    seen = {}

    def spy_condense(llm, question, history):
        seen["history"] = list(history)
        return question

    second = pipeline.chat("它有哪些功能", condense_fn=spy_condense)
    assert seen["history"], "condense must see prior chat history"
    assert second["rewritten"] == "它有哪些功能"


def test_prompt_templates_contain_no_score_fields():
    for t in PROMPT_VARIANTS.values():
        template = t.get_template()
        assert "综合分" not in template
        assert "score" not in template.lower()


def test_streaming_response_present(pipeline):
    out = pipeline.chat("什么是操作系统")
    assert hasattr(out["stream"], "response_gen")


def test_default_condense_passthrough_without_history():
    llm = FakeLLM()
    assert default_condense(llm, "什么是操作系统", []) == "什么是操作系统"


def test_default_condense_uses_llm_with_history():
    llm = FakeLLM()
    history = [ChatMessage(role=MessageRole.USER, content="什么是操作系统")]
    assert default_condense(llm, "它有哪些功能", history) == FIXED_ANSWER


def test_pipeline_top_k_override_limits_sources(built_index):
    pipe = RAGPipeline(built_index, FakeLLM(), top_k=2, memory_token_limit=512)
    out = pipe.chat("什么是操作系统")
    assert len(out["sources"]) <= 2


def test_reset_memory_clears_history(built_index):
    pipe = RAGPipeline(built_index, FakeLLM(), memory_token_limit=512)
    first = pipe.chat("什么是操作系统")
    "".join(first["stream"].response_gen)  # materialize: memory now holds turn 1
    pipe.reset_memory()
    seen = {}

    def spy_condense(llm, question, history):
        seen["history"] = list(history)
        return question

    pipe.chat("它有哪些功能", condense_fn=spy_condense)
    assert seen["history"] == []


def test_chat_exposes_contexts(built_index):
    pipe = RAGPipeline(built_index, FakeLLM(), memory_token_limit=512)
    out = pipe.chat("什么是操作系统")
    assert "contexts" in out
    assert len(out["contexts"]) == len(out["sources"])
    assert all(isinstance(c, str) for c in out["contexts"])
    assert any("操作系统" in c for c in out["contexts"])
