"""Citation pipeline: fusion retrieval, optional rerank, streaming answers, chat memory."""
from typing import Callable, Dict, List, Optional

from llama_index.core.llms import ChatMessage, MessageRole
from llama_index.core.memory import ChatMemoryBuffer
from llama_index.core.query_engine import CitationQueryEngine

from src.rag import config, retrieval
from src.rag.prompts import CONDENSE_PROMPT, PROMPT_VARIANTS


def default_condense(llm, question: str, history: List[ChatMessage]) -> str:
    """Rewrite a follow-up into a standalone question; passthrough when no history."""
    if not history:
        return question
    convo = "\n".join(f"{m.role.value}: {m.content}" for m in history)
    rewritten = llm.complete(
        CONDENSE_PROMPT.format(history=convo, question=question)
    ).text.strip()
    return rewritten or question


class _StreamWithMemory:
    """Wraps a StreamingResponse so chat history is written only after the answer
    has actually been consumed (amendment #3: no dangling user turn on failure)."""

    def __init__(self, response, on_done: Callable[[str], None]) -> None:
        self._response = response
        self._on_done = on_done

    @property
    def response_gen(self):
        parts = []
        for delta in self._response.response_gen:
            parts.append(delta)
            yield delta
        self._on_done("".join(parts))


class RAGPipeline:
    """Streaming citation Q&A with real multi-turn memory."""

    def __init__(
        self,
        index,
        llm,
        prompt_variant: str = "stepwise",
        rerank=None,
        memory_token_limit: Optional[int] = None,
        top_k: Optional[int] = None,
    ) -> None:
        self._llm = llm
        if memory_token_limit is not None:
            self._memory = ChatMemoryBuffer.from_defaults(
                llm=llm, token_limit=memory_token_limit
            )
        else:
            self._memory = ChatMemoryBuffer.from_defaults(llm=llm)

        if prompt_variant not in PROMPT_VARIANTS:
            raise ValueError(
                f"unknown prompt_variant: {prompt_variant!r} "
                f"(known: {sorted(PROMPT_VARIANTS)})"
            )
        vector, bm25 = retrieval.build_retrievers(index, config.FUSION_TOP_K)
        # wide recall only when rerank will cut it down afterwards
        recall_k = config.FUSION_TOP_K if rerank is not None else (top_k or config.TOP_K)
        fusion = retrieval.fuse(vector, bm25, recall_k)

        self._engine = CitationQueryEngine.from_args(
            index,
            llm=llm,
            retriever=fusion,
            node_postprocessors=[rerank] if rerank is not None else [],
            citation_qa_template=PROMPT_VARIANTS[prompt_variant],
            streaming=True,
        )

    def reset_memory(self) -> None:
        """Drop the conversation history (UI clear button)."""
        self._memory.reset()

    def chat(self, question: str, condense_fn: Callable = default_condense) -> Dict:
        """Answer one turn. History is updated only once the stream is consumed."""
        rewritten = condense_fn(self._llm, question, list(self._memory.get()))
        response = self._engine.query(rewritten)

        def _on_done(answer: str) -> None:
            self._memory.put(ChatMessage(role=MessageRole.USER, content=question))
            self._memory.put(ChatMessage(role=MessageRole.ASSISTANT, content=answer))

        sources = [
            {"n": i + 1, "source": node.metadata["source"], "score": node.score}
            for i, node in enumerate(response.source_nodes)
        ]
        return {
            "stream": _StreamWithMemory(response, _on_done),
            "sources": sources,
            # what the judge/citation checks see is exactly what generation ate
            "contexts": [node.get_content() for node in response.source_nodes],
            "rewritten": rewritten,
        }
