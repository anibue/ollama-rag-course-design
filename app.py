"""Streamlit UI for the rebuilt local RAG pipeline (P1).

Import is network-free: pipeline construction happens on first use only.
"""
import streamlit as st

st.set_page_config(page_title="本地 RAG 知识问答", page_icon="📚")


def _build_pipeline(prompt_variant: str = "stepwise"):
    from llama_index.embeddings.ollama import OllamaEmbedding
    from llama_index.llms.ollama import Ollama

    from src.rag import config, rerank
    from src.rag.ingestion import load_index
    from src.rag.pipeline import RAGPipeline

    config.setup_proxy()
    llm = Ollama(
        model=config.LLM_MODEL,
        base_url=config.OLLAMA_BASE_URL,
        temperature=config.TEMPERATURE,
    )
    embed_model = OllamaEmbedding(
        model_name=config.EMBED_MODEL, base_url=config.OLLAMA_BASE_URL
    )
    index = load_index(str(config.CHROMA_DIR), config.COLLECTION_NAME, embed_model)
    if not index.docstore.docs:
        raise RuntimeError("知识库为空：请先运行 python -m src.rag.ingestion 建立索引")
    return RAGPipeline(
        index, llm, prompt_variant=prompt_variant, rerank=rerank.get_rerank_postprocessor()
    )


def main():
    st.title("本地 RAG 知识问答")

    with st.sidebar:
        if "pipeline" not in st.session_state:
            try:
                st.session_state.pipeline = _build_pipeline()
            except Exception as exc:  # Ollama/Chroma 未就绪的入口兜底
                st.error(f"管线初始化失败：{exc}")
                st.stop()
        if st.button("清空对话"):
            st.session_state.messages = []
            if "pipeline" in st.session_state:
                st.session_state.pipeline.reset_memory()
            st.rerun()

    if "messages" not in st.session_state:
        st.session_state.messages = []
    for m in st.session_state["messages"]:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])

    question = st.chat_input("问一个计算机专业问题")
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            out = st.session_state.pipeline.chat(question)
            # write_stream returns the full assistant text once consumed
            answer = st.write_stream(out["stream"].response_gen)
            with st.expander(f"引用来源（{len(out['sources'])} 条）"):
                for s in out["sources"]:
                    st.markdown(f"[{s['n']}] {s['source']}")
        st.session_state.messages.append({"role": "assistant", "content": answer})


if __name__ == "__main__":
    main()
