"""Command-line entry: ask one question, print the cited answer."""
import argparse

from src.rag import config


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="src.rag.cli",
        description="对本地知识库提一个问题，打印带引用来源的回答",
    )
    parser.add_argument("--question", required=True, help="要问的问题")
    parser.add_argument(
        "--top-k",
        type=int,
        default=config.TOP_K,
        help="无重排时融合检索返回条数（默认 config.TOP_K）",
    )
    parser.add_argument(
        "--prompt",
        default="stepwise",
        choices=["baseline", "stepwise", "reflective"],
        help="提示词变体（默认 stepwise）",
    )
    args = parser.parse_args(argv)

    # lazy build: nothing above this line touched Ollama/Chroma (import stays offline)
    from llama_index.embeddings.ollama import OllamaEmbedding
    from llama_index.llms.ollama import Ollama

    from src.rag import rerank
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
        print("知识库为空：请先运行 python -m src.rag.ingestion 建立索引")
        return 1
    pipe = RAGPipeline(
        index,
        llm,
        prompt_variant=args.prompt,
        rerank=rerank.get_rerank_postprocessor(),
        top_k=args.top_k,
    )

    out = pipe.chat(args.question)
    answer = "".join(out["stream"].response_gen)
    print(answer)
    print("\n引用来源：")
    for s in out["sources"]:
        print(f"  [{s['n']}] {s['source']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
