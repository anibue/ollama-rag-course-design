"""Offline-testable ingestion: files -> chunks -> deterministic ids -> ChromaDB."""
import argparse
from pathlib import Path

import chromadb
from llama_index.core import SimpleDirectoryReader, StorageContext, VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import TextNode
from llama_index.vector_stores.chroma import ChromaVectorStore

from src.rag import config


def _split(data_dir):
    docs = SimpleDirectoryReader(input_dir=data_dir, recursive=True).load_data()
    splitter = SentenceSplitter(chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP)
    return splitter.get_nodes_from_documents(docs)


def _deterministic_nodes(chunks):
    nodes = []
    counters = {}
    for chunk in chunks:
        fallback = Path(str(chunk.metadata.get("file_path", "unknown.file"))).name
        file_name = chunk.metadata.get("file_name") or fallback
        stem = Path(file_name).stem
        i = counters.get(stem, 0)
        counters[stem] = i + 1
        node = TextNode(text=chunk.get_content(), metadata={"source": file_name})
        node.id_ = f"{stem}::{i}"
        nodes.append(node)
    return nodes


def _vector_store(persist_dir, collection):
    client = chromadb.PersistentClient(path=persist_dir)
    return ChromaVectorStore(chroma_collection=client.get_or_create_collection(collection))


def _hydrate_docstore(index, persist_dir, collection):
    # Chroma stores node text itself, so llama-index leaves index.docstore empty;
    # BM25 retrieval and the filename->node_ids eval mapping read all nodes via it.
    col = chromadb.PersistentClient(path=persist_dir).get_or_create_collection(collection)
    res = col.get(include=["documents", "metadatas"])
    for id_, text, meta in zip(res["ids"], res["documents"], res["metadatas"]):
        node = TextNode(text=text, metadata=meta or {})
        node.id_ = id_
        index.docstore.add_documents([node], allow_update=True)
    return index


def build_index(data_dir, embed_model, persist_dir, collection):
    nodes = _deterministic_nodes(_split(data_dir))
    index = VectorStoreIndex(
        nodes,
        storage_context=StorageContext.from_defaults(
            vector_store=_vector_store(persist_dir, collection)
        ),
        embed_model=embed_model,
    )
    index.docstore.add_documents(nodes, allow_update=True)
    return index


def load_index(persist_dir, collection, embed_model):
    index = VectorStoreIndex.from_vector_store(
        _vector_store(persist_dir, collection), embed_model=embed_model
    )
    return _hydrate_docstore(index, persist_dir, collection)


def main(argv=None) -> int:
    """CLI ingest entry: rebuild the knowledge base index (python -m src.rag.ingestion)."""
    parser = argparse.ArgumentParser(
        prog="src.rag.ingestion", description="重建本地知识库索引（ChromaDB）"
    )
    parser.parse_args(argv)

    # lazy build: --help must work without Ollama; ingest itself needs it
    from llama_index.embeddings.ollama import OllamaEmbedding

    config.setup_proxy()
    embed_model = OllamaEmbedding(
        model_name=config.EMBED_MODEL, base_url=config.OLLAMA_BASE_URL
    )
    index = build_index(
        str(config.DATA_DIR), embed_model, str(config.CHROMA_DIR), config.COLLECTION_NAME
    )
    print(f"索引就绪：{len(index.docstore.docs)} 个片段")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
