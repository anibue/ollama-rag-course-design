"""Central configuration for the rebuilt pipeline.

Zero import side effects: the legacy NO_PROXY mutation moved from module import
time into an explicit setup_proxy() call (audit A13; spec 4.1).
"""

import os

# docker-compose sets this for the app service; local runs default to the host Ollama
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:8090")
LLM_MODEL = "qwen2.5:7b-instruct-q4_K_M"
EMBED_MODEL = "nomic-embed-text"
RERANK_MODEL = "bge-reranker-v2-m3"

CHROMA_DIR = "chroma_db"
COLLECTION_NAME = "course_kb"
DATA_DIR = "data"

CHUNK_SIZE = 512
CHUNK_OVERLAP = 64

TOP_K = 4
FUSION_TOP_K = 20
RERANK_TOP_N = 4
RERANK_BACKEND = "auto"  # "auto" (probe native endpoint) | "off"

TEMPERATURE = 0.2

PROMPT_VARIANTS = ["baseline", "stepwise", "reflective"]


def setup_proxy() -> None:
    """Keep local Ollama traffic off any configured proxy (explicit, opt-in)."""
    host = OLLAMA_BASE_URL.split("//")[1]
    existing = os.environ.get("NO_PROXY")
    hosts = f"{existing},{host}" if existing else host
    os.environ["NO_PROXY"] = hosts
    os.environ["no_proxy"] = hosts
