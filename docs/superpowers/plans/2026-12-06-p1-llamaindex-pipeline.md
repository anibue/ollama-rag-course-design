# P1 LlamaIndex Pipeline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the new `src/rag/` LlamaIndex pipeline (ingest → hybrid retrieval → RRF fusion → rerank fallback → native citations → streaming, with real multi-turn memory) wired into CLI and Streamlit, fully offline-tested.

**Architecture:** A small `src/rag` package: ingestion writes deterministic-id nodes into ChromaDB; retrieval fuses a vector retriever with a jieba-tokenized BM25 (rank_bm25) via `QueryFusionRetriever` RRF; an Ollama `/api/rerank` postprocessor sits behind a probe-and-degrade chain; `CitationQueryEngine` streams answers with `[N]` citations; a thin session loop keeps `ChatMemoryBuffer` and condenses follow-up questions. All tests run offline with deterministic fakes (no Ollama at 8090 required).

**Tech Stack:** Python 3.10 (conda env `nlprag`), llama-index-core, llama-index-llms-ollama, llama-index-embeddings-ollama, llama-index-vector-stores-chroma, chromadb, rank-bm25, jieba, streamlit, pytest.

**Spec:** `docs/superpowers/specs/2026-12-05-oss-rag-rebuild-design.md` (authoritative; plan implements §4 and the 9 approved amendments).

## Recon Findings (2026-12-06, baked into tasks)

- **Ollama is DOWN locally** (127.0.0.1:8090 refused). Therefore: all tests offline; live smoke deferred to whenever Ollama is up; rerank availability is probed at app runtime, not at test time.
- **HF dataset license:** direct HF fetch is network-blocked in this environment, but the dataset's own README (embedded verbatim in `chroma_db/knowledge_index.json`) self-declares `license: mit`. Authoritative API re-check → P3 publish gate.
- **Verified APIs (Context7, libraryId=/websites/developers_llamaindex_ai):** `Ollama(model, base_url, temperature, context_window, request_timeout, keep_alive, ...)`, `OllamaEmbedding(model_name, base_url, ollama_additional_kwargs)`, `ChromaVectorStore(chroma_collection=...)` + `chromadb.PersistentClient(path=...)`, `SentenceSplitter` (token-based; Chinese-aware default regex; chunk_size=1024/overlap=200 defaults), `CitationQueryEngine.from_args(index, llm, retriever, node_postprocessors, citation_qa_template, streaming, response_mode, ...)`, `QueryFusionRetriever(retrievers, mode="reciprocal_rerank", num_queries=4, similarity_top_k, llm=None, retriever_weights=None)` (num_queries=1 disables query generation; RRF k=60 is built-in), `ChatMemoryBuffer.from_defaults(llm=..., chat_history=..., token_limit=...)`, `BM25Retriever` (bm25s backend; NO tokenizer callback — token_pattern/stemmer only).
- **Ruling (BM25 route, implements amendment #2):** llama-index `BM25Retriever` cannot take a jieba tokenizer. Instead build a ~30-line `JiebaBM25Retriever(BaseRetriever)` over `rank_bm25.BM25Okapi` with jieba tokenization on BOTH corpus and query — direct, offline-testable, no tokenizer mismatch. `rank-bm25` is already in the spec §4.2 dependency list.
- **Ruling (chunk size):** SentenceSplitter counts tokens, not characters (legacy 420 was chars). Pin `CHUNK_SIZE=512, CHUNK_OVERLAP=64` tokens (≈ legacy granularity for Chinese). Cost if wrong: chunk size shifts slightly; retriever metrics in P2 will tell.
- **Ruling (uv.lock):** uv is not the env here (conda `nlprag`). P1 installs via pip into `nlprag`, records exact versions into `pyproject.toml`; `uv.lock` lands in P3 as spec §6 lists it under L2. Cost: two lockfile-style artifacts exist temporarily.

## Global Constraints

- Scope: create `src/rag/**`, `tests/**`, root `app.py`, `pyproject.toml`; `git mv chroma_db/knowledge_index.json legacy/`; add `.gitignore` entry for the new chroma runtime dir. Do NOT touch `legacy/` (except the index-file move), `data/`, `results/`, `docs/superpowers/specs/`.
- All tests offline: no network, no port 8090. LLM/embedder/rerank are fakes in tests.
- Prompt templates must contain NO retrieval-score fields (audit N16 must not recur).
- `src/rag/config.py` has zero import side effects (NO_PROXY moves to an explicit `setup_proxy()`).
- Commits: house style (English imperative, one line, no prefix), pathspec-scoped to avoid the user's 3 dirty entries (`docs/notes/dev.md`, 课程设计封面 doc, untracked `readme_CN.md`).
- Interpreter for every command: `D:\anaconda\envs\nlprag\python.exe`.
- Defaults: `OLLAMA_BASE_URL=http://127.0.0.1:8090`, `LLM_MODEL=qwen2.5:7b-instruct-q4_K_M`, `EMBED_MODEL=nomic-embed-text`, final `TOP_K=4`, fusion candidate pool 20.

## Review Focus

1. **BM25 corpus/query tokenization mismatch** (corpus jieba-cut, query raw) — a Chinese query would return garbage. Pinned by Task 3: same `jieba.lcut` path for corpus and query, asserted by a Chinese query test.
2. **One retrieval path empty** (empty vector store or zero BM25 hits) must not raise. Pinned by Task 3 empty-index test.
3. **Rerank endpoint 404/refused/timeout silently degrades** to RRF order. Pinned by Task 4 three-way fake test.
4. **Citations trace back to source files** — `[N]` maps to `source_nodes[N-1].metadata["source"]`. Pinned by Task 5 citation test.
5. **Second turn consults memory** (follow-up rewritten against history) and no score text enters prompts. Pinned by Task 5 memory + template tests.

---

### Task 1: Skeleton, config (no side effects), dependencies

**Files:**
- Create: `pyproject.toml`, `src/rag/__init__.py`, `src/rag/config.py`
- Test: `tests/test_config.py`

**Interfaces:**
- Produces: `src.rag.config` constants — `OLLAMA_BASE_URL="http://127.0.0.1:8090"`, `LLM_MODEL="qwen2.5:7b-instruct-q4_K_M"`, `EMBED_MODEL="nomic-embed-text"`, `CHROMA_DIR="chroma_db"`, `COLLECTION_NAME="course_kb"`, `DATA_DIR="data"`, `CHUNK_SIZE=512`, `CHUNK_OVERLAP=64`, `TOP_K=4`, `FUSION_TOP_K=20`, `RERANK_TOP_N=4`, `RERANK_BACKEND="auto"` ("auto"|"off"), `TEMPERATURE=0.2`, `PROMPT_VARIANTS=["baseline","stepwise","reflective"]`; function `setup_proxy() -> None`.

- [ ] **Step 1: Write failing test** `tests/test_config.py`:

```python
import os, importlib
import src.rag.config as config

def test_import_has_no_side_effect():
    # N16/A13-class guarantee: importing config never mutates the environment
    snap = dict(os.environ)
    importlib.reload(config)
    assert os.environ == snap

def test_setup_proxy_is_explicit():
    os.environ.pop("NO_PROXY", None); os.environ.pop("no_proxy", None)
    config.setup_proxy()
    assert os.environ.get("no_proxy") == config.OLLAMA_BASE_URL.split("//")[1]
```

(Import failure = RED for the right reason: module missing.)

- [ ] **Step 2: RED** — `& "D:\anaconda\envs\nlprag\python.exe" -m pytest tests/test_config.py -q` → FAIL (module `src.rag` missing).
- [ ] **Step 3: Install deps** into nlprag: `& "D:\anaconda\envs\nlprag\python.exe" -m pip install llama-index-core llama-index-llms-ollama llama-index-embeddings-ollama llama-index-vector-stores-chroma chromadb rank-bm25 jieba` (if PyPI is unreachable, retry with the user's configured mirror, e.g. `-i https://pypi.tuna.tsinghua.edu.cn/simple`). Then write `pyproject.toml`: `[project]` name `ollama-rag-rebuild`, `requires-python = ">=3.10"`, `dependencies = [...]` filled with the EXACT versions `pip freeze | grep -i "llama-index\|chromadb\|rank-bm25\|jieba"` reports (pins, not ranges).
- [ ] **Step 4: GREEN** — implement `config.py` (pure constants + `setup_proxy()` that sets `NO_PROXY`/`no_proxy` to the Ollama host, as legacy did, but only when called). Re-run test → PASS.
- [ ] **Step 5: Commit** `git add src/rag pyproject.toml tests/test_config.py` → `git commit -m "Add P1 skeleton and side-effect-free config with pinned deps" -- src/rag pyproject.toml tests/test_config.py`

### Task 2: Offline fakes + ingestion with deterministic node ids

**Files:**
- Create: `tests/fakes.py`, `src/rag/ingestion.py`, `tests/test_ingestion.py`
- Move: `git mv chroma_db/knowledge_index.json legacy/knowledge_index.json`; add `chroma_db/` to `.gitignore` (runtime store; the moved JSON is tracked under legacy/)

**Interfaces:**
- Consumes: Task 1 config constants.
- Produces: `MockEmbedder` (tests/fakes.py, `BaseEmbedding` subclass; same text → identical vector, different text → different vectors; zero network); `build_index(data_dir: str, embed_model, persist_dir: str, collection: str) -> VectorStoreIndex` (nodes get `id_ = f"{file_stem}::{i}"`, `metadata={"source": file_name}`); `load_index(persist_dir: str, collection: str, embed_model) -> VectorStoreIndex`.

- [ ] **Step 1: Write failing tests** `tests/test_ingestion.py` (uses `tmp_path`, writes two tiny md files into `tmp_path/"data"`):

```python
def test_node_ids_deterministic_and_source_metadata(tmp_path):
    idx = ingestion.build_index(str(data_dir), MockEmbedder(), str(tmp_path/"store"), "t")
    nodes = list(idx.docstore.docs.values())
    assert all(n.id_.split("::")[0] in ("alpha", "beta") for n in nodes)   # amendment #4 mapping layer
    assert all(n.metadata["source"].endswith(".md") for n in nodes)

def test_reload_roundtrip(tmp_path):
    ingestion.build_index(...); idx2 = ingestion.load_index(str(tmp_path/"store"), "t", MockEmbedder())
    assert len(idx2.docstore.docs) > 0
```

- [ ] **Step 2: RED** — run → FAIL (module missing).
- [ ] **Step 3: Implement** `tests/fakes.py` MockEmbedder (sha256-of-text → fixed-dim float vector) and `src/rag/ingestion.py`: `SimpleDirectoryReader(data_dir)` → `SentenceSplitter(chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP)` → rebuild `TextNode`s with deterministic `id_` and `source` metadata → `chromadb.PersistentClient(path=persist_dir).get_or_create_collection(collection)` → `ChromaVectorStore` → `StorageContext.from_defaults(vector_store=...)` → `VectorStoreIndex(nodes, storage_context=..., embed_model=embed_model)`. `load_index` mirrors it (`VectorStoreIndex.from_vector_store`).
- [ ] **Step 4: GREEN** — full suite → PASS (2 files).
- [ ] **Step 5: Commit** `git commit -m "Add offline ingestion with deterministic node ids into ChromaDB" -- tests/fakes.py src/rag/ingestion.py tests/test_ingestion.py .gitignore` (plus the `git mv` staged rename).

### Task 3: Hybrid retrieval — jieba BM25 + vector + RRF fusion

**Files:**
- Create: `src/rag/retrieval.py`, `tests/test_retrieval.py`

**Interfaces:**
- Consumes: Task 2 `load_index`.
- Produces: `class JiebaBM25Retriever(BaseRetriever)` — `__init__(nodes, top_k=10)` builds `BM25Okapi([" ".join(jieba.lcut(n.get_content())) for n in nodes])`; `_retrieve` jieba-cuts the query the same way and returns top-k nodes; `build_retrievers(index, fusion_top_k) -> (vector_retriever, bm25_retriever)` (vector from `index.as_retriever(similarity_top_k=fusion_top_k)`, bm25 from `JiebaBM25Retriever(list(index.docstore.docs.values()), top_k=fusion_top_k)`); `fuse(vector, bm25, top_k) -> QueryFusionRetriever` with `mode="reciprocal_rerank", num_queries=1` (query generation OFF — no LLM), `similarity_top_k=top_k`.

- [ ] **Step 1: Write failing tests**:

```python
def test_chinese_query_hits_relevant_node(index_with_known_docs):
    # doc A contains "操作系统管理进程与内存", doc B is unrelated English
    nodes = fused.retrieve("什么是操作系统")
    assert nodes[0].metadata["source"] == "a.md"

def test_one_empty_path_does_not_raise(empty_store_or_no_hits):
    nodes = fused.retrieve("完全不存在的词")
    assert isinstance(nodes, list)          # no exception, k results

def test_corpus_and_query_share_tokenizer(index_with_known_docs):
    # pin the mismatch failure mode: same lcut path both sides
    r = JiebaBM25Retriever(list(index.docstore.docs.values()), top_k=10)
    a = [n.id_ for n in r.retrieve("什么是操作系统")]
    b = [n.id_ for n in r.retrieve("什么是操作系统")]
    assert a == b and len(a) > 0
```

- [ ] **Step 2: RED** → FAIL (module missing).
- [ ] **Step 3: Implement** per Interfaces; `QueryFusionRetriever([vector, bm25], mode="reciprocal_rerank", similarity_top_k=top_k, num_queries=1)` (no `llm` passed — query generation disabled; RRF k=60 is built-in and not configurable).
- [ ] **Step 4: GREEN** — full suite → PASS.
- [ ] **Step 5: Commit** `git commit -m "Add hybrid retrieval: jieba BM25 and vector fused with RRF" -- src/rag/retrieval.py tests/test_retrieval.py`

### Task 4: Rerank postprocessor with probe-and-degrade chain

**Files:**
- Create: `src/rag/rerank.py`, `tests/test_rerank.py`

**Interfaces:**
- Consumes: config (`RERANK_BACKEND`, `OLLAMA_BASE_URL`, `RERANK_TOP_N`).
- Produces: `class OllamaRerank(BaseNodePostprocessor)` — `_postprocess_nodes(nodes, query_str)` POSTs `{base_url}/api/rerank` (`{"model": RERANK_MODEL, "query": query_str, "documents": [node texts]}`, timeout 30s); on ANY of {connection refused, HTTP 404/405, timeout} → return nodes unchanged (degrade, log one line); on success → reorder by returned scores, cut to `top_n`; `ollama_rerank_available(base_url) -> bool` (tiny POST probe, 5s timeout); `get_rerank_postprocessor() -> Optional[OllamaRerank]` — returns None when `RERANK_BACKEND=="off"` or probe fails (degradation tiers: native → none, per spec §4.3; the community-adapter middle tier is config-only, not built in P1).

- [ ] **Step 1: Write failing tests** (monkeypatch `src.rag.rerank.requests.post`):

```python
def test_connection_refused_degrades_to_original_order(monkeypatch, three_nodes):
    monkeypatch.setattr(rerank.requests, "post", raiser(requests.ConnectionError))
    assert rerank.OllamaRerank(top_n=2)._postprocess_nodes(three_nodes, "q") == three_nodes

def test_http_404_degrades(...): ...      # same assertion with HTTPError 404
def test_success_reorders_and_cuts(...): # fake 200 JSON {"results":[{"index":2,"relevance_score":0.9},{"index":0,...}]}
    assert out[0] is three_nodes[2] and len(out) == 2
def test_probe_off_returns_none(...):    # RERANK_BACKEND="off" → get_rerank_postprocessor() is None
```

- [ ] **Step 2: RED** → FAIL. **Step 3: Implement** (thin `requests.post`, no retry loop). **Step 4: GREEN** full suite.
- [ ] **Step 5: Commit** `git commit -m "Add Ollama rerank postprocessor with silent degradation chain" -- src/rag/rerank.py tests/test_rerank.py`

### Task 5: Pipeline — citations, streaming, real memory, prompt variants

**Files:**
- Create: `src/rag/pipeline.py`, `src/rag/prompts.py`, `tests/test_pipeline.py`

**Interfaces:**
- Consumes: Tasks 1-4 (`load_index`, `fuse`, `get_rerank_postprocessor`, config).
- Produces: `PROMPT_VARIANTS: dict[str, PromptTemplate]` (port baseline/stepwise/reflective text from `legacy/rag_chain.py`, each ending with the citation clause "回答时用 [片段编号] 标注依据，如 [1]、[2]"; NO score fields anywhere); `default_condense(llm, question, history) -> str` (history empty → question unchanged; else one small LLM call "结合对话历史将追问改写为独立问题"); `class RAGPipeline` — `__init__(index, llm, prompt_variant="stepwise", rerank=None, memory_token_limit=None)` builds `CitationQueryEngine.from_args(index, llm=llm, retriever=fusion, node_postprocessors=[rerank] if rerank else [], citation_qa_template=variant, streaming=True)` + `ChatMemoryBuffer.from_defaults(llm=llm, token_limit=...)`; `chat(question, condense_fn=default_condense) -> dict` = `{"stream": StreamingResponse, "sources": [{"n": i+1, "source": node.metadata["source"], "score": node.score} for node in response.source_nodes], "rewritten": standalone_question}` — and puts user + assistant messages into memory inside `chat`.

- [ ] **Step 1: Write failing tests** (FakeLLM subclassing `BaseLLM` returning a fixed citation-bearing answer):

```python
def test_citations_trace_to_source_metadata(pipeline_with_fake_llm):
    out = pipeline.chat("什么是操作系统")
    assert out["sources"][0]["source"].endswith(".md")
    assert "[1]" in captured_answer_text          # citation present

def test_second_turn_uses_memory(pipeline, fake_condense_spy):
    pipeline.chat("什么是操作系统")
    pipeline.chat("它有哪些功能", condense_fn=spy_condense)
    assert spy_condense.history_seen              # condense received prior history
    assert query_engine_received_rewritten_question

def test_prompt_templates_contain_no_score_fields():
    for t in PROMPT_VARIANTS.values():
        assert "综合分" not in t.get_template() and "score" not in t.get_template().lower()

def test_streaming_response_present(pipeline_with_fake_llm):
    assert hasattr(pipeline.chat("q")["stream"], "response_gen")
```

- [ ] **Step 2: RED** → FAIL. **Step 3: Implement** `prompts.py` then `pipeline.py` (condense is injectable for testability; memory put happens AFTER answer materializes — amendment #3: 先取结果再入历史).
- [ ] **Step 4: GREEN** full suite.
- [ ] **Step 5: Commit** `git commit -m "Add citation streaming pipeline with real chat memory and prompt variants" -- src/rag/pipeline.py src/rag/prompts.py tests/test_pipeline.py`

### Task 6: CLI + Streamlit entry points, final acceptance

**Files:**
- Create: `src/rag/cli.py`, root `app.py`
- Test: `tests/test_entrypoints.py`

**Interfaces:**
- Consumes: `RAGPipeline` (built from `load_index` + `Ollama` LLM lazily; `setup_proxy()` called at app/CLI start, not at import).
- Produces: CLI `python -m src.rag.cli --question "..." [--top-k N] [--prompt stepwise]` prints answer + numbered sources; `app.py` Streamlit: `st.session_state.pipeline` cached, `st.write_stream(pipeline.chat(q)["stream"].response_gen)`, sources expander, clear-chat button; a one-line README pointer "新管线入口见 src/rag/ 与 app.py（P1）".

- [ ] **Step 1: Write failing test** `tests/test_entrypoints.py`: subprocess `--help` for cli (EXIT 0, offline) and `import app` smoke (no network at import). RED → implement → GREEN full suite.
- [ ] **Step 2: Final acceptance (offline by design, Ollama is down):** full pytest suite green; three `--help`/import smokes EXIT 0; `git log` shows 6 task commits on feature; working tree clean except the user's 3 dirty entries. Live question-answering smoke = deferred until Ollama is up (note in final report, not a gate).
- [ ] **Step 3: Commit** `git commit -m "Wire new pipeline into CLI and Streamlit entry points" -- src/rag/cli.py app.py tests/test_entrypoints.py README.md`

## Self-Review

1. **Spec coverage:** §4.1 pipeline (T2 ingestion/T3 fusion/T4 rerank/T5 citation+memory+stream) ✓; §4.2 deps (T1) ✓; §4.3 tiers 1-2 (T4; tier-3 torch explicitly deferred to P4 per spec) ✓; §4.4 untouched ✓; amendments: #2 jieba BM25 (T3 Ruling) ✓ #3 memory loop (T5) ✓ #4 deterministic ids (T2) ✓ #1 prompt-level refusal — folded into T5 prompt variants ("知识库无答案时如实说明" clause added when porting templates) ✓ #9 citation traceability (T5 test) ✓; §6 items NOT pulled into P1 (results/ slimming, LICENSE, CI) ✓.
2. **Step scan:** each step one action; test bodies given where the assertion IS the decision; implementations left to the executor where signature+test determine them.
3. **Type consistency:** `build_index/load_index` (T2) consumed by T3/T5; `fuse` (T3) consumed by T5; `get_rerank_postprocessor` (T4) consumed by T5 — names match across Interfaces blocks.
4. **Review Focus:** each of the 5 lines has its owning task and test (T3/T3/T4/T5/T5).
5. **Proportion:** 6 tasks ≈ P0's 4-task scale; code blocks are test sketches and interface signatures, not implementations.

Open items deliberately NOT in this plan (P2/P3/P4 per spec): RetrieverEvaluator harness, question-set expansion, LICENSE/CI/compose, uv.lock, results/ slimming, contextual retrieval, rerank torch tier, live smoke with Ollama up.
