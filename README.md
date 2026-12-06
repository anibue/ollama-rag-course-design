# Ollama 本地 RAG 知识问答（LlamaIndex 重建版）

基于本地 [Ollama](https://ollama.com) 的检索增强问答：jieba BM25 + 向量混合检索、RRF 融合、可选重排、原生引用、流式输出、真多轮记忆。全部推理本地完成，不依赖任何云 API。

本仓库已按开源标准重建，设计文档见 `docs/superpowers/specs/2026-12-05-oss-rag-rebuild-design.md`；原课程实现整体归档于 `legacy/`（见文末"legacy 归档说明"）。

## 快速开始

环境要求：Python ≥ 3.10，本地运行中的 [Ollama](https://ollama.com)（默认地址 `http://127.0.0.1:8090`，可用环境变量 `OLLAMA_BASE_URL` 覆盖）。

```bash
# 安装（版本锁定见 pyproject.toml / uv.lock）
pip install -e .

# 拉取模型
ollama pull nomic-embed-text
ollama pull qwen2.5:7b-instruct-q4_K_M

# 建立知识库索引（ChromaDB）
python -m src.rag.ingestion

# CLI 问答一次
python -m src.rag.cli --question "什么是操作系统" --top-k 4 --prompt stepwise

# 或启动 Web 界面
streamlit run app.py
```

`--prompt` 可选 `baseline` / `stepwise`（默认）/ `reflective`。也可用 Docker 一键起（含 Ollama 服务）：

```bash
docker compose up --build
```

## 评测

```bash
python -m src.rag.eval --tasks retrieval,citation,judge \
  --csv data/eval_questions_v2.csv --out results/p2_eval.csv
```

- **检索层**：hit_rate / MRR / recall / nDCG（RetrieverEvaluator，题集含 30 道课程题 + 25 道 public_kb 题）
- **引用解析**：答案中每条 `[N]` 必须解析回真实来源，越界或空引用判失败
- **生成层**：Faithfulness / Relevancy（OllamaLLM 作 judge）
- **断点续跑**：`--resume`（追加式写盘，失败行自动重试）

注意：citation / judge 任务需要运行中的 Ollama。离线开发期全量 live 跑为 **deferred**——live 基线表待启动 Ollama 后补跑。

## 架构一览

```
data/ ─SimpleDirectoryReader→ SentenceSplitter(512/64) ─OllamaEmbedding→ ChromaDB
检索：BM25(jieba) + 向量双路 ─QueryFusionRetriever(RRF, k=60)→ 候选集
精排：Ollama /api/rerank（探测降级：端点不可用→纯 RRF 输出）
生成：CitationQueryEngine（原生引用）→ OllamaLLM 流式 → ChatMemoryBuffer 真多轮
入口：python -m src.rag.cli / streamlit run app.py / python -m src.rag.eval
```

## 数据与许可

- `data/`：自建中文课程文档（计算机网络、操作系统、数据库系统、RAG 笔记）
- `data/public_kb/`：公开语料——[CSE_course_RAG](https://huggingface.co/datasets/hatakekksheeshh/CSE_course_RAG)（HuggingFace 数据集，自述 MIT 许可）与 arXiv 摘要转写；来源与许可记录见 `data/public_kb/manifest.json`
- **发布门（诚实声明）**：HF 数据集许可的机器可证部分为其 README 自述 `license: mit`（本仓库内副本 grep 实证）；权威人工确认流程与个人信息核查见 `docs/release-checklist.md`

## legacy 归档说明

原课程实现（三路加权融合检索、adaptive 多轮检索、TF-IDF、评测脚本族与全部历史实验数据的口径说明）整体移入 `legacy/` 并冻结：仅修复了影响实验数据可信度的 N1/N2 两项，运行方式与已知缺陷清单见 `legacy/README.md`。

## 参与贡献 / 许可

- 贡献指引：`CONTRIBUTING.md`（提交信息用 Conventional Commits，`scripts/check_commit_style.py` 可自查）
- 安全披露：`SECURITY.md` · 行为准则：`CODE_OF_CONDUCT.md`
- 许可证：MIT（见 `LICENSE`）
