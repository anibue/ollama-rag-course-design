# 开源标准重建设计：Ollama 课程 RAG → LlamaIndex 管线

- 日期：2026-12-05
- 状态：待用户批准
- 决策方式：brainstorming 流程，本文档之前的全部路线决策已由用户逐项确认
- 范围仓库：`E:\2026春\ollama-rag-course-design`

## 1. 背景与动机

本仓库是 NLP 课程设计：基于 Ollama 的本地 RAG 计算机专业文档问答（自建 4 份中文文档 + public_kb 公开语料，41 文档 / 163 片段 JSON 索引，Streamlit/CLI 双入口）。

2026-12-05 完成全量静态审计，关键结论：

- 原 14 项质量指控：13 项属实、1 项不成立（"源文件乱码"为终端代码页显示问题，63 个文本文件 strict UTF-8 解码全部通过）。
- 新发现问题 22 项，其中两项 P0 关系到**已提交实验数据的可信度**：
  - **N1**（`src/rag_chain.py:505-513`）：adaptive 二轮取 `ADAPTIVE_TOP_K_SECOND=8` 个候选后立即被 `[:top_k]` 截回 4；扩展邻居恒为 0 分、恒在截断中被砍——"自适应多轮检索"为死代码。已提交数据佐证：`results/rag_strategy_compare_summary_full30_20260621.json` 记录 30 题全部 `average_retrieval_rounds=1.0`。
  - **N2**（`full30_runner.py:234-249` + `rag_chain.py:509/518`）：runner 把 CLI 入参原样写入 CSV，而 adaptive 路径实际强制 stepwise 模板与 `CONTEXT_EXPANSION=True`——strategy 对照实验的 adaptive 行混入两个未标注变量，README/课程报告引用了这批数据。

重建动机：审计判定该 repo 为课程作业级 demo，与社区完整开源 RAG 相比，在工程可信度（license、测试、CI、可复现部署）与检索基线（混合检索 + 重排 + 分离评测）两层均有实质差距。用户决定按开源标准重建。

## 2. 已确认决策（2026-12-05）

| 决策点 | 选择 | 备选（落选原因） |
|---|---|---|
| 重建路线 | **B：框架重建** | A 原地改造（自研保留但基线件全要自补）；C 平台化 Dify/RAGFlow（换产品，课程主体丢失） |
| 底座框架 | **LlamaIndex**（Context7 已核实现行 API：`QueryFusionRetriever(reciprocal_rerank, k=60)`） | Haystack 2.x（引用/记忆/评测需自拼，Ollama 走社区包） |
| 旧代码 | **归档 `legacy/` + N1/N2 最小修复** | 全量修复（违背"归档即冻结"）；删除（历史实验失去可复现性） |
| 已提交实验数据 | **不动**；重跑推迟到 P4 | 立即重跑（数小时 CPU 推理）；只改标注不重跑 |
| License | **MIT** | Apache-2.0 |
| rerank 后端 | **Ollama 原生 `/api/rerank`**（探测降级） | sentence-transformers（+~2GB torch）；推迟 P4 |
| adaptive 多轮检索 | **不移植**（N1 证明死代码；fusion+rerank 使其失去意义） | workflow 重实现（成本高、收益存疑） |
| 三路加权融合 | **不移植**（属课程实验，留 legacy 可复现） | 自定义融合 retriever |
| token_overlap 指标 | **退役**（审计 N6：混合语言盲区，噪声指标） | 修复 |
| 多轮对话 | **ChatMemoryBuffer 真记忆**（修复审计 A5"历史不进模型"） | 维持单轮、只改文档 |

## 3. 目标与非目标

**目标**

- **G1（L1 法律层）**：仓库带 MIT LICENSE；依赖许可兼容（现有 5 依赖均 MIT/BSD/Apache，合规）；public_kb 的 HF 数据集真实 license 必须核验，不可再分发则数据改为采集脚本获取。
- **G2（L2 工程层）**：GitHub Community Standards 全项（README/CONTRIBUTING/SECURITY/COC/issue+PR 模板/CI）；pyproject + uv.lock；pytest 单测；docker-compose 一键起；README 声称与行为一致（清除审计 N12/N13 类文档矛盾）。
- **G3（L3 基线层）**：混合检索（BM25+jieba + 向量）→ RRF 融合 → rerank → 原生引用 → 流式 → 真多轮；分离式评测（RetrieverEvaluator hit/MRR + judge 评测）+ 题集覆盖 public_kb。
- **G4（诚实归档）**：legacy/ 修复 N1/N2 后冻结，历史实验口径可复现、已知缺陷清单公开。

**非目标（明确不做）**

GraphRAG/LightRAG/知识图谱；API 服务化（FastAPI、多用户、权限）；LangFuse 等观测平台；git 历史重写（filter-repo）；新管线移植 adaptive；生产级 ANN 调优（当前规模 ChromaDB 内置索引足够）。另经 L3 参照复核显式排除（附理由，防实现期反复）：

- **Conformal abstention**：参照 A 需 120 题校准集，本题集共 30 题（参照 C 自证 n=50 都不显著）；轻量替代见 §4.1/§5 拒答条款。
- **三重评测（RAGAS+HHEM+DeepEval）**：三 judge 冗余，Faithfulness/Relevancy 双 judge 已覆盖。
- **Bootstrap CI95**：题集样本量撑不起统计显著性（参照 C 自标"n=50 不显著"）。
- **Contextual Retrieval**：本地 CPU 7B 对 163 片段是小时级一次性开销（参照 A 靠云 API+缓存近乎免费），小语料收益存疑；列为 P4 候选，届时单变量消融验证。
- **Eval 进 CI 门禁**：GitHub runner 跑不动本地 7B Ollama（参照 A 的 eval-smoke 依赖云 API+成本上限）；采用参照 C 的离线测试策略（CI 全离线 mock），评测保持本地跑。已知差距：无自动质量退化门禁，以"发布前本地全量 eval 对照 P2 baseline 表"的纪律性门禁替代。

## 4. 新架构

### 4.1 管线（`src/rag/` 包，全部本地 Ollama）

```
SimpleDirectoryReader → SentenceSplitter → OllamaEmbedding(nomic-embed-text)
  → ChromaDB persist（chroma_db/ 目录名终于名副其实）
  → 检索：VectorRetriever + BM25Retriever（jieba 预分词后经 existing_bm25 注入；bm25s 后端无 tokenizer 回调，不能直接传 jieba）
  → QueryFusionRetriever(mode="reciprocal_rerank", num_queries 默认 1)
  → Rerank（Ollama /api/rerank，降级链见 4.3）
  → CitationQueryEngine（原生引用，替换 [片段N] 手工方案）
  → OllamaLLM(qwen2.5:7b) 流式生成 + ChatMemoryBuffer
```

- **Prompt 三变体**（baseline/stepwise/reflective）移植为 LlamaIndex PromptTemplate，保留课程内容资产；模板统一允许"知识库无答案时如实说明"（拒答提示，与 §5 超纲题评测配套）。
- **UI 保留 Streamlit**，CLI 入口保留；会话循环按 ChatMemoryBuffer 重写，先取生成结果再写入历史（修复审计 N8 的历史错位/答案丢失路径）。
- **config 重写**：路径/模型/chunk/top_k/num_queries/rerank 开关与后端/prompt 变体集中；消除 import 副作用（NO_PROXY 处理移入显式 setup 函数）；**检索分数不进 prompt**（审计 N16 不复发）。

### 4.2 新增依赖（pyproject；版本在 P1 实现期经 Context7 核定后锁入 uv.lock）

`llama-index-core`、`llama-index-llms-ollama`、`llama-index-embeddings-ollama`、`llama-index-vector-stores-chroma`、`chromadb`、`rank-bm25`、`jieba`；保留 `streamlit`；`pypdf` 仅在多编码回退读取需要时保留。

### 4.3 rerank 降级链

1. 探测本机 Ollama `/api/rerank`（需较新 Ollama 版本 + bge-reranker 类模型在位）→ 用之；
2. 原生端点不可用 → 可选部署社区 rerank 适配服务（JeanHuit/reRank 等）为中间档，postprocessor 接口不变；
3. 仍不可用 → P1 阶段纯 RRF 融合输出，不引入 torch；
4. P4 实验期再评估是否上 sentence-transformers bge-reranker（质量上限最高，代价 ~2GB 依赖）。

### 4.4 legacy/

- 旧 `src/*.py` 全量移入 `legacy/`（保持相互 import 可运行），打**两个**最小修复：
  1. **N1**：二轮使用独立 top_k、移除 `[:top_k]` 截断、扩展邻居不参与排序竞争；
  2. **N2/A1**：`answer_question_adaptive` 参数贯通（expand_context_enabled / prompt_variant / num_predict），runner 记录**实际执行值**而非入参。
- 其余 P1/P2 缺陷**不修**：归档即冻结，缺陷以清单形式公开。
- `legacy/README.md`：说明与已提交实验数据的对应口径 + 已知缺陷清单（引用审计编号）。

## 5. 评测（`src/rag/eval.py` 重写）

- **检索层**：`RetrieverEvaluator`，指标集 {hit_rate, mrr, recall, ndcg}（均原生支持；附注：二值标注下 nDCG 分级增益退化、recall 与 hit 信息重叠，保留用于对照），现有 30 条题集 CSV 复用——其 expected_ids 为 node id 而非文件名，需 filename→node_ids 映射层（建库时记录 source→node id 索引）方可复用题集。
- **引用解析检查**：每条引用必须解析回真实 source（对齐参照 A 的 citation_eval.py 与参照 C 的归因率做法）。
- **生成层**：`FaithfulnessEvaluator` + `RelevancyEvaluator`（OllamaLLM 作 judge），替代两套分叉的自研忠实度实现（审计 N7）。
- **题集扩充**：新增题目覆盖 public_kb 主题（否则公开语料仍只是干扰项，审计 N5 的命中率饱和问题复发）；`expected_source` 指向对应文件；**加入超纲题并做拒答判定**（预期模型如实说明知识库无答案，与 §4.1 拒答提示配套）。
- **保留** `contains_expected_source`（简单诚实）；**退役** `token_overlap`。
- **框架要求**：逐题 try + 增量写盘（审计 N4 不复发）；CSV 记录实际执行配置（N2 类问题不复发）；`--resume` 重试失败行而非跳过。

## 6. 仓库布局（L2）

```
LICENSE  README.md(重写)  CONTRIBUTING.md  SECURITY.md  CODE_OF_CONDUCT.md
pyproject.toml  uv.lock
.github/{workflows/ci.yml, ISSUE_TEMPLATE/, PULL_REQUEST_TEMPLATE.md}
docker-compose.yml  .env.example
src/rag/{__init__,config,ingestion,pipeline,eval,cli}.py   app.py(Streamlit)
legacy/（旧 src/ + 两个修复 + README_legacy.md）
tests/（chunking、fusion、引用解析、eval 工具；LLM 一律 mock）
data/（不动）
docs/（本 spec + 现有课程文档归位）
results/  → git rm --cached + .gitignore（文件留盘不删）
chroma_db/ → ChromaDB 真目录；旧 knowledge_index.json 移入 legacy/
```

- **git 瘦身**：33 个 results 工件与 2.9MB 旧索引停止跟踪（历史保留，不做 filter-repo）。
- **发布前个人信息核查 checklist**（入发布流程）：封面 docx、评分细则等未跟踪文件不得入库；已跟踪内容中的个人身份信息人工过一遍后再公开仓库。

## 7. 阶段计划

| 阶段 | 内容 | 验收 | 量级 |
|---|---|---|---|
| P0 | legacy/ 归档 + N1/N2 修复 | legacy 在原口径下可运行（不重跑实验，仅保证可复现）；缺陷清单公开 | 0.5 天 |
| P1 | 新管线（4.1 全链）+ Streamlit/CLI 接入 + pytest 随写随测 | 问答/引用/流式/多轮可用；测试全绿 | 2-3 天 |
| P2 | 评测重写 + 题集扩充 | 新题集跑出 hit/MRR/faithfulness 基线表 | 1-2 天 |
| P3 | 开源工程化（L2 全项）+ README 诚实化 | Community Standards 全绿；compose 一键起；CI 绿 | 1-2 天（可与 P1 并行） |
| P4 | 实验重跑（新管线上策略对照）+ rerank 收益评估 + 超纲题与拒答判定（修订 #1 评测部分，经 P2 终审 I-2 裁决移入，2026-12-06 用户确认） | 干净 baseline 对照表；README 附新旧口径说明 | 推迟，P2 后另议 |

## 8. 实现期第一批外部核实

1. **HF `CSE_course_RAG` 真实 license**（发布合规前提；当前 manifest 中 MIT 为硬编码未验证）。不可再分发 → public_kb 移出仓库改采集脚本获取；若因此需重新采集，允许对 legacy 采集脚本做最小可用修复（或明说重写），不受"归档即冻结"约束。
2. **本机 Ollama 版本与 `/api/rerank` 可用性** + bge-reranker 模型在位情况（决定 4.3 走哪一级）。
3. **LlamaIndex 组件写码前逐个过 Context7**：CitationQueryEngine 当前用法、BM25Retriever 的 tokenizer 参数、Ollama rerank postprocessor 是否已存在（不存在则按降级链自封装薄 postprocessor）。

## 9. 风险与对策

| 风险 | 对策 |
|---|---|
| Ollama rerank 不可用 | 降级链已定（4.3），不阻塞 P1 |
| HF license 不明/不可再分发 | 代码先行，数据合规作为发布门前置；不合规即改采集脚本方案 |
| LlamaIndex 迭代快、API 变动 | uv.lock 锁版本；写码前 Context7 现查，不写过时 API |
| 新旧实验口径差异引发混淆 | P4 重跑时 README 附新旧口径对照；legacy 数据不删不改 |
| 中文 BM25 分词质量 | jieba 为社区通行做法；RetrieverEvaluator 数字说话，MRR 不达标再调 |

## 10. 自检记录

- 占位符扫描：无 TBD/TODO/待定。
- 一致性：§2 决策表与 §4/§5/§6/§7 逐项一致（adaptive 不移植 → §4.4 归档；token_overlap 退役 → §5；MIT → §6）。
- 审阅修订（2026-12-05）：经 L1-L4 审阅（官方 API 核验 / 社区基线 / 三个功能性 GitHub repo 真实抓取 diff / 审计追溯矩阵）后按 9 条已批准修订更新：拒答（#1）、BM25 中文路线（#2）、app 会话循环（#3）、node_ids 映射（#4）、rerank 中间档（#5）、采集脚本张力（#6）、非目标五项（#7/#8）、检索指标扩展（#9）；决策主干不变。
- 遗留开放项：审计 N16 注入面后半（KB 内容注入防护）未入修订，挂 P1 实现期顺带处置（KB 内容加分隔符与"资料非指令"声明）。
- 范围：单一子项目无需拆分；P4 明确推迟，不并入 P0-P3。
- 歧义消除：**"只修代码"限定为 N1/N2 两项**，legacy 其余缺陷冻结公开；**"数据不动"指已提交 results/ 工件留盘且内容不改**，重跑推迟不等于取消。
