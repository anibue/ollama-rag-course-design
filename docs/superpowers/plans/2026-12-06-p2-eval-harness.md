# P2 Evaluation Harness Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the P2 evaluation layer per spec §5 + amendments #4/#9: retrieval metrics {hit_rate, mrr, recall, ndcg}, citation resolution check, and LLM-judge scores over a question set extended to public_kb — all offline-testable, live runs deferred.

**Architecture:** One new module `src/rag/eval.py` (question loading, filename→node_ids mapping, three per-question runners with fault tolerance + incremental CSV + resume-retry) plus a small `RAGPipeline.chat` extension exposing `contexts` (the exact citation chunks fed to the LLM) so judges and citation checks see what generation saw. Live Ollama runs are deferred by user decision (A): every acceptance gate runs offline with fakes.

**Tech Stack:** llama-index-core evaluation (`RetrieverEvaluator.from_metric_names`, `FaithfulnessEvaluator`, `RelevancyEvaluator`, sync `evaluate()` / async `aevaluate()`), existing `MockEmbedder`/`FakeLLM` fakes, stdlib csv/argparse/asyncio.

**Spec:** `docs/superpowers/specs/2026-12-05-oss-rag-rebuild-design.md` §5, amendments #4 (filename→node_ids) and #9 (four metrics + citation resolution check).

## Global Constraints

- 只新增 `src/rag/eval.py`、`tests/test_eval.py`、`data/eval_questions_v2.csv`；修改 `src/rag/pipeline.py`（chat 返回加 `contexts` 键）与 `README.md`（一行指针）；根 `eval_questions.csv`、`legacy/`、`data/public_kb/` 内容不动。
- 提交信息用 Conventional Commits（`feat:`/`fix:`/`test:`/`docs:`/`chore:`）+ 祈使句主题行——用户 2026-12-06 要求，P2 起生效。
- 全部测试离线（MockEmbedder/FakeLLM/FakeJudgeLLM），不连 127.0.0.1:8090；live 全量跑标 deferred，不是验收门（用户裁决 A）。
- 解释器：`D:\anaconda\envs\nlprag\python.exe`。
- pathspec 提交；用户 3 个脏条目（docs/notes/dev.md、封面 doc、untracked readme_CN.md）不碰。
- token_overlap 退役：新 harness 不实现；contains_expected_source 保留（T2 行内 `expected_source_hit`）。
- 新题草稿标 draft 状态：用户校对后、P4 重跑前定稿。
- CSV 读写统一 `utf-8-sig`（兼容旧文件与 Excel）。

## Review Focus

1. `expected_source` 在索引中无映射（文件名打错/未入库）→ 该行 success=0 + error 记录，run 不中断（T2 `test_bad_source_row_recorded_not_raised`）
2. resume 必须重试失败行而非跳过（T2 `test_resume_skips_only_successful_rows`）
3. 模型答案引用越界编号（如 [9] 而只有 4 个 source）→ citation_ok=False 明确记录（T3 `test_citation_out_of_range_flagged`）
4. judge LLM 输出非 yes/no → passing=False 不炸（T4 `test_judge_unparseable_output_scores_zero`）
5. 空 questions CSV → 可操作报错退出，非裸 traceback（T2 `test_empty_csv_raises_cleanly`）

---

### Task 1: 题集 v2 草稿（public_kb 覆盖）

**Files:**
- Create: `data/eval_questions_v2.csv`
- Test: `tests/test_eval.py`

**Interfaces:**
- Consumes: 根 `eval_questions.csv`（30 行，列 `id,category,question,reference_answer,expected_source`）；`data/public_kb/arxiv/`（arxiv_001..020）、`data/public_kb/cse_course_rag/`（cse_001..017）
- Produces: `data/eval_questions_v2.csv`——旧 30 行原样复制 + 新 ~25 行；新行 id 用 `p01`..`p25`（不与旧数字 id 冲突），category 取 `arxiv` 或 `cse_kb`，expected_source 为精确文件名（如 `arxiv_003_2605.22817v1.md`）

- [ ] **Step 1: 读 8 个样本文件**（arxiv_001/005/010/015/020、cse_001/007/013），掌握主题与可考事实
- [ ] **Step 2: 写 RED 测试 `test_questions_v2_structure`**：行数 ≥ 55；列头与旧文件一致；每个 expected_source 能在 `data/` 树中 glob 到同名文件；id 无重复
- [ ] **Step 3: 跑测试确认失败**（文件不存在 → collection error）
- [ ] **Step 4: 起草 ~25 新题并合并写出 CSV**（utf-8-sig）：question 用中文自然问句、reference_answer 1-2 句、答案必须真实出自该 expected_source 文件内容（不许编造——每题在草稿时回读原文核对）
- [ ] **Step 5: GREEN** + commit `feat: draft public_kb questions for eval v2`

### Task 2: 评测核心（mapping + retrieval runner + 容错/resume）

**Files:**
- Create: `src/rag/eval.py`
- Test: `tests/test_eval.py`

**Interfaces:**
- Consumes: `ingestion.build_index`/`load_index`；`retrieval.build_retrievers`/`fuse`；`config` 常量
- Produces（T3/T4 依赖）：
  - `load_questions(csv_path: Path) -> List[Dict]`（空文件/空列表 → ValueError("questions CSV is empty: ...")）
  - `source_to_node_ids(index) -> Dict[str, List[str]]`（metadata["source"] 文件名 → node id 列表）
  - `run_retrieval(index, embed_model, questions, out_csv, top_k, config_cols, resume=False) -> None`：逐行 try/except；增量 append（utf-8-sig，首行写表头）；resume 时先读已有 out_csv，跳过 `task==retrieval 且 success==True` 的 id，其余重跑追加（追加式 last-wins，--help 注明）；行含 `expected_source_hit`（retrieved node ids → 文件名集合 ⊇ expected_source）
  - CSV 通用列：`task,id,success,error` + 每任务指标列 + `config_cols`（llm_model, embed_model, prompt_variant, top_k, rerank_backend, timestamp）

- [ ] **Step 1: 写 RED 测试 4 个**（fixture：alpha/beta/gamma 三文档 MockEmbedder 索引——复用 tests/test_retrieval.py 语料模式；mini CSV 3 行：2 行好 source、1 行不存在的 source）：
  - `test_source_to_node_ids_maps_filenames`：alpha.md → 其全部 node id
  - `test_retrieval_rows_written_with_metrics`：top_k=4（全召回）→ 两行好 source success=1、hit_rate==1.0、四指标值 ∈[0,1]、expected_source_hit==True
  - `test_bad_source_row_recorded_not_raised`：坏行 success=0、error 非空、后续行仍写入
  - `test_resume_skips_only_successful_rows`：预写 out_csv（id=1 success=True、id=2 success=False）→ resume 跑 → id=1 无新行、id=2 有新行、id=3 有行
  - `test_empty_csv_raises_cleanly`：空 questions → ValueError 提示路径
- [ ] **Step 2: 确认 RED**（ImportError: cannot import name 'eval'——注：模块文件名 eval.py，import 走 `from src.rag import eval as rag_eval` 避免遮蔽 builtin）
- [ ] **Step 3: 实现 `src/rag/eval.py` 基础件**（RetrieverEvaluator.from_metric_names(["hit_rate","mrr","recall","ndcg"], retriever=fuse(...)).evaluate(query=str, expected_ids=[...])，同步 evaluate 即可）
- [ ] **Step 4: GREEN 全 suite** + commit `feat: retrieval eval runner with mapping, fault tolerance, resume`

### Task 3: 引用解析检查 + pipeline contexts 暴露

**Files:**
- Modify: `src/rag/pipeline.py`（chat 返回 dict 加 `"contexts": [n.get_content() for n in response.source_nodes]`）
- Modify: `src/rag/eval.py`（加 `run_citation(index, embed_model, llm, questions, out_csv, prompt_variant, config_cols, resume=False)`：`pipeline.chat(question)` → 物化 answer → 正则 `r"\[(\d+)\]"` 提取引用 → 每条 `1<=N<=len(sources)` 才 ok → 行：citations(json)、citation_ok、n_sources）
- Test: `tests/test_eval.py` + `tests/test_pipeline.py`

- [ ] **Step 1: RED（pipeline）**：`test_chat_exposes_contexts`（out["contexts"] 列表长度==len(out["sources"])、每项 str、alpha 问题下某项含"操作系统"）→ KeyError RED → 实现
- [ ] **Step 2: RED（eval）**：`test_citation_rows_ok_and_out_of_range`：FakeLLM 返回含 `[1]` 的固定答案 → citation_ok=True；返回含 `[9]` 的（4 sources 场景或小语料）→ citation_ok=False、citations 记录实际编号
- [ ] **Step 3: 实现 run_citation**
- [ ] **Step 4: GREEN 全 suite** + commit `feat: citation resolution check wired to pipeline contexts`

### Task 4: judge 接线 + eval CLI

**Files:**
- Modify: `src/rag/eval.py`（加 `run_judge(...)` + `main()`）
- Test: `tests/test_eval.py`

**Interfaces:**
- Produces: `run_judge(index, embed_model, judge_llm, questions, out_csv, prompt_variant, config_cols, resume=False)`——`FaithfulnessEvaluator(llm=judge_llm)` / `RelevancyEvaluator(llm=judge_llm)`，`asyncio.run(evaluator.aevaluate(query=q, response=answer, contexts=ctxs))`，行含 faithful/relevant（0.0/1.0）+ config 列含 judge_model；CLI `python -m src.rag.eval --tasks retrieval,citation,judge --csv data/eval_questions_v2.csv --out results/p2_eval.csv [--resume] [--top-k 4] [--prompt stepwise]`（懒建：main() 内 setup_proxy + Ollama/OllamaEmbedding；--help 零网络；--help epilog 注明 resume last-wins 与 live deferred）

- [ ] **Step 1: 写 RED 测试 3 个**：
  - `test_judge_yes_scores_pass`：FakeJudgeLLM（LLM 子类，同 tests/test_pipeline.py FakeLLM 模式含 async 四方法）返回 "yes" → faithful==1.0、relevant==1.0
  - `test_judge_unparseable_output_scores_zero`：返回 "无法判断" → 两指标 0.0、success=1（judge 解析失败≠行失败）
  - `test_eval_cli_help_exits_zero`：subprocess `-m src.rag.eval --help` returncode==0
- [ ] **Step 2: 确认 RED**
- [ ] **Step 3: 实现 run_judge + main()**
- [ ] **Step 4: GREEN 全 suite** + commit `feat: judge evaluators and eval CLI`

### Task 5: README 指针 + 终验收

- [ ] **Step 1: README.md** P1 指针行后追加一行：P2 评测入口 `python -m src.rag.eval --tasks retrieval,citation,judge --csv data/eval_questions_v2.csv --out results/p2_eval.csv`；live 全量跑 deferred 注记（启动 Ollama 后执行，非 CI 门）
- [ ] **Step 2: 冒烟**：`python -m src.rag.eval --help` EXIT 0
- [ ] **Step 3: 全 suite 绿 + git log 5 任务提交 + 工作区仅用户 3 脏条目**
- [ ] **Step 4: commit `docs: point README at eval harness entry`

---

## Self-Review

1. **Spec coverage**：四指标（T2）/filename→node_ids（T2 修订 #4）/引用解析检查（T3 修订 #9）/judge（T4）/题集扩 public_kb（T1）/逐题容错+增量写盘+实际配置列+resume 重试失败行（T2）/contains_expected_source 保留为 expected_source_hit（T2）/token_overlap 退役（不实现即退役，Global Constraints 钉住）——§5 全覆盖。
2. **Step scan**：无 TBD；每个测试给了断言对象与确定性来源（top_k=4 全召回使 hit_rate 恒 1.0，避开 T3 平局教训）。
3. **Type consistency**：三个 runner 签名同形（index, embed_model, [llm,] questions, out_csv, [prompt_variant,] config_cols, resume）；`from src.rag import eval as rag_eval` 全计划统一。
4. **Review Focus**：五条各有归属测试（T2×3、T3×1、T4×1）。
5. **Proportion**：计划长度与 P1 相当，代码块仅测试断言级。
