# P0 Legacy 归档与 N1/N2 修复 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 把课程旧实现从 `src/` 整体归档为 `legacy/`（可运行、历史口径可复现），并修复两个让已提交实验数据失真的缺陷 N1/N2。

**Architecture:** 纯机械归档（`git mv` 保历史；`legacy/` 与 `src/` 同深度，保住 `Path(__file__).parent.parent` 的仓库根解析）→ `rag_chain.py` adaptive 路径语义修复（二轮不截断、邻居不参与排序竞争、参数贯通）→ runner 记录实际执行值 → `legacy/README.md` 冻结缺陷清单。不重跑实验，不动 data/results。

**Tech Stack:** Python 3 + 既有 5 依赖（langchain-ollama / scikit-learn / streamlit / pypdf / requests）；pytest 仅作本地 dev 工具，不进 requirements.txt。

**Spec:** `docs/superpowers/specs/2026-12-05-oss-rag-rebuild-design.md`（§4.4 legacy 策略、§7 P0 行）

## Global Constraints

- 只修 N1 与 N2/A1；其余审计缺陷一律冻结（spec §4.4），不做顺手重构。
- 不改 `data/`、`chroma_db/`、`results/`、`eval_questions.csv` 内容；不重跑实验（spec §2/§10）。
- 不新增 runtime 依赖；`requirements.txt` 不动。
- `legacy/` 必须位于仓库根、与原 `src/` 同目录深度。
- 提交信息用英文祈使句（随 repo 现有风格）；提交用 pathspec 限定，避开用户未提交的 `docs/notes/dev.md`、封面 doc。
- 不改任何文件的编码/BOM 现状（N22 冻结项）。
- 旧实现与历史数据的对应口径写入 `legacy/README.md`（Task 4）。

## Review Focus

1. **二轮扩容后上下文逼近 NUM_CTX=2048 → 生成被截断。** 历史数据从未暴露（旧行为把二轮压回 4）。离线不可测 → Task 4 README"已知限制"记录，P4 重跑前实测。
2. **邻居仍可能来自相邻文档**（A2 冻结不修）→ 测试钉住"邻居拼接在后、不挤掉命中片段"：Task 2 `test_round1_default_expansion_appends_neighbors_after_ranked`。
3. **`expand_context_enabled=None` 应回退 config(True)**（镜像 `rag_chain.py:434` 模式）→ Task 2 断言 `result["context_expansion"] is True`。
4. **`num_predict=16` 截断误判"不足"**（N18 冻结，触发逻辑不动）→ Task 2 断言 `generate_calls[0]["num_predict"]` 默认 16、传参 64。
5. **runner 失败行兜底不崩**（`_safe_answer` 失败 dict 无新键）→ Task 3 验证 `.get` 模式 + 失败 dict 键集不变。

---

### Task 1: 归档移动与离线冒烟

**Files:**
- Move: `src/*.py`（11 个文件，无 `__init__.py`）→ `legacy/*.py`
- Modify: `README.md`（首段后加归档指针）
- Delete: `src/__pycache__/`（未跟踪残留）

**Interfaces:**
- Produces: `legacy/` 目录（后续任务全部编辑在其中）；git tag `pre-p0-legacy-archive`

- [ ] **Step 1: 打存档点 tag**（HEAD = 修订后 spec 所在提交）

```bash
git tag -a pre-p0-legacy-archive -m "Audit baseline: course implementation frozen before P0"
```

- [ ] **Step 2: 查看目录残留**

Run: `Get-ChildItem src -Recurse -Force`
Expected: 除 11 个 .py 外仅 `__pycache__/`

- [ ] **Step 3: 移动**

Run: `git mv src legacy`；若 `src/` 残留（仅未跟踪 `__pycache__`），`Remove-Item -Recurse -Force src`

- [ ] **Step 4: 离线冒烟**（不依赖 Ollama，验证 import 图与 argparse 存活）

Run: `python legacy/rag_chain.py --help`、`python legacy/build_kb.py --help`、`python legacy/full30_runner.py --help`、`python legacy/eval.py --help`
Expected: 四条全部打印用法并 exit 0

- [ ] **Step 5: 路径残留检查**

Run: `grep -rn "src/" legacy/*.py`
Expected: 0 命中（路径全是 `__file__` 相对）；若有代码行命中，仅修执行性路径字面量，注释不动

- [ ] **Step 6: 根 README 加归档指针**

首段后插入（原文照抄）：

> **归档说明（2026-12）**：本仓库正按开源标准重建，设计见 `docs/superpowers/specs/2026-12-05-oss-rag-rebuild-design.md`。原课程实现已整体移入 `legacy/` 并冻结：仅修复影响实验数据可信度的 N1/N2 两项，运行方式与已知缺陷见 `legacy/README.md`。本文档其余章节的 `python src/...` 命令暂未更新，全文重写安排在 P3。

（计划裁量：spec 未列此项，但移动后根 README 记载的 `python src/...` 命令即失效，一行指针是最小诚实补丁。）

- [ ] **Step 7: 提交**

```bash
git add legacy README.md
git commit -m "Archive course implementation into legacy/" -- legacy README.md
```

### Task 2: N1 + A1 修复（rag_chain.py adaptive 路径，TDD）

**Files:**
- Modify: `legacy/rag_chain.py:480-545`（`answer_question_adaptive` 与其上方新增 helper）；CLI `main()` adaptive 分支（:588 附近）
- Test: `tests/test_legacy_adaptive.py`（新建）

**Interfaces:**
- Consumes: `deduplicate_by_similarity`、`expand_context`、`format_context`（原样调用，不改动）
- Produces:
  - `_merge_with_expansion(ranked: List[Dict[str, object]], expanded: List[Dict[str, object]]) -> List[Dict[str, object]]` — ranked 顺序在前，`expanded` 中 id 未见过的按序拼接（按 id 去重；邻居 score 保持 0.0，不参与排序竞争）
  - `answer_question_adaptive` 追加两个尾参（现有参数与顺序不变）：`prompt_variant: str = "stepwise"`、`sufficiency_num_predict: int = 16`
  - result dict：`"prompt_variant"` 改为记录实际入参（现为硬编码 `"stepwise"`）；新增 `"context_expansion": bool`（实际生效值）

- [ ] **Step 1: 环境就绪**

Run: `python -m pytest --version`（缺失则 `pip install pytest`）；`python -c "import langchain_ollama, sklearn"`

- [ ] **Step 2: 写失败测试** `tests/test_legacy_adaptive.py`（全文如下，monkeypatch 掉全部 Ollama 调用，离线可跑）

```python
"""P0 修复的离线单元测试：N1（二轮不截断/邻居不竞争）与 N2/A1（参数贯通）。"""
import sys
from pathlib import Path

import pytest

LEGACY_DIR = Path(__file__).resolve().parent.parent / "legacy"
sys.path.insert(0, str(LEGACY_DIR))

import rag_chain  # noqa: E402


def _chunk(cid: str, score: float, onehot: int) -> dict:
    emb = [0.0] * 12
    emb[onehot] = 1.0
    return {
        "id": cid, "content": f"片段 {cid}", "source": "computer_networks.md",
        "page": 0, "char_count": 100, "score": score,
        "embedding": emb, "retrieval_mode": "hybrid",
    }


class _FakeOllama:
    def __init__(self, sufficiency_text: str) -> None:
        self.sufficiency_text = sufficiency_text
        self.retrieve_calls = []
        self.generate_calls = []
        self.expand_calls = 0

    def retrieve(self, question, top_k, mode="hybrid"):
        self.retrieve_calls.append((top_k, mode))
        return [_chunk(f"c{i:02d}", 1.0 - 0.1 * i, i) for i in range(top_k)]

    def generate(self, prompt, model=None, num_predict=None, timeout=None):
        self.generate_calls.append({"prompt": prompt, "num_predict": num_predict})
        if len(self.generate_calls) == 1:
            return self.sufficiency_text
        return "答案正文。"

    def expand(self, chunks, window=1):
        self.expand_calls += 1
        return list(chunks) + [_chunk("neighbor-1", 0.0, 10), _chunk("neighbor-2", 0.0, 11)]


@pytest.fixture
def install_fake(monkeypatch):
    def _install(sufficiency_text: str) -> _FakeOllama:
        fake = _FakeOllama(sufficiency_text)
        monkeypatch.setattr(rag_chain, "retrieve", fake.retrieve)
        monkeypatch.setattr(rag_chain, "generate_with_ollama", fake.generate)
        monkeypatch.setattr(rag_chain, "expand_context", fake.expand)
        return fake
    return _install


def test_round1_default_expansion_appends_neighbors_after_ranked(install_fake):
    fake = install_fake("信息充分，无需补充。")
    result = rag_chain.answer_question_adaptive("Q", top_k=4)
    ids = [s["id"] for s in result["sources"]]
    assert ids[:4] == ["c00", "c01", "c02", "c03"]       # 命中在前
    assert set(ids[4:]) == {"neighbor-1", "neighbor-2"}  # 邻居在后、不挤掉命中
    assert result["retrieval_rounds"] == 1
    assert result["context_expansion"] is True           # None → 回退 config(True)
    assert result["prompt_variant"] == "stepwise"
    assert fake.generate_calls[0]["num_predict"] == 16    # 充分性判断默认 16


def test_round2_keeps_all_eight_candidates_no_retruncation(install_fake):
    fake = install_fake("信息不足，需要补充检索。")
    result = rag_chain.answer_question_adaptive("Q", top_k=4)
    ids = [s["id"] for s in result["sources"]]
    assert fake.retrieve_calls == [(4, "hybrid"), (8, "hybrid")]
    assert ids[:8] == [f"c{i:02d}" for i in range(8)]     # 二轮 8 个全保留，不再 [:4]
    assert result["retrieval_rounds"] == 2
    assert set(ids[8:]) == {"neighbor-1", "neighbor-2"}


def test_expand_context_enabled_false_is_respected(install_fake):
    fake = install_fake("信息不足。")
    result = rag_chain.answer_question_adaptive("Q", top_k=4, expand_context_enabled=False)
    assert fake.expand_calls == 0                         # 旧实现忽略该参数
    assert result["context_expansion"] is False


def test_prompt_variant_passthrough(install_fake, monkeypatch):
    fake = install_fake("信息充分。")
    monkeypatch.setattr(rag_chain, "PROMPT_TEMPLATE_REFLECTIVE", "REF[{context}|{question}]")
    result = rag_chain.answer_question_adaptive("Q", top_k=4, prompt_variant="reflective")
    assert fake.generate_calls[1]["prompt"].startswith("REF[")
    assert result["prompt_variant"] == "reflective"


def test_sufficiency_num_predict_passthrough(install_fake):
    fake = install_fake("信息充分。")
    rag_chain.answer_question_adaptive("Q", top_k=4, sufficiency_num_predict=64)
    assert fake.generate_calls[0]["num_predict"] == 64


def test_merge_with_expansion_edge_cases():
    ranked = [_chunk("c0", 0.9, 0), _chunk("c1", 0.8, 1)]
    assert [c["id"] for c in rag_chain._merge_with_expansion(ranked, [])] == ["c0", "c1"]
    dup = [_chunk("c1", 0.8, 1), _chunk("c2", 0.0, 2)]
    assert [c["id"] for c in rag_chain._merge_with_expansion(ranked, dup)] == ["c0", "c1", "c2"]
```

（测试里的 one-hot embedding 保证 `deduplicate_by_similarity` 不会把候选聚成一簇。）

- [ ] **Step 3: 跑测试确认失败**

Run: `python -m pytest tests/test_legacy_adaptive.py -v`
Expected: FAIL（`_merge_with_expansion` 不存在 / `context_expansion` 键缺失 / `expand_context_enabled=False` 仍触发 expand / prompt 未贯通）

- [ ] **Step 4: 实现**（锚点为移动前行号）

a. `answer_question_adaptive` 上方新增 `_merge_with_expansion`（签名见 Interfaces；函数体由测试决定，一行规则已定）。

b. `answer_question_adaptive` 体重写（:489-540），语义锚点：
- `:498` `num_predict=16` → `num_predict=sufficiency_num_predict`
- `:509-513` 改为：

```python
should_expand = CONTEXT_EXPANSION if expand_context_enabled is None else expand_context_enabled  # 镜像 :434
ranked = deduplicate_by_similarity(retrieved)          # 去掉 [:top_k] 截断（N1 核心）
if should_expand:
    # 邻居基于去重后的代表片段计算，拼接在后，不参与排序竞争
    retrieved = _merge_with_expansion(ranked, expand_context(ranked, window=EXPANSION_WINDOW))
else:
    retrieved = ranked
```

- `:518` 硬编码 `PROMPT_TEMPLATE_STEPWISE` → 复用 `:439-443` 的模板字典 `.get(prompt_variant, PROMPT_TEMPLATE_STEPWISE)`
- result：`"prompt_variant": prompt_variant`；新增 `"context_expansion": bool(should_expand)`
- 不动：`:504` 的 `"不足" in sufficiency` 触发逻辑（N18 冻结）、`:501` retrieve_time 含充分性耗时（N17 冻结）

c. CLI `main()` adaptive 分支（:588 附近）：补传 `prompt_variant=args.prompt`

- [ ] **Step 5: 跑测试确认通过**

Run: `python -m pytest tests/test_legacy_adaptive.py -v`
Expected: 6 项全 PASS

- [ ] **Step 6: 提交**

```bash
git add legacy/rag_chain.py tests/test_legacy_adaptive.py
git commit -m "Fix N1/N2 in legacy adaptive path: keep second-round chunks, non-competing neighbors, parameter passthrough" -- legacy/rag_chain.py tests/test_legacy_adaptive.py
```

### Task 3: N2 runner 侧 — 记录实际执行值

**Files:**
- Modify: `legacy/rag_chain.py`（`answer_question` result dict，:454-467 区域）
- Modify: `legacy/full30_runner.py`（全部 args 直写站点）

**Interfaces:**
- Consumes: Task 2 的 result 实际值键（`prompt_variant`、`context_expansion`）
- Produces: CSV 与 summary 的 `prompt_variant`、`context_expansion` 字段反映实际执行值

- [ ] **Step 1: `answer_question` result dict 加实际值键**

`:461`（`"prompt_variant": prompt_variant,`）后插一行：`"context_expansion": bool(should_expand),`

- [ ] **Step 2: full30_runner 逐站点改写**（先 grep 定位）

定位：`grep -n "\"prompt_variant\": args\|\"context_expansion\": args" legacy/full30_runner.py`（命中约 :181/:184/:246/:249/:279/:282/:311/:321/:387/:390/:419/:422 + summary :200/:203/:335/:352）
规则：行字段改 `(answer_result_var or {}).get("prompt_variant", <原入参>)`、同法 `context_expansion`（局部变量名以各站点为准；:311 的 prompt_compare 循环入参是 `variant`，兜底用 `variant`）；summary 字段改取该配置块 `rows[0]` 的实际值，无行兜底 args。

- [ ] **Step 3: 验证**

Run: `grep -n "\"prompt_variant\": args\|\"context_expansion\": args" legacy/full30_runner.py`
Expected: 0 命中；`_safe_answer` 失败 dict（:104-114）键集不变（`.get` 兜底生效）

- [ ] **Step 4: 冒烟与回归**

Run: `python legacy/full30_runner.py --help`；`python -m pytest tests/test_legacy_adaptive.py -v`
Expected: 用法打印正常；6 项 PASS

- [ ] **Step 5: 提交**

```bash
git add legacy/rag_chain.py legacy/full30_runner.py
git commit -m "Record actual prompt/expansion config in full30 runner rows and summaries" -- legacy/rag_chain.py legacy/full30_runner.py
```

### Task 4: legacy/README.md 冻结清单与终验收

**Files:**
- Create: `legacy/README.md`

**Interfaces:**
- Consumes: 冻结后的 legacy 状态（Task 1-3 产出）

- [ ] **Step 1: 写 `legacy/README.md`**，五节内容如下：

1. **定位声明**：本目录是课程设计原始实现，2026-12 冻结归档（对应 spec P0）；新实现见 `src/rag/`（P1 起建）。
2. **运行方式**（三条命令）：`python legacy/rag_chain.py --question "..."`；`streamlit run legacy/app.py`；`python legacy/build_kb.py`（警告：全量重建并覆盖 `chroma_db/knowledge_index.json`）。
3. **已修复（仅 P0 范围）**：N1（二轮扩容曾被 `[:top_k]` 截回、邻居恒被砍——"自适应多轮"实为死代码；现二轮 8 片段全保留、邻居拼接在后不参与竞争）；N2/A1（`answer_question_adaptive` 参数贯通 + runner 记录实际执行值）。附历史数据影响说明（原文）：「results/ 下 full30_20260621 系列 adaptive 行标注 `prompt_variant=baseline / context_expansion=False`，与实际执行（stepwise + True）不符；本修复只保证此后重跑记录真实，历史 CSV 保持原样不改动。」
4. **已知限制**（原文照抄）：「N1 修复使二轮上下文真实扩到 8+ 片段：与 NUM_CTX=2048 的余量未经运行验证（历史数据因旧截断从未暴露）。P4 重跑前应先单独实测 adaptive 路径的上下文 token 量，必要时调大 num_ctx。」
5. **冻结缺陷清单**：下表原样放入。

| 编号 | 问题 | 严重度 |
|---|---|---|
| A2 | expand_context 跨文档串邻居（40 边界实测） | P1 |
| A3 | 每问全量读索引/重建 embedder/现拟 TF-IDF，零缓存 | P1 |
| A4 | 实体匹配吞疑问词 + 子串误匹配（"AI"⊂"chain"） | P1 |
| A5 | 会话历史从不进模型，"多轮"名不符实 | P1 |
| A6 | 忠实度检查用截断 500 字符的 sources 重建上下文 | P1 |
| A7 | JSON 线性索引、chroma_db 目录名不副实 | P1 |
| A11 | 生成/嵌入两套调用抽象，无重试无错误分类 | P1 |
| N3 | full30 weight 任务恢复缺 reload，顺序依赖脏配置 | P1 |
| N4 | eval 单题失败全 run 报废、无增量写盘 | P1 |
| N5 | 评测集只覆盖 10/163 片段，命中率饱和 | P1 |
| N6 | token_overlap 混合语言盲区，覆盖度失真 | P1 |
| N7 | 双忠实度实现分叉且双方正则脆弱 | P1 |
| N8 | app.py 异常路径历史错位/答案丢失 | P1 |
| N9 | weight_tune 异常路径残留脏权重 + 恢复缺陷 | P1 |
| N10 | collect_public_kb 网络单点/license 硬编码/误删风险 | P1 |
| N11 | build_kb 损坏 PDF 全停、同名 source 冲突、overlap 无校验 | P1 |
| N12 | 死配置被 README 当活配置记录 | P2 |
| N13 | README 与代码行为矛盾（多轮/--prompt/dev.md 路径） | P2 |
| N15 | 去重阈值不进 config、去重后不补位、吞 ValueError | P2 |
| N16 | 综合分进 prompt + KB 内容注入面（后半由 P1 新管线处置） | P2 |
| N17 | adaptive retrieve_time 混入充分性生成耗时 | P2 |
| N18 | "不足"子串误判、拒答短语匹配脆弱 | P2 |
| N19 | compare 脚本族四份复制粘贴 + 字段漂移 | P2 |
| N20 | 全库 print 无日志、Dict[str,object]+str() 强转 | P2 |
| N21 | --resume 跳过失败行、30 题硬编码、配置指纹不校验 | P2 |
| N22 | BOM 混用、sys.path 追加遮蔽风险等卫生问题 | P2 |
| A10 | eval 指标族薄弱（子串命中、3 条拒答题不吃 run 配置） | P2 |
| A12 | min-max 当次归一，跨查询不可比 | P2 |
| A13 | config import 副作用改 NO_PROXY | P2 |

另加勘误一行：「N14/A14"源文件乱码"指控不成立——终端代码页显示问题，63 个文本文件 strict UTF-8 解码全部通过；7 个 src 文件带 BOM 无害。」

- [ ] **Step 2: 终验收**

Run: `python -m pytest tests/test_legacy_adaptive.py -v`；`python legacy/rag_chain.py --help`；`git log --oneline -n 5`
Expected: 6 项 PASS；用法正常；P0 共 4 个提交 + 1 个 tag，`src/` 不存在、`legacy/` 11 个 py

- [ ] **Step 3: 提交**

```bash
git add legacy/README.md
git commit -m "Add frozen-state README for legacy implementation" -- legacy/README.md
```

---

## Self-Review 记录

- **Spec coverage**：§4.4 归档移动→T1；N1→T2；N2/A1→T2+T3；README_legacy+缺陷清单→T4；§7 P0 验收（可运行冒烟+清单公开）→T1/T4。根 README 指针为计划裁量（T1 Step 6 已注明理由）。
- **Step scan**：每步单动作；T2 Step 4b 为同一函数的一次连贯重写，锚点行号齐备。
- **Type consistency**：`_merge_with_expansion` 签名 T2 定义、T2 测试使用一致；`context_expansion: bool` 两个 answer 函数与 runner `.get` 一致；`sufficiency_num_predict` 命名全文一致。
- **Review Focus**：五条各有落点（1→T4 文档钉住；2-4→T2 测试；5→T3 验证步骤）。
- **Proportion**：测试全文是决策本体（fake 形状、断言值）；helper 函数体省略（由测试决定）；adaptive 重写以语义锚点而非代码转写给出。
