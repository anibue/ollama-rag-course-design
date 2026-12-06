# P3 开源工程化（OSS Hardening）Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 把 feature 分支补齐到 GitHub Community Standards 全绿 + compose 一键起的开源工程基线（spec §6/§7）。

**Architecture:** 五任务串行：社区文件五件套+发布门 checklist → 工具链（ruff 配置/commit-style 脚本/pyproject build-system）→ GitHub Actions CI → compose 化（config 环境变量覆盖 + Dockerfile + compose）→ uv.lock + README 全文重写 + git 瘦身。全部测试离线；legacy/ 冻结不动不 lint。

**Tech Stack:** pyproject/hatchling、uv 0.6.12（uvx 提供 ruff）、GitHub Actions、docker-compose、Python 3.10（nlprag）。

**Spec:** `docs/superpowers/specs/2026-12-05-oss-rag-rebuild-design.md`（§6 仓库布局、§7 阶段、§8 外部核实；修订 #8：CI 全离线 mock，eval 保持本地跑）。

## Global Constraints

- Conventional Commits（feat:/fix:/docs:/chore:/ci: 等）持续；提交一律 pathspec 限定，永不触碰用户 3 个脏条目（docs/notes/dev.md、封面 doc、untracked readme_CN.md）。
- 解释器 `D:\anaconda\envs\nlprag\python.exe`；测试门控 `$LASTEXITCODE==0` 才 commit。
- 全部新增测试离线可跑（现有 43 passed 不得破坏）；legacy/ 不 lint、不改。
- git 瘦身只 `git rm --cached`（文件留盘），不做历史重写（spec 非目标）。
- 分支处置默认：完成后直接 `git push origin feature`，不问。
- HF `hatakekksheeshh/CSE_course_RAG` 权威 license 核验 = 用户浏览器人工确认（本机网络封锁 HF，三试两路皆死；机器可证部分=数据集 README 自证 `license: mit`，grep 实证）。发布门进 release-checklist.md，不阻塞工程任务。

## Review Focus

1. compose 内 app 必须真读 `OLLAMA_BASE_URL` 环境变量连 `http://ollama:11434`——T4 环境变量覆盖测试钉住。
2. commit-style 检查必须跳过 `Merge` 前缀提交，否则未来合并流被误伤——T2 测试钉住。
3. ruff 排除 legacy/，且 src/tests/app.py/scripts 当场清零——T2 验证步（不许 noqa 蒙混，除非一行内确有理由）。
4. CI 的 pytest 首跑下载 tiktoken 编码属 CI 正常联网，workflow 注释钉住，勿当离线门。
5. README 每条命令先跑真实 `--help` 对照再写——T5 验证步。

---

### Task 1: 社区文件五件套 + 发布门 checklist

**Files:**
- Create: `LICENSE`、`CONTRIBUTING.md`、`SECURITY.md`、`CODE_OF_CONDUCT.md`、`.github/ISSUE_TEMPLATE/bug_report.md`、`.github/ISSUE_TEMPLATE/feature_request.md`、`.github/PULL_REQUEST_TEMPLATE.md`、`docs/release-checklist.md`
- Test: `tests/test_repo_hygiene.py`

**Interfaces:**
- Produces: LICENSE（MIT，版权行 "Copyright (c) 2026 anibue"）；`docs/release-checklist.md` 含 HF gate 双轨与个人信息扫描指引。

- [ ] **Step 1 RED**：写 `tests/test_repo_hygiene.py::test_community_files_present`——断言 LICENSE 含 "MIT License"、CONTRIBUTING/SECURITY/CODE_OF_CONDUCT 存在且非空、ISSUE_TEMPLATE 目录 ≥2 个 md、PULL_REQUEST_TEMPLATE.md 存在、release-checklist.md 同时含 "HF" 与 "个人信息" 字样。Run: `pytest tests/test_repo_hygiene.py -q`。Expected: FAIL（文件缺失）。
- [ ] **Step 2 写八个文件**：COC 用 Contributor Covenant v2.1 精简中文化；SECURITY.md 报告渠道写 GitHub Security Advisories（私有披露）；CONTRIBUTING 记环境（nlprag/Python 3.10）、测试命令、Conventional Commits 规范与 commit-style 脚本用法；release-checklist 三节：①HF gate 双轨（自证 MIT + 用户打开 https://huggingface.co/datasets/hatakekksheeshh/CSE_course_RAG 人工确认；不合规则 public_kb 移出改采集脚本）②个人信息扫描（git log 作者信息、docs/ data/ 内姓名学号，逐项勾选）③工程门（CI 绿、compose 可起、全 suite 绿）。
- [ ] **Step 3 GREEN**：`pytest tests/test_repo_hygiene.py -q` → 1 passed；全 suite 44 passed → 门控提交 `chore: add MIT license, community health files, release checklist`（pathspec 八文件 + 测试文件）。

### Task 2: 工具链——ruff 配置 + commit-style 脚本 + build-system

**Files:**
- Create: `scripts/check_commit_style.py`
- Modify: `pyproject.toml`（加 `[build-system]` hatchling + `[tool.ruff]`）
- Test: `tests/test_repo_hygiene.py`（追加两测试）

**Interfaces:**
- Produces: `check_commit_style.py` CLI：`python scripts/check_commit_style.py <rev-range>`（如 `HEAD~1..HEAD`）→ 全部合规 exit 0，违规打印清单 exit 1；模块级 `SUBJECT_RE` 与 `def is_conventional(subject: str) -> bool`（跳过 `Merge` 前缀）。
- Consumes: 无（纯 stdlib + git）。

- [ ] **Step 1 RED**：追加 `test_commit_style_regex`（importlib.util 按路径加载脚本——文件名带连字符不可裸 import；断言 "feat: x" 合规、"docs: add" 合规、"update stuff" 不合规、"Merge branch 'x' into y" 跳过）与 `test_commit_style_on_recent_range`（subprocess 跑 `ee6a68b..HEAD` → exit 0，P2/P3 提交链全 Conventional）。Run。Expected: FAIL（脚本不存在）。
- [ ] **Step 2 实现**：`scripts/check_commit_style.py`——`SUBJECT_RE = re.compile(r"^(feat|fix|docs|style|refactor|perf|test|build|ci|chore|revert)(\([^)]+\))?!?: .+")`；`is_conventional` 对 `Merge ` 开头返回 True（跳过）；main 收 argv[1] rev-range，`git log --format=%s <range>` 逐条查。pyproject 加 `[build-system] requires=["hatchling"] build-backend="hatchling.build"` 与 `[tool.ruff]`（line-length=100、select=["E","F"]、extend-exclude=["legacy", ".superpowers", "docs"]）。
- [ ] **Step 3 本地 ruff 清零**：`uvx ruff check src tests app.py scripts`（uvx 按需取 ruff，不污染 nlprag）——有报错逐项最小修（删未用 import 等），复跑到 0 error。
- [ ] **Step 4 GREEN**：全 suite 46 passed → 门控提交 `chore: add ruff config, commit style gate, build-system`（pathspec scripts/check_commit_style.py pyproject.toml tests/test_repo_hygiene.py + ruff 触及的文件）。

### Task 3: GitHub Actions CI

**Files:**
- Create: `.github/workflows/ci.yml`
- Test: `tests/test_repo_hygiene.py`（追加一测试）

**Interfaces:**
- Produces: 三 job——`lint`（uvx ruff check .）、`commit-style`（push 事件查 `HEAD~1..HEAD`、PR 事件查 `${{ github.event.pull_request.base.sha }}..HEAD`，带 before-sha 缺失回退）、`test`（actions/setup-python 3.10 → pip install -e . pytest → `pytest tests -q`，timeout-minutes 15，注释钉住 tiktoken 首跑联网属正常）。

- [ ] **Step 1 RED**：追加 `test_ci_workflow_parses`（import yaml? stdlib 无 yaml——用文本断言代替：文件存在、含 "ruff check"、含 "pytest tests"、含三个 job 名 lint/commit-style/test、含 "python-version"）。Run。Expected: FAIL（文件不存在）。
- [ ] **Step 2 实现**：写 `.github/workflows/ci.yml`（结构按 Produces 钉死；push/pull_request 两触发；pip 缓存 action 可选）。
- [ ] **Step 3 GREEN**：全 suite 47 passed → 门控提交 `ci: add lint, commit-style, and test workflow`（pathspec 两文件）。（远端首跑结果在 push 后 GitHub 页面人工看，不作离线门。）

### Task 4: compose 化——env 覆盖 + Dockerfile + compose

**Files:**
- Create: `Dockerfile`、`docker-compose.yml`、`.env.example`
- Modify: `src/rag/config.py`（OLLAMA_BASE_URL 改环境变量覆盖）、`tests/test_config.py`（追加）、`tests/test_repo_hygiene.py`（追加）

**Interfaces:**
- Produces: `config.OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:8090")`；compose 两服务：`ollama`（ollama/ollama 镜像、11434、volume、entrypoint 拉 `nomic-embed-text` 与 `qwen2.5:7b-instruct-q4_K_M`）与 `app`（build .、environment `OLLAMA_BASE_URL=http://ollama:11434`、8501、depends_on）。

- [ ] **Step 1 RED**：追加 `tests/test_config.py::test_base_url_env_override`（monkeypatch.setenv 后 importlib.reload(config) → 值变更；fixture finally reload 还原，防污染其它测试）与 `tests/test_repo_hygiene.py::test_compose_stack_parses_and_wired`（文本断言：compose 含 "ollama" 与 "app" 两服务、`OLLAMA_BASE_URL=http://ollama:11434`、Dockerfile 存在、.env.example 含 OLLAMA_BASE_URL 行）。Run。Expected: FAIL。
- [ ] **Step 2 实现**：config 改 os.environ.get；Dockerfile（python:3.10-slim、COPY pyproject src app.py、pip install .、streamlit run app.py --server.address 0.0.0.0）；docker-compose.yml 按接口钉死；.env.example 一行 OLLAMA_BASE_URL=http://ollama:11434。
- [ ] **Step 3 GREEN**：全 suite 49 passed → 门控提交 `feat: env-configurable Ollama URL and docker compose stack`（pathspec 五文件）。（`docker compose up` 实机首起留用户，不作离线门——workflow 注释与 README 注明。）

### Task 5: uv.lock + README 全文重写 + git 瘦身

**Files:**
- Create: `uv.lock`（生成物）、新 `README.md`（全文重写覆盖）
- Modify: `.gitignore`（加 `results/` 与 `legacy/knowledge_index.json`）、`tests/test_repo_hygiene.py`（追加）
- Untack: `results/`（33 工件）、`legacy/knowledge_index.json`（2.9MB）——`git rm -r --cached`，文件留盘

**Interfaces:**
- Produces: README 大纲钉死——①简介（本地 Ollama RAG，重建说明链接 spec）②快速开始（pip install -e . → `python -m src.rag.ingestion` → `python -m src.rag.cli --question ...` / `streamlit run app.py`）③评测（eval CLI 命令 + live deferred 注记）④架构一览（ingestion→retrieval→rerank→pipeline 流程文字图）⑤数据与许可（public_kb 自证 MIT + HF 链接 + 发布门说明）⑥legacy 归档说明（指 legacy/README.md）⑦Contributing/License 链接。

- [ ] **Step 1 RED**：追加 `test_heavy_artifacts_untracked_but_on_disk`（subprocess `git ls-files -- results legacy/knowledge_index.json` 输出为空；Test-Path 两路径存在）。Run。Expected: FAIL（仍在跟踪）。
- [ ] **Step 2 uv lock**：`uv lock`（PyPI 可达）→ uv.lock 生成；`git status` 确认入册。
- [ ] **Step 3 README 重写**：先跑四条真实 `--help`（cli/eval/ingestion/`streamlit run` 无 help 则核 pyproject 依赖）取输出，再按大纲写全文；旧 README 课程内容不保留（历史在 git；归档说明链接 legacy）。
- [ ] **Step 4 瘦身**：`git rm -r --cached results; git rm --cached legacy/knowledge_index.json`；.gitignore 追加两行（文件留盘验证 Test-Path）。
- [ ] **Step 5 GREEN**：全 suite 50 passed → 门控提交两个：`docs: rewrite README for the rebuilt pipeline`（README.md uv.lock）→ `chore: untrack heavy artifacts, keep on disk`（.gitignore + rm --cached 的两个路径）。
- [ ] **Step 6 终验收**：全 suite 绿 + 四冒烟 EXIT 0 + git log P3 提交链 + 工作区仅用户 3 脏条目 → 按常设默认 `git push origin feature`。

---

## Self-Review

1. **Spec §6 覆盖**：LICENSE/CONTRIBUTING/SECURITY/COC/模板→T1；pyproject+uv.lock→T2/T5；CI→T3；compose→T4；README 重写→T5；git 瘦身→T5；个人信息 checklist→T1；HF gate 双轨→T1（本机不可达定稿）。§7 P3 验收=Community Standards 全绿（License/README/CoC/Contributing/Security/Issue 模板全有）+compose 一键起（离线验收到配置正确，实机首起留用户）+CI 绿（推后看）。
2. **Step scan**：无 TBD；每步单一动作。
3. **类型一致**：check_commit_style 的 is_conventional/ SUBJECT_RE 被 T2 测试与 T3 CI 消费，签名一致；config.OLLAMA_BASE_URL 被 T4 两处消费。
4. **Review Focus 五条**各有归属测试/验证步（1→T4、2→T2、3→T2、4→T3 注释、5→T5 验证步）。
5. **比例**：计划 ~140 行对 8+ 个产出文件，非代码转写。
