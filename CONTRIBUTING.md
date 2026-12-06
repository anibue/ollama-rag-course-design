# 贡献指南

感谢关注本项目！这是一个基于 LlamaIndex + 本地 Ollama 的中文课程知识 RAG 问答系统。

## 环境准备

- Python 3.10+
- 本地 Ollama 服务（仅问答/评测的 live 部分需要；测试全部离线可跑）

```bash
pip install -e .
```

## 运行测试

```bash
python -m pytest tests -q
```

测试全部离线：LLM 与向量均用 fake 替身，不需要 Ollama 在线。

## Commit 规范

使用 Conventional Commits（`feat:` / `fix:` / `docs:` / `test:` / `chore:` / `ci:` + 祈使句主题行）：

```bash
python scripts/check_commit_style.py main..HEAD   # 提交前自查
```

## PR 要求

1. 全套测试绿（`python -m pytest tests -q`）
2. Commit 风格自查通过（见上）
3. 描述动机与影响面，不只贴 diff
