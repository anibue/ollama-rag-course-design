# legacy/ — 课程设计原始实现（已冻结）

## 1. 定位声明

本目录是本仓库（Ollama 本地 RAG 课程设计）的原始实现，2026-12 冻结归档（对应重建计划 P0 阶段）。
新实现按开源标准另起，见 `src/rag/`（P1 起建）；设计文档见 `docs/superpowers/specs/2026-12-05-oss-rag-rebuild-design.md`。

除下文第 3 节列出的 N1/N2 两项修复外，本目录代码保持课程设计提交时的原样；其余已知缺陷全部冻结并公开列于第 5 节，不再修复。

## 2. 运行方式

需在含项目依赖的 Python 环境运行（原课程环境为 conda env `nlprag`，Python 3.10）：

```
python legacy/rag_chain.py --question "什么是RAID？"
streamlit run legacy/app.py
python legacy/build_kb.py
```

> ⚠️ `build_kb.py` 会全量重建并覆盖 `chroma_db/knowledge_index.json`。

## 3. 已修复（仅 P0 范围）

- **N1**：`answer_question_adaptive` 二轮检索（Top-K=8）此前立即被 `[:top_k]` 截回 4，扩展邻居恒为 0 分恒被砍掉——"自适应多轮检索"实为死代码（已提交数据佐证：full30 系列全部 30 题 `average_retrieval_rounds=1.0`）。现二轮 8 片段全保留，扩展邻居拼接在去重结果之后、不参与排序竞争。
- **N2/A1**：`answer_question_adaptive` 参数贯通（`prompt_variant` / `expand_context_enabled` / `sufficiency_num_predict`），评测 runner 记录实际执行值而非 CLI 入参。

历史数据影响：`results/` 下 full30_20260621 系列 adaptive 行标注 `prompt_variant=baseline / context_expansion=False`，与实际执行（stepwise + True）不符；本修复只保证此后重跑记录真实，历史 CSV 保持原样不改动。

## 4. 已知限制

N1 修复使二轮上下文真实扩到 8+ 片段：与 NUM_CTX=2048 的余量未经运行验证（历史数据因旧截断从未暴露）。P4 重跑前应先单独实测 adaptive 路径的上下文 token 量，必要时调大 num_ctx。

## 5. 冻结缺陷清单

以下问题已审计确认、刻意不修（编号对应审计报告）：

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

勘误：N14/A14"源文件乱码"指控不成立——终端代码页显示问题，63 个文本文件 strict UTF-8 解码全部通过；7 个 src 文件带 BOM 无害。
