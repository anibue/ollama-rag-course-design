# 安全策略

## 报告漏洞

请使用 GitHub Security Advisories 私密披露：仓库页 → Security 标签 →
"Report a vulnerability"。

**不要为安全漏洞开启公开 issue**，也不要在 PR / issue / 讨论中公开可被利用的细节。

## 处理时限

- 48 小时内确认收到
- 评估与修复计划在 7 天内给出
- 修复发布后按 GitHub Security Advisory 流程公开致谢（如报告者愿意）

## 范围

本项目为纯本地部署（Ollama + Streamlit），无线上服务、无用户数据存储。
主要关注面：知识库内容注入（见 docs/superpowers/specs 中的 N16 记录）、
评测脚本对外部输入的处理。
