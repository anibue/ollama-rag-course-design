# 发布前核查清单

公开发布 / 大范围分发本仓库前，逐节勾选。

## 1. HF 数据集 license 门（双轨）

本机网络无法访问 huggingface.co（socket 层封锁），权威核验分两轨：

- [ ] **机器可证轨**：数据集 README 自带 `license: mit` YAML frontmatter，
      与 `data/public_kb/manifest.json` 的记录一致：

      ```bash
      rg -n "license" data/public_kb --glob "*.md" | head
      ```

- [ ] **人工确认轨**：浏览器打开
      https://huggingface.co/datasets/hatakekksheeshh/CSE_course_RAG ，
      核对页面 License 标签与仓库 LICENSE 文件。
      若发现不可再分发 → 停止发布，按 spec §8.1 将 public_kb 改为
      采集脚本获取（不随仓库分发数据）。

## 2. 个人信息扫描

- [ ] `git log --format="%an <%ae>" | sort -u` 逐条过目作者身份
- [ ] 已跟踪文件中不含不愿公开的姓名 / 学号 / 联系方式
      （重点：docs/ 课程文档、data/ 内容、legacy/ 注释）
- [ ] 未跟踪的封面 / 评分细则等课程交付物确认不会入库
- [ ] 本历史不做重写（spec 非目标），故历史提交作者信息按现状公开

## 3. 工程门

- [ ] CI 三 job 绿（lint / commit-style / test）
- [ ] `docker compose config` 校验通过
- [ ] `python -m pytest tests -q` 全绿
- [ ] README 中的命令逐条人工走查过一遍
- [ ] live 评测基线表已补跑并归档（需运行中的 Ollama）
