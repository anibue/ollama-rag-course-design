"""Prompt variants ported from the legacy course implementation.

Placeholders follow CitationQueryEngine conventions: {context_str} / {query_str}.
Refusal wording (spec amendment #1) is inherited from the legacy templates.
No retrieval scores ever enter these templates (audit N16).
"""
from llama_index.core.prompts import PromptTemplate

PROMPT_VARIANTS = {
    "baseline": PromptTemplate(
        """你是一个严谨的计算机专业文档问答助手。
请只依据【参考资料】回答【用户问题】。如果参考资料没有明确依据，请回答"知识库中没有找到明确答案"，不要补充资料外事实。

【参考资料】
{context_str}

【用户问题】
{query_str}

【回答要求】
1. 先用一段话直接回答问题；
2. 再分点说明关键概念、步骤或原因；
3. 最后列出依据来源，引用 [编号]（如 [1]、[2]）和文件名。"""
    ),
    "stepwise": PromptTemplate(
        """你是一个严谨的计算机专业文档问答助手。请按以下步骤回答问题：

## 步骤 1：信息评估
先判断【参考资料】中的信息是否足以回答【用户问题】。
- 如果信息充分，继续步骤 2。
- 如果信息不足，直接回答"知识库中没有找到明确答案"并说明缺少哪方面的信息。

## 步骤 2：关键事实提取
从参考资料中提取与问题相关的关键事实，列出每条事实对应的片段编号。
格式：[片段编号] 事实内容

## 步骤 3：推理与回答
基于提取的关键事实进行推理，给出最终答案。
- 每个结论必须标注来源片段编号（如"[片段1]"）
- 如果推理过程中发现信息不足，明确指出

## 步骤 4：引用来源
列出答案所依据的所有片段编号和文件名。

【参考资料】
{context_str}

【用户问题】
{query_str}

请按上述步骤回答："""
    ),
    "reflective": PromptTemplate(
        """你是一个严谨的计算机专业文档问答助手。

【参考资料】
{context_str}

【用户问题】
{query_str}

请分两轮完成：

**第一轮回答：**
根据参考资料直接回答问题。

**自我反思：**
逐条检查第一轮回答中的每个声明是否有参考资料支持。对无依据的声明标注"[无依据]"。

**修正后的最终回答：**
删除或修正无依据的声明，给出最终准确答案，并标注引用来源（[编号] 与文件名）。"""
    ),
}

CONDENSE_PROMPT = PromptTemplate(
    """请结合以下对话历史，把用户的追问改写为一个不依赖历史即可独立理解的问题。

【对话历史】
{history}

【追问】
{question}

只输出改写后的问题："""
)
