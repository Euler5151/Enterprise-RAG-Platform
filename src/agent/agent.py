# -*- coding: utf-8 -*-
"""
Agent 多引擎编排

核心逻辑: LLM 作为"总指挥", 根据用户问题决定调用哪个引擎, 拿到结果后决定下一步,
最多 max_rounds 轮后出最终答案.

可用引擎:
- vector_search   (FAISS 向量检索)
- keyword_search  (BM25 关键词检索)
- sql_query       (SQLite 结构化查询)
- code_search     (占位, 可扩展)

来源: Agentic Search Qwen/core/agent.py, 改为 OpenAI 兼容接口 + 从 config 读
"""
from __future__ import annotations
import json
from typing import List, Dict, Any

from .llm import LLMClient
from .logger import Logger


SYSTEM_PROMPT = """你是企业智能问答 Agent, 负责根据用户问题选择正确的工具并生成回答.

可用工具:
1. vector_search  - 语义检索, 适合问概念/定义/政策条文
2. keyword_search - 精确关键词匹配, 适合包含特定术语(投诉/扣分/考核/申报)的问题
3. sql_query      - 结构化数据统计, 适合包含(多少/总计/平均/占比)的数值类问题

工作方式:
- 先用一个或多个工具收集信息
- 收到结果后判断是否需要进一步搜索
- 信息足够后给出最终答案, 标注来源

请严格按照 function calling 格式调用工具, 不要自行编造数据.
"""


class Agent:
    """多引擎编排 Agent"""

    def __init__(
        self,
        llm: LLMClient,
        logger: Logger = None,
        max_rounds: int = 5,
        engines: Dict[str, Any] = None,
    ):
        self.llm = llm
        self.logger = logger or Logger()
        self.max_rounds = max_rounds
        self.engines = engines or {}  # {"vector_search": VectorEngine, "keyword_search": KeywordEngine, "sql_query": DatabaseEngine}

        # 收集所有 tools 定义
        self.tools: List[dict] = []
        for eng in self.engines.values():
            if hasattr(eng, "get_tools"):
                self.tools.extend(eng.get_tools())

        print(f"[Agent] 初始化: engines={list(self.engines.keys())}, max_rounds={max_rounds}")

    # -------------------- 工具调用执行 --------------------

    def _execute_tool(self, tool_name: str, arguments: str) -> str:
        """根据工具名路由到对应引擎"""
        args = json.loads(arguments) if isinstance(arguments, str) else arguments

        # Vector
        if tool_name == "vector_search" and "vector_search" in self.engines:
            query = args.get("query", "")
            k = args.get("k", 5)
            return self.engines["vector_search"].search(query, k=k)

        # Keyword
        if tool_name == "keyword_search" and "keyword_search" in self.engines:
            kw = args.get("keyword", "")
            k = args.get("k", 5)
            return self.engines["keyword_search"].search(kw, k=k)

        # SQL
        if tool_name == "sql_query" and "sql_query" in self.engines:
            sql = args.get("sql", "")
            return self.engines["sql_query"].execute(sql)

        return f"未注册的工具: {tool_name}"

    # -------------------- 主循环 --------------------

    def query(self, question: str, context_hint: str = "") -> str:
        """
        Agent 多轮搜索 + 最终回答

        参数:
            question: 用户问题
            context_hint: 额外上下文 (比如 GraphRAG 全局归纳结果)

        返回:
            LLM 最终回答文本
        """
        messages: List[dict] = [
            {"role": "system", "content": SYSTEM_PROMPT},
        ]
        if context_hint:
            messages.append({
                "role": "system",
                "content": f"[已有的全局归纳上下文] {context_hint}",
            })
        messages.append({"role": "user", "content": question})

        search_rounds = 0

        for round_num in range(1, self.max_rounds + 1):
            search_rounds = round_num

            result = self.llm.chat_with_tools(messages, self.tools)

            # 没有 tool_calls → LLM 直接给出最终答案
            if not result["tool_calls"]:
                final = result.get("content", "").strip()
                if final:
                    self.logger.log_final_answer(question, final, round_num)
                    return final
                # 空回答, 继续下一轮
                messages.append({"role": "assistant", "content": ""})
                messages.append({"role": "user", "content": "请继续回答, 或者调用工具检索更多信息."})
                continue

            # 有 tool_calls → 执行所有调用, 把结果回灌
            # 注意: assistant message 的 tool_calls 必须先追加, 然后每个 tool_result 单独追加
            assistant_msg = {
                "role": "assistant",
                "content": result.get("content") or None,
                "tool_calls": [
                    {
                        "id": tc["id"],
                        "type": "function",
                        "function": {
                            "name": tc["name"],
                            "arguments": tc["arguments"],
                        },
                    }
                    for tc in result["tool_calls"]
                ],
            }
            messages.append(assistant_msg)

            for tc in result["tool_calls"]:
                self.logger.log_decision(round_num, tc["name"], tc["arguments"])
                tool_result = self._execute_tool(tc["name"], tc["arguments"])
                self.logger.log_search(tc["name"], tc["arguments"], tool_result, round_num)

                messages.append({
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "content": tool_result,
                })

        # 耗尽轮次, 用当前 messages 逼 LLM 出答案
        messages.append({
            "role": "user",
            "content": "已达到最大搜索轮次, 请基于已有信息给出最终回答, 不要再说需要更多信息.",
        })
        final = self.llm.chat(messages).strip()
        self.logger.log_final_answer(question, final, self.max_rounds)
        return final
