# -*- coding: utf-8 -*-
"""
LLM 客户端

基于 OpenAI 兼容接口 (DashScope base_url), 支持:
- chat: 纯文本生成
- chat_with_tools: 带工具函数调用 (Agent 多引擎编排核心)

来源: Agentic Search Qwen/core/llm.py, 改为从 config.yaml + 环境变量读配置
"""

from __future__ import annotations
import json
import os
from typing import List, Dict


class LLMClient:
    """兼容 OpenAI 的 LLM 客户端 (DashScope)"""

    def __init__(self, model: str = None, api_key: str = None, base_url: str = None):
        # 延迟 import, 避免没装 openai 时 import 报错
        from openai import OpenAI

        self.model = model or os.getenv("LLM_MODEL") or "qwen-plus"
        api_key = api_key or os.getenv("DASHSCOPE_API_KEY") or os.getenv("LLM_API_KEY")
        base_url = base_url or os.getenv("LLM_BASE_URL") or "https://dashscope.aliyuncs.com/compatible-mode/v1"

        if not api_key:
            raise ValueError("需要 DASHSCOPE_API_KEY 环境变量")

        self.client = OpenAI(api_key=api_key, base_url=base_url)
        print(f"[LLMClient] model={self.model}, base_url={base_url}")

    def chat(self, messages: list[dict], temperature: float = 0.1, max_tokens: int = 4096) -> str:
        """纯文本生成"""
        try:
            response = self.client.chat.completions.create(
                model=self.model, messages=messages,
                temperature=temperature, max_tokens=max_tokens,
            )
            return response.choices[0].message.content or ""
        except Exception as e:
            return json.dumps({"error": str(e)}, ensure_ascii=False)

    def chat_with_tools(self, messages: list[dict], tools: list[dict], temperature: float = 0.1) -> dict:
        """工具函数调用 (Agent 核心)"""
        try:
            response = self.client.chat.completions.create(
                model=self.model, messages=messages,
                tools=tools, tool_choice="auto", temperature=temperature,
            )
            message = response.choices[0].message

            result = {"content": message.content or "", "tool_calls": []}
            if message.tool_calls:
                for tc in message.tool_calls:
                    result["tool_calls"].append({
                        "id": tc.id,
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    })
            return result
        except Exception as e:
            return {"content": json.dumps({"error": str(e)}, ensure_ascii=False), "tool_calls": []}
