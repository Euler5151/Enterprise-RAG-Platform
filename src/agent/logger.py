# -*- coding: utf-8 -*-
"""
Agent 运行日志 (简单版, 输出到 stdout)

来源: Agentic Search Qwen/core/logger.py
"""
from __future__ import annotations
import json
from datetime import datetime


class Logger:
    """Agent 运行过程日志"""

    def log_decision(self, round_num: int, tool: str, args: str):
        print(f"  [Round {round_num}] 决策调用: {tool} | args={args[:150]}...")

    def log_search(self, tool: str, args: str, result: str, round_num: int):
        preview = result[:200] + "..." if len(result) > 200 else result
        print(f"  [Round {round_num}] {tool} 返回: {preview}")

    def log_final_answer(self, question: str, answer: str, rounds: int):
        print(f"\n{'='*60}")
        print(f"最终回答 (经过 {rounds} 轮搜索)")
        print(f"{'='*60}")
        print(answer)
