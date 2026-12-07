# -*- coding: utf-8 -*-
"""
Agent 路由准确性评估: 首引擎命中率 / 任意引擎命中率 / 混淆分布

用法:
    python benchmarks/eval_routing.py
    python benchmarks/eval_routing.py --max-questions 5

说明:
    评估直接驱动真实的 Agent 多引擎链路 (LLM 决策 -> function calling -> 回灌),
    用自定义 Logger 捕获每次工具调用的引擎名, 与标注的期望引擎比对。

    标注文件每行:
        {"id": "r01", "question": "...", "expected_engine": "sql_query",
         "expected_answer_contains": ["11766"]}

    三个指标口径:
      首引擎命中: Agent 第一次调用工具就选中期望引擎（最严格）
      任意命中:   期望引擎在整轮对话中被调用过（允许多轮补充检索）
      答案正确率: 带 expected_answer_contains 的题, 最终回答是否包含任一期望值
                  (匹配时忽略逗号与空白, 避免 86,300 / 86300 这类格式差异)
    首引擎与任意命中都统计, 因为多轮检索本身就是 Agent 的设计特性, 只看首轮会低估它。
"""
from __future__ import annotations

import argparse
import json
import os
import sys


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "src"))


def _load_qa(path: str) -> list:
    items = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def _normalize_answer(text: str) -> str:
    """去掉逗号与空白, 让 86,300 与 86300 能等价匹配"""
    return "".join(str(text).replace(",", "").replace("，", "").split())


def _answer_matches(answer: str, expected_values) -> bool:
    """回答包含任一期望值即算正确"""
    text = _normalize_answer(answer)
    return any(_normalize_answer(value) in text for value in expected_values)


class CapturingLogger:
    """替代生产 Logger, 只记录工具调用顺序, 不打印检索明细。

    生产 Logger 只向 stdout 打印, 无法被程序读取; 这里在评估侧继承同样的
    接口做捕获, 不改动生产代码。
    """

    def __init__(self):
        self.decisions = []

    def log_decision(self, round_num, tool, args):
        self.decisions.append(tool)

    def log_search(self, tool, args, result, round_num):
        pass

    def log_final_answer(self, question, answer, rounds):
        pass


def _build_agent(cfg):
    """按 main.cmd_agent 的同款装配方式构建 Agent（评估侧复用, 不改生产代码）"""
    from main import _get_llm_completion  # noqa: F401  确保 main 可导入
    from pipeline import EnterprisePipeline
    from agent.llm import LLMClient
    from agent.agent import Agent
    from agent.engines.vector_db import VectorEngine, KeywordEngine
    from agent.engines.database import DatabaseEngine

    vector_dir = os.path.join(ROOT, cfg["paths"]["vector_dir"])

    pipe = EnterprisePipeline(cfg)
    if not pipe.load_index():
        raise RuntimeError("索引未构建, 先运行 python main.py build")

    vector_eng = VectorEngine(vector_dir=vector_dir, embedding_func=pipe.emb_provider.encode)
    vector_eng.load_index()

    keyword_eng = KeywordEngine(vector_dir=vector_dir)
    keyword_eng.load_index()

    db_dir = os.path.join(ROOT, cfg["paths"]["sqlite_dir"])
    db_eng = DatabaseEngine(
        db_path=os.path.join(db_dir, "enterprise.db"),
        seed_demo_data=cfg["agent"].get("seed_demo_data", True),
    )

    def _db_tools():
        return [{
            "type": "function",
            "function": {
                "name": "sql_query",
                "description": "在 SQLite 数据库中执行 SQL 查询, 适合回答 多少/总计/平均/占比/排名 等结构化问题. "
                               "数据库表: " + db_eng.get_schema(),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "sql": {"type": "string", "description": "SQL 语句"},
                    },
                    "required": ["sql"],
                },
            },
        }]

    db_eng.get_tools = _db_tools

    llm = LLMClient(model=cfg["llm"]["model"])
    engines = {
        "vector_search": vector_eng,
        "keyword_search": keyword_eng,
        "sql_query": db_eng,
    }
    agent = Agent(
        llm=llm,
        logger=CapturingLogger(),
        max_rounds=cfg["agent"].get("max_search_rounds", 5),
        engines=engines,
    )
    return agent, db_eng


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Agent 路由准确性评估")
    parser.add_argument(
        "--qa",
        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "routing_eval.jsonl"),
        help="标注问题文件 (jsonl)",
    )
    parser.add_argument("--max-questions", type=int, default=None, help="最多评估前 N 条")
    parser.add_argument("--show-answers", action="store_true",
                        help="打印每题回答片段 (答案未命中时始终打印)")
    args = parser.parse_args()

    from main import _load_config

    cfg = _load_config()
    items = _load_qa(args.qa)
    if args.max_questions:
        items = items[:args.max_questions]
    if not items:
        print(f"标注文件为空: {args.qa}")
        return 1

    agent, db_eng = _build_agent(cfg)

    first_hits = 0
    any_hits = 0
    errors = []
    confusion = {}
    answer_check_total = 0
    answer_check_hits = 0
    answer_failures = []

    print("=" * 78)
    print("评估配置: 问题数=%d, max_rounds=%s"
          % (len(items), cfg["agent"].get("max_search_rounds", 5)))
    print("=" * 78)

    try:
        for item in items:
            expected = item["expected_engine"]
            logger = CapturingLogger()
            agent.logger = logger

            try:
                answer = agent.query(item["question"])
                decisions = logger.decisions
            except RuntimeError as error:
                errors.append(item["id"])
                print("%s ERROR %s | %s" % (item["id"], error, item["question"]))
                continue

            first = decisions[0] if decisions else "-"
            first_hit = first == expected
            any_hit = expected in decisions
            first_hits += 1 if first_hit else 0
            any_hits += 1 if any_hit else 0
            confusion.setdefault(expected, {}).setdefault(first, 0)
            confusion[expected][first] += 1

            # 答案正确性只在带标注值的题上统计
            answer_note = ""
            expected_values = item.get("expected_answer_contains")
            if expected_values:
                answer_check_total += 1
                answer_hit = _answer_matches(answer, expected_values)
                answer_check_hits += 1 if answer_hit else 0
                if not answer_hit:
                    answer_failures.append(item["id"])
                answer_note = " answer=%s" % ("OK" if answer_hit else "MISS")

            print("%s %s expected=%s first=%s calls=%s%s | %s"
                  % (item["id"],
                     "OK" if first_hit else ("PART" if any_hit else "MISS"),
                     expected, first, ",".join(decisions) or "-",
                     answer_note, item["question"]))
            if args.show_answers or (expected_values and not answer_hit):
                print("  [Answer] %s" % " ".join(str(answer).split())[:300])
    finally:
        db_eng.close()

    total = len(items)
    print("=" * 78)
    print("首引擎命中率: %.2f%% (%d/%d)" % (first_hits / total * 100.0, first_hits, total))
    print("任意命中率: %.2f%% (%d/%d)" % (any_hits / total * 100.0, any_hits, total))
    print("首引擎混淆分布:")
    for expected in sorted(confusion):
        detail = ", ".join("%s=%d" % item for item in sorted(confusion[expected].items()))
        print("  %-16s -> %s" % (expected, detail))
    if answer_check_total:
        print("答案正确率 (含期望值的题): %.2f%% (%d/%d)"
              % (answer_check_hits / answer_check_total * 100.0,
                 answer_check_hits, answer_check_total))
        if answer_failures:
            print("答案未命中: %s" % ", ".join(answer_failures))
    if errors:
        print("执行失败: %s" % ", ".join(errors))
    return 0


if __name__ == "__main__":
    sys.exit(main())
