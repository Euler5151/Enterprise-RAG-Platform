# -*- coding: utf-8 -*-
"""
GraphRAG Global 与 Native RAG 的归纳覆盖对比

用法:
    python benchmarks/eval_graphrag.py
    python benchmarks/eval_graphrag.py --max-questions 2

说明:
    对同一批「全局归纳类」问题分别取两条链路的结果:
      Native   : Hybrid + MultiQuery + Rerank 检索 top-k 片段后直接生成
      GraphRAG : 微软 GraphRAG Global Search (社区报告 map-reduce 归纳)

    指标是「期望概念覆盖率」: 标注的每个概念词是否出现在回答中。
    这是可复现的客观指标, 但只衡量覆盖面, 不等于答案正确性;
    两个数值需要结合人工阅读一起看。

    前置条件: GraphRAG 索引已构建 (python main.py graphrag-build)，
    且 graphrag CLI 在 PATH 上。未满足时脚本会明确报告失败, 不伪造结果。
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


def _coverage(answer: str, concepts) -> tuple:
    """返回 (命中数, 命中概念列表)；概念按子串匹配"""
    text = str(answer or "")
    hit = [concept for concept in concepts if concept in text]
    return len(hit), hit


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="GraphRAG vs Native RAG 归纳覆盖对比")
    parser.add_argument(
        "--qa",
        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "graphrag_eval.jsonl"),
        help="标注问题文件 (jsonl)",
    )
    parser.add_argument("--max-questions", type=int, default=None, help="最多评估前 N 条")
    parser.add_argument("--no-graphrag", action="store_true", help="只跑 Native, 用于对照")
    parser.add_argument("--show-answers", action="store_true",
                        help="打印两条链路的回答片段, 便于人工核对覆盖率的含义")
    args = parser.parse_args()

    from main import _get_llm_completion, _load_config
    from pipeline import EnterprisePipeline
    from graph_rag import GraphRAGRunner

    cfg = _load_config()
    items = _load_qa(args.qa)
    if args.max_questions:
        items = items[:args.max_questions]
    if not items:
        print(f"标注文件为空: {args.qa}")
        return 1

    pipe = EnterprisePipeline(cfg)
    if not pipe.load_index():
        print("错误: 索引未构建, 先运行 python main.py build")
        return 1
    llm_completion = _get_llm_completion(cfg["llm"]["model"])

    runner = None
    if not args.no_graphrag:
        root_dir = os.path.join(ROOT, cfg["graphrag"]["root_dir"])
        runner = GraphRAGRunner(root_dir=root_dir,
                                method=cfg["graphrag"].get("default_method", "global"))

    native_total = 0
    graph_total = 0
    graph_concept_total = 0
    graph_failures = []
    concept_total = 0

    print("=" * 78)
    print("评估配置: 问题数=%d, graphrag=%s" % (len(items), runner is not None))
    print("=" * 78)

    for item in items:
        concepts = item.get("expected_concepts", [])
        concept_total += len(concepts)

        native_answer = pipe.ask(item["question"], llm_completion)
        native_hit, native_list = _coverage(native_answer, concepts)
        native_total += native_hit

        graph_note = "跳过"
        graph_hit = 0
        if runner is not None:
            graph_answer = runner.search_global(item["question"])
            if not graph_answer or len(graph_answer.strip()) < 10:
                graph_failures.append(item["id"])
                graph_note = "失败(无有效结果)"
            else:
                graph_hit, graph_list = _coverage(graph_answer, concepts)
                graph_total += graph_hit
                graph_concept_total += len(concepts)
                graph_note = "覆盖 %d/%d" % (graph_hit, len(concepts))

        print("%s concepts=%d | Native %d/%d | GraphRAG %s | %s"
              % (item["id"], len(concepts), native_hit, len(concepts),
                 graph_note, item["question"]))
        if args.show_answers:
            print("  [Native] %s" % " ".join(native_answer.split())[:400])
            if runner is not None and graph_note != "失败(无有效结果)":
                print("  [GraphRAG] %s" % " ".join(graph_answer.split())[:400])

    print("=" * 78)
    print("Native   平均概念覆盖: %.2f%% (%d/%d)"
          % (native_total / float(concept_total) * 100.0, native_total, concept_total))
    if runner is not None:
        if graph_failures:
            print("GraphRAG 失败 %d 条: %s" % (len(graph_failures), ", ".join(graph_failures)))
        evaluated = len(items) - len(graph_failures)
        if evaluated and graph_concept_total:
            print("GraphRAG 平均概念覆盖: %.2f%% (%d/%d, 仅统计成功条目)"
                  % (graph_total / float(graph_concept_total) * 100.0,
                     graph_total, graph_concept_total))
        else:
            print("GraphRAG 无成功结果, 无法统计覆盖率")
    return 0


if __name__ == "__main__":
    sys.exit(main())
