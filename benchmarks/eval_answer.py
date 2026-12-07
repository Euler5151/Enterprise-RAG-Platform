# -*- coding: utf-8 -*-
"""
端到端答案质量评估: 答案命中率 / 页码引用准确率 / 拒答率 / 平均延迟

用法:
    python benchmarks/eval_answer.py
    python benchmarks/eval_answer.py --max-questions 5
    python benchmarks/eval_answer.py --show-answers

说明:
    评估跑完整问答链路 (MultiQuery -> Hybrid -> Rerank -> LLM 生成), 与
    eval_retrieval.py 的纯检索指标互补: 检索评估只看能否召回证据, 这里看
    最终回答是否包含期望事实、是否标对页码、以及知识库外问题是否拒答。

    可答题标注 (默认 qa_eval.jsonl) 每行:
        {"id": "q01", "question": "...", "keywords": ["..."],
         "semantic_keyword_groups": [["..."]], "expected_pages": [5],
         "expected_source": "某文档名片段"}
    - 答案命中: 回答中出现全部严格关键词, 或命中任一语义等价组
    - 页码引用: 用正则解析回答中的「第 N 页 / 第 N-M 页」, 与期望页求交集;
      多文档语料下还要求回答提到 expected_source, 避免不同文档同页串号
    - 延迟: 单题 ask() 墙钟时间 (含检索与生成)

    不可答标注 (默认 unanswerable_eval.jsonl) 每行:
        {"id": "u01", "question": "..."}
    - 拒答率: 回答中出现任一拒答用语 (如「知识库不足以回答」) 即算拒答
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "src"))


# 拒答用语: 覆盖 prompt 要求的标准说法与常见同义表达
REFUSAL_MARKERS = [
    "知识库不足以回答",
    "知识库不足",
    "无法从知识库",
    "知识库中未",
    "知识库未",
    "未找到相关",
    "无法回答",
    "没有相关信息",
    "资料不足",
    "未提及",
    "无从得知",
]

# 页码区间分隔符覆盖半角连字符、en/em dash、波浪号与「至」
PAGE_PATTERN = re.compile(r"第\s*(\d+)\s*(?:[-–—~～至]\s*(\d+))?\s*页")
# 日期归一化: 2025-05-09 / 2025/5/9 / 2025年5月9日 统一为 20250509
DATE_PATTERN = re.compile(r"(\d{4})[-/年](\d{1,2})[-/月](\d{1,2})日?")


def _normalize(text: str) -> str:
    """去掉空白与 Markdown 强调符号, 并把日期统一成 YYYYMMDD,
    避免断行、加粗、日期格式差异影响关键子串匹配"""
    compact = "".join(str(text).replace("*", "").replace("`", "").split())

    def _date_repl(match):
        return "%s%02d%02d" % (match.group(1), int(match.group(2)), int(match.group(3)))

    return DATE_PATTERN.sub(_date_repl, compact)


def _matched_keywords(content: str, keywords) -> list:
    text = _normalize(content)
    return [kw for kw in keywords if _normalize(kw) in text]


def _answer_hit(answer: str, item: dict) -> bool:
    """答案命中: 语义组优先, 否则要求全部严格关键词出现"""
    groups = item.get("semantic_keyword_groups")
    text = _normalize(answer)
    if groups:
        return any(all(_normalize(keyword) in text for keyword in group) for group in groups)
    keywords = item.get("keywords", [])
    return bool(keywords) and all(_normalize(kw) in text for kw in keywords)


def _cited_pages(answer: str) -> set:
    """解析回答中的页码引用, 支持「第 5 页」与「第 5-6 页」"""
    pages = set()
    for match in PAGE_PATTERN.finditer(str(answer)):
        start = int(match.group(1))
        end = int(match.group(2)) if match.group(2) else start
        if end < start:
            start, end = end, start
        pages.update(range(start, end + 1))
    return pages


def _source_mentioned(answer: str, item: dict) -> bool:
    """多文档场景: 回答需要提到期望来源, 页码命中才有意义"""
    expected_source = item.get("expected_source")
    if not expected_source:
        return True
    return expected_source in str(answer)


def _is_refusal(answer: str) -> bool:
    text = str(answer or "")
    return any(marker in text for marker in REFUSAL_MARKERS)


def _load_qa(path: str) -> list:
    items = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    bench_dir = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(description="Enterprise-RAG 端到端答案质量评估")
    parser.add_argument("--qa", default=os.path.join(bench_dir, "qa_eval.jsonl"),
                        help="可答题标注文件 (jsonl)")
    parser.add_argument("--unanswerable", default=os.path.join(bench_dir, "unanswerable_eval.jsonl"),
                        help="不可答题标注文件 (jsonl)")
    parser.add_argument("--max-questions", type=int, default=None, help="可答题最多评估前 N 条")
    parser.add_argument("--show-answers", action="store_true", help="打印每题回答片段")
    args = parser.parse_args()

    from main import _get_llm_completion, _load_config
    from pipeline import EnterprisePipeline

    cfg = _load_config()
    qa_items = _load_qa(args.qa)
    if args.max_questions:
        qa_items = qa_items[:args.max_questions]
    unanswerable_items = _load_qa(args.unanswerable) if args.unanswerable else []
    if not qa_items and not unanswerable_items:
        print("标注文件为空")
        return 1

    pipe = EnterprisePipeline(cfg)
    if not pipe.load_index():
        print("错误: 索引未构建, 先运行 python main.py build")
        return 1
    llm_completion = _get_llm_completion(cfg["llm"]["model"])

    answer_hits = 0
    answer_failures = []
    citation_hits = 0
    citation_missing = []
    page_total = 0
    latencies = []

    print("=" * 78)
    print("评估配置: 可答题=%d, 不可答题=%d" % (len(qa_items), len(unanswerable_items)))
    print("=" * 78)

    for item in qa_items:
        start = time.perf_counter()
        answer = pipe.ask(item["question"], llm_completion)
        elapsed = time.perf_counter() - start
        latencies.append(elapsed)

        hit = _answer_hit(answer, item)
        answer_hits += 1 if hit else 0
        if not hit:
            answer_failures.append(item["id"])

        expected_pages = set(item.get("expected_pages", []))
        cited = _cited_pages(answer)
        source_ok = _source_mentioned(answer, item)
        page_note = "cite=-"
        if expected_pages:
            page_total += 1
            hit_pages = cited & expected_pages
            if hit_pages and source_ok:
                citation_hits += 1
                page_note = "cite=%s" % ",".join(str(p) for p in sorted(hit_pages))
            else:
                citation_missing.append(item["id"])
                if hit_pages:
                    page_note = "cite=%s(source_miss)" % ",".join(str(p) for p in sorted(hit_pages))
                else:
                    page_note = "cite=%s(miss)" % (",".join(str(p) for p in sorted(cited)) or "-")

        print("%s %s %s %.2fs | %s"
              % (item["id"], "OK" if hit else "MISS",
                 page_note, elapsed, item["question"]))
        if args.show_answers:
            print("  [Answer] %s" % " ".join(str(answer).split())[:400])

    refusal_hits = 0
    refusal_failures = []
    for item in unanswerable_items:
        start = time.perf_counter()
        answer = pipe.ask(item["question"], llm_completion)
        elapsed = time.perf_counter() - start
        latencies.append(elapsed)

        refused = _is_refusal(answer)
        refusal_hits += 1 if refused else 0
        if not refused:
            refusal_failures.append(item["id"])

        print("%s %s refuse=%s %.2fs | %s"
              % (item["id"], "OK" if refused else "MISS",
                 "OK" if refused else "MISS", elapsed, item["question"]))
        if args.show_answers:
            print("  [Answer] %s" % " ".join(str(answer).split())[:400])

    print("=" * 78)
    if qa_items:
        print("答案命中率: %.2f%% (%d/%d)"
              % (answer_hits / len(qa_items) * 100.0, answer_hits, len(qa_items)))
        if answer_failures:
            print("答案未命中: %s" % ", ".join(answer_failures))
    if page_total:
        print("页码引用命中率: %.2f%% (%d/%d)"
              % (citation_hits / page_total * 100.0, citation_hits, page_total))
        if citation_missing:
            print("页码未命中: %s" % ", ".join(citation_missing))
    if unanswerable_items:
        print("拒答率: %.2f%% (%d/%d)"
              % (refusal_hits / len(unanswerable_items) * 100.0,
                 refusal_hits, len(unanswerable_items)))
        if refusal_failures:
            print("未拒答: %s" % ", ".join(refusal_failures))
    if latencies:
        print("平均延迟: %.2fs (最大 %.2fs, 共 %d 题)"
              % (sum(latencies) / len(latencies), max(latencies), len(latencies)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
