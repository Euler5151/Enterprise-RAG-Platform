# -*- coding: utf-8 -*-
"""
检索质量评估: Hit@k / MRR / 关键词召回 / 页码命中

用法:
    python benchmarks/eval_retrieval.py
    python benchmarks/eval_retrieval.py --top-k 3
    python benchmarks/eval_retrieval.py --no-multi-query
    python benchmarks/eval_retrieval.py --no-rerank

说明:
    评估只跑检索链路 (MultiQuery -> Hybrid -> Rerank), 不调用 LLM 生成回答,
    因此结果反映「能否把正确证据召回」, 与生成质量分开衡量。
    口径与 LocalRAG-Pro/benchmarks/eval_retrieval.py 保持一致，便于横向对比。

    标注文件每行:
        {"id": "q01", "question": "...", "keywords": ["..."], "expected_pages": [5]}
    keywords 用于判定命中: 召回文档中只要出现全部/部分关键词即算命中,
    同时统计关键词召回比例; expected_pages 用于页码命中（允许跨页区间）。
"""
from __future__ import annotations

import argparse
import json
import os
import sys


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "src"))


def _normalize(text: str) -> str:
    """去掉所有空白, 避免 PDF 断行与空格影响关键词匹配"""
    return "".join(str(text).split())


def _matched_keywords(content: str, keywords) -> list:
    text = _normalize(content)
    return [kw for kw in keywords if _normalize(kw) in text]


def _page_in_range(doc: dict, expected_pages: set) -> bool:
    """页码命中: 允许 chunk 跨页, 只要期望页落在 page_start..page_end 区间内"""
    start = doc.get("page_start", doc.get("page", -1))
    end = doc.get("page_end", doc.get("page", -1))
    if start <= 0 or end <= 0:
        return False
    return any(start <= page <= end for page in expected_pages)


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

    parser = argparse.ArgumentParser(description="Enterprise-RAG 检索质量评估")
    parser.add_argument(
        "--qa",
        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "qa_eval.jsonl"),
        help="标注问题文件 (jsonl)",
    )
    parser.add_argument("--top-k", type=int, default=None, help="评估截断, 默认取配置 final_k")
    parser.add_argument("--no-multi-query", action="store_true", help="关闭 MultiQuery")
    parser.add_argument("--no-rerank", action="store_true", help="关闭 Reranker 精排")
    args = parser.parse_args()

    from main import _load_config
    from pipeline import EnterprisePipeline

    cfg = _load_config()
    if args.no_rerank:
        cfg["reranker"]["enabled"] = False

    items = _load_qa(args.qa)
    if not items:
        print(f"标注文件为空: {args.qa}")
        return 1

    pipe = EnterprisePipeline(cfg)
    if not pipe.load_index():
        print("错误: 索引未构建, 先运行 python main.py build")
        return 1

    ret_cfg = cfg["retriever"]
    top_k = args.top_k or ret_cfg.get("final_k", 5)
    cutoffs = sorted(set([1, 3, top_k]))
    use_multi_query = bool(ret_cfg.get("multi_query_enabled", True)) and not args.no_multi_query
    use_rerank = not args.no_rerank

    hit_counts = {cutoff: 0 for cutoff in cutoffs}
    page_hit_counts = {cutoff: 0 for cutoff in cutoffs}
    page_total = 0
    mrr_sum = 0.0
    recall_sum = 0.0
    failures = []

    print("评估配置: top_k=%d, multi_query=%s, rerank=%s, 问题数=%d"
          % (top_k, use_multi_query, use_rerank, len(items)))
    print("=" * 78)

    for item in items:
        docs = pipe.search(
            item["question"],
            use_multi_query=use_multi_query,
            use_rerank=use_rerank,
        )

        keywords = item.get("keywords", [])
        expected_pages = set(item.get("expected_pages", []))

        first_rank = None
        for rank, doc in enumerate(docs, 1):
            if _matched_keywords(doc.get("content", ""), keywords):
                first_rank = rank
                break

        if first_rank:
            mrr_sum += 1.0 / first_rank

        recall = 0.0
        if expected_pages:
            page_total += 1
        for cutoff in cutoffs:
            subset = docs[:cutoff]
            found = set()
            for doc in subset:
                found.update(_matched_keywords(doc.get("content", ""), keywords))
            if found:
                hit_counts[cutoff] += 1
            if expected_pages and any(_page_in_range(doc, expected_pages) for doc in subset):
                page_hit_counts[cutoff] += 1
            recall = len(found) / len(keywords) if keywords else 0.0
        recall_sum += recall

        flag = "OK" if first_rank and first_rank <= top_k else "MISS"
        print("%s %s rank=%s kw_recall@%d=%.2f | %s"
              % (item["id"], flag, first_rank or "-", top_k, recall, item["question"]))
        if flag == "MISS":
            failures.append(item["id"])

    total = len(items)
    print("=" * 78)
    for cutoff in cutoffs:
        print("Hit@%d: %.2f%% (%d/%d)"
              % (cutoff, hit_counts[cutoff] / total * 100.0, hit_counts[cutoff], total))
    print("MRR@%d: %.4f" % (top_k, mrr_sum / total))
    print("关键词召回@%d: %.2f%%" % (top_k, recall_sum / total * 100.0))
    if page_total:
        print("页码命中@%d (允许跨页区间): %.2f%% (%d 条带页码标注)"
              % (top_k, page_hit_counts[top_k] / page_total * 100.0, page_total))
    else:
        print("页码命中@%d: 不适用 (标注无页码)" % top_k)
    print("未命中: %s" % (", ".join(failures) if failures else "无"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
