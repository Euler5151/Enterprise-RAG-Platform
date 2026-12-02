# -*- coding: utf-8 -*-
"""
Enterprise-RAG-Platform 主入口

四个模式:
    python main.py build             -- PDF → Hybrid+Rerank 索引
    python main.py query "问题"         -- RAG 问答
    python main.py agent "问题"         -- Agent 多引擎编排 (FAISS + BM25 + SQLite)
    python main.py graphrag-build      -- GraphRAG 实体抽取 + 图谱构建
    python main.py graphrag-query "问题" -- GraphRAG Global Search

使用示例:
    python main.py build
    python main.py query "客户经理被投诉扣多少分"
    python main.py agent "本月订单总金额多少"
    python main.py graphrag-build
    python main.py graphrag-query "公司整体战略方向"
"""
from __future__ import annotations
import os
import sys
import argparse

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning, module="dashscope")


def _load_config():
    import yaml
    cfg_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.yaml")
    with open(cfg_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _get_llm_completion(model: str = "qwen-plus"):
    """DashScope 文本生成调用"""
    import dashscope
    from http import HTTPStatus
    dashscope.api_key = os.getenv("DASHSCOPE_API_KEY")

    def completion(prompt: str) -> str:
        resp = dashscope.Generation.call(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            result_format='message', temperature=0,
        )
        if resp.status_code != HTTPStatus.OK:
            raise RuntimeError(f"LLM 调用失败: {resp.message}")
        return resp.output.choices[0].message.content

    return completion


# ============================================================
# build
# ============================================================

def cmd_build(args, cfg):
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
    from pipeline import EnterprisePipeline

    pipe = EnterprisePipeline(cfg)
    use_mineru = getattr(args, "mineru", False)
    pipe.build_index(use_mineru=use_mineru)


# ============================================================
# query
# ============================================================

def cmd_query(query_text: str, cfg, use_graphrag: bool = False):
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
    from pipeline import EnterprisePipeline
    from graph_rag import GraphRAGRunner, graphrag_global_supplement

    pipe = EnterprisePipeline(cfg)
    if not pipe.load_index():
        print("错误: 索引未构建, 先运行 python main.py build")
        return

    llm_completion = _get_llm_completion(cfg["llm"]["model"])

    # GraphRAG 全局归纳补充: 默认关闭
    # 显式 --graphrag 优先于配置开关; 配置里的 auto_supplement 仍受 enabled 控制
    supplement = ""
    graphrag_enabled = cfg["graphrag"].get("enabled", True)
    auto_supplement = cfg["graphrag"].get("auto_supplement", False)
    if use_graphrag or (graphrag_enabled and auto_supplement):
        try:
            gr = GraphRAGRunner(
                root_dir=cfg["graphrag"]["root_dir"],
                method=cfg["graphrag"].get("default_method", "global"),
            )
            supplement = graphrag_global_supplement(query_text, gr)
        except Exception as e:
            print(f"[GraphRAG] 跳过: {e}")

    answer = pipe.ask(query_text, llm_completion, graphrag_supplement=supplement)

    print(f"\n{'='*60}")
    print("【最终回答】")
    print(answer)
    if supplement:
        print(f"\n【GraphRAG 全局归纳】已补充 {len(supplement)} 字符")
    elif use_graphrag:
        print("\n【GraphRAG 全局归纳】未生效: 请求失败或无有效结果, 本次仅使用 Native RAG")
    print(f"{'='*60}")


# ============================================================
# agent
# ============================================================

def cmd_agent(query_text: str, cfg):
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
    from agent.llm import LLMClient
    from agent.agent import Agent
    from agent.logger import Logger
    from agent.engines.vector_db import VectorEngine, KeywordEngine
    from agent.engines.database import DatabaseEngine

    # 加载三个引擎
    vector_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), cfg["paths"]["vector_dir"])

    # Vector: 给它 embedding func
    from pipeline import EnterprisePipeline
    pipe = EnterprisePipeline(cfg)
    if not pipe.load_index():
        print("错误: RAG 索引未构建, 先运行 python main.py build")
        return

    vector_eng = VectorEngine(vector_dir=vector_dir, embedding_func=pipe.emb_provider.encode)
    vector_eng.load_index()

    keyword_eng = KeywordEngine(vector_dir=vector_dir)
    keyword_eng.load_index()

    db_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), cfg["paths"]["sqlite_dir"])
    db_eng = DatabaseEngine(
        db_path=os.path.join(db_dir, "enterprise.db"),
        seed_demo_data=cfg["agent"].get("seed_demo_data", True),
    )

    # 注意: DatabaseEngine 要注册成 sql_query 工具
    import json as _json

    # 给 db_eng 加一个 get_tools 方法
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

    # 构建 Agent
    llm = LLMClient(model=cfg["llm"]["model"])
    engines = {
        "vector_search": vector_eng,
        "keyword_search": keyword_eng,
        "sql_query": db_eng,
    }
    agent = Agent(
        llm=llm,
        logger=Logger(),
        max_rounds=cfg["agent"].get("max_search_rounds", 5),
        engines=engines,
    )

    # 执行
    try:
        return agent.query(query_text)
    except RuntimeError as e:
        print(f"Agent 执行失败: {e}")
        return None
    finally:
        db_eng.close()


# ============================================================
# graphrag
# ============================================================

def cmd_graphrag_build(cfg):
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
    from graph_rag import GraphRAGRunner

    gr = GraphRAGRunner(root_dir=cfg["graphrag"]["root_dir"])
    gr.build_index()


def cmd_graphrag_query(query_text: str, cfg):
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
    from graph_rag import GraphRAGRunner

    gr = GraphRAGRunner(root_dir=cfg["graphrag"]["root_dir"])
    answer = gr.search_global(query_text)
    print(f"\n{'='*60}")
    print(f"【GraphRAG Global Search】{query_text}")
    print(f"{'='*60}")
    print(answer or "(GraphRAG 未返回结果, 可能需要先 run graphrag-build)")


# ============================================================
# CLI
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="Enterprise-RAG-Platform 企业级智能问答")
    sub = parser.add_subparsers(dest="command", required=True)

    # build
    p_build = sub.add_parser("build", help="构建 RAG 索引")
    p_build.add_argument("--mineru", action="store_true", help="使用 MinerU 解析长 PDF")

    # query
    p_query = sub.add_parser("query", help="RAG 问答")
    p_query.add_argument("question", nargs="?")
    p_query.add_argument("--graphrag", action="store_true", help="额外调用 GraphRAG 全局归纳")

    # agent
    p_agent = sub.add_parser("agent", help="Agent 多引擎问答")
    p_agent.add_argument("question", nargs="?")

    # graphrag
    p_grb = sub.add_parser("graphrag-build", help="GraphRAG 实体抽取 + 图谱构建")
    p_grq = sub.add_parser("graphrag-query", help="GraphRAG Global Search")
    p_grq.add_argument("question", nargs="?")

    args = parser.parse_args()
    cfg = _load_config()

    if args.command == "build":
        cmd_build(args, cfg)

    elif args.command == "query":
        if not args.question:
            print("需要问题: python main.py query 'xxx'")
            sys.exit(1)
        cmd_query(args.question, cfg, use_graphrag=args.graphrag)

    elif args.command == "agent":
        if not args.question:
            print("需要问题: python main.py agent 'xxx'")
            sys.exit(1)
        cmd_agent(args.question, cfg)

    elif args.command == "graphrag-build":
        cmd_graphrag_build(cfg)

    elif args.command == "graphrag-query":
        if not args.question:
            print("需要问题")
            sys.exit(1)
        cmd_graphrag_query(args.question, cfg)


if __name__ == "__main__":
    main()
