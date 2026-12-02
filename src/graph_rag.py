# -*- coding: utf-8 -*-
"""
GraphRAG 全局归纳补漏 — 封装微软官方 GraphRAG 的调用

设计原则: 微软 GraphRAG 是独立的 venv + 独立的 Python 环境, 不混入主项目依赖.
本模块只薄封装: 调 run_graphrag.py (已复制到 graphrag/ 目录), 把其产出的
COMMUNITY_REPORT + GLOBAL_SEARCH 结果作为"全局归纳上下文"给 Agent / Pipeline 使用.

注意: run_graphrag.py 的实现参考 4章/CASE-高效召回/run_graphrag.py,
核心流程是: build_index → extract_key_phrases → extract_entities → build_graph → global_search
"""
from __future__ import annotations
import os
import json
import subprocess
from typing import Optional


class GraphRAGRunner:
    """微软 GraphRAG 调用封装"""

    def __init__(self, root_dir: str = "graphrag/graphrag_demo", method: str = "global"):
        self.root_dir = os.path.abspath(root_dir)
        self.method = method  # basic / local / global / drift

        # 检查目录结构
        settings_path = os.path.join(self.root_dir, "settings.yaml")
        if not os.path.exists(settings_path):
            print(f"[GraphRAG] settings.yaml 不存在: {settings_path}")

    def _run_subprocess(self, cmd: list, cwd: str = None) -> tuple[int, str]:
        """执行外部命令, 返回 (returncode, combined_output)"""
        try:
            proc = subprocess.run(
                cmd, cwd=cwd, capture_output=True, text=True, timeout=600,
            )
            return proc.returncode, proc.stdout + proc.stderr
        except subprocess.TimeoutExpired:
            return -1, "命令执行超时 (600s)"
        except FileNotFoundError as e:
            return -2, f"命令不存在: {e}"

    # -------------------- 索引构建 --------------------

    def build_index(self) -> bool:
        """
        构建 GraphRAG 索引 (实体抽取 + 图谱构建)

        预期输入目录: self.root_dir/input/ 下的 txt/md 文件
        预期输出: self.root_dir/output/ + self.root_dir/cache/
        """
        # 微软官方 graphrag index 命令
        graphrag_cli = ["graphrag", "index", "--root", self.root_dir]
        rc, out = self._run_subprocess(graphrag_cli)

        if rc != 0:
            print(f"[GraphRAG] graphrag index 失败 (rc={rc})")
            print(f"  输出: {out[:500]}")
            # 降级: 用 python -m graphrag.index
            graphrag_mod = ["python", "-m", "graphrag.index", "--root", self.root_dir]
            rc2, out2 = self._run_subprocess(graphrag_mod)
            if rc2 != 0:
                print(f"[GraphRAG] python -m graphrag.index 也失败, 跳过")
                print(f"  输出: {out2[:500]}")
                return False

        print(f"[GraphRAG] 索引构建完成: {self.root_dir}")
        return True

    # -------------------- 全局检索 --------------------

    def search_global(self, query: str) -> str:
        """
        GraphRAG Global Search — 适合需要全局归纳的问题
        e.g. "公司整体战略方向", "行业竞争格局", "政策演变趋势"

        返回: 全局归纳文本 (作为 Agent / Pipeline 的附加上下文)
        """
        # graphrag 3.x: query 改为位置参数, 不再是 --query
        graphrag_cli = ["graphrag", "query", "--root", self.root_dir, "--method", "global", query]
        rc, out = self._run_subprocess(graphrag_cli)

        if rc != 0:
            return ""

        answer = self._extract_final_answer(out)
        return answer

    # -------------------- Local Search --------------------

    def search_local(self, query: str) -> str:
        """GraphRAG Local Search — 基于实体邻域的检索"""
        graphrag_cli = ["graphrag", "query", "--root", self.root_dir, "--method", "local", query]
        rc, out = self._run_subprocess(graphrag_cli)
        if rc != 0:
            return ""
        return self._extract_final_answer(out)

    # -------------------- 工具 --------------------

    @staticmethod
    def _extract_final_answer(output: str) -> str:
        """从 graphrag CLI 输出中提取 Final Answer 部分"""
        if "Final Answer:" in output:
            parts = output.split("Final Answer:")
            return parts[-1].strip()[:2000]
        # 如果没有 Final Answer 标记, 直接返回最后 2000 字符
        return output[-2000:] if len(output) > 2000 else output.strip()


def graphrag_global_supplement(query: str, graphrag_runner: Optional[GraphRAGRunner]) -> str:
    """
    便捷函数: 尝试 GraphRAG global search, 失败则返回空串

    用法:
        gr = GraphRAGRunner(root_dir="graphrag/graphrag_demo")
        supplement = graphrag_global_supplement("公司整体战略方向", gr)
        agent.query("...", context_hint=supplement)
    """
    if graphrag_runner is None:
        return ""
    try:
        result = graphrag_runner.search_global(query)
        if result and len(result) > 10:
            print(f"[GraphRAG] 全局归纳补充 ({len(result)} 字符)")
            return result
    except Exception as e:
        print(f"[GraphRAG] Global Search 异常: {e}")
    return ""
