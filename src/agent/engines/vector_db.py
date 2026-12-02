# -*- coding: utf-8 -*-
"""
FAISS 向量检索引擎 — 适配 Agent 多引擎接口

核心逻辑复用项目一的 retriever.py (HybridRetriever + LocalReranker),
这里只薄封装: load_index() / search() / get_tools()

来源: Agentic Search Qwen/engines/vector_db.py, 改为对接 Enterprise-RAG-Platform/data/vectors
"""
from __future__ import annotations
import os
import json
import numpy as np
import faiss
from typing import List, Dict, Any


class VectorEngine:
    """
    向量检索引擎 (Agent 编排模式下使用, 不走完整 Hybrid+Rerank)

    注意: Agent 模式下返回的是纯 FAISS L2 最近邻, 不做 Hybrid 融合 (BM25 是独立引擎).
    如果需要完整 Pipeline, 用 pipeline.py 里的 RAG 主流程.
    """

    def __init__(self, vector_dir: str = None, embedding_func=None):
        self.vector_dir = vector_dir or os.environ.get("VECTOR_DIR", "data/vectors")
        self.embedding_func = embedding_func

        # 延迟加载, 避免初始化太重
        self._loaded = False
        self.faiss_index = None
        self.metadata: List[Dict[str, Any]] = []

    def load_index(self) -> bool:
        """从磁盘加载 FAISS 索引"""
        index_path = os.path.join(self.vector_dir, "index.faiss")
        meta_path = os.path.join(self.vector_dir, "chunk_records.pkl")

        if not os.path.exists(index_path):
            return False

        import pickle
        self.faiss_index = faiss.read_index(index_path)
        with open(meta_path, "rb") as f:
            self.metadata = pickle.load(f)

        self._loaded = True
        print(f"[VectorEngine] 加载完成, {self.faiss_index.ntotal} 条")
        return True

    def search(self, query: str, k: int = 5) -> str:
        """向量检索, 返回 content 拼接"""
        if not self._loaded:
            if not self.load_index():
                return "向量索引未构建"

        if self.embedding_func is None:
            return "embedding_func 未配置"

        vec = np.array([self.embedding_func(query)]).astype('float32')
        k = min(k, self.faiss_index.ntotal)
        distances, indices = self.faiss_index.search(vec, k)

        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx < len(self.metadata):
                rec = self.metadata[idx]
                content = rec.get("content", "")
                page = rec.get("page", -1)
                source = rec.get("source", "?")
                results.append(f"[{source} p{page}]\n{content}")

        return "\n\n---\n\n".join(results) if results else "未找到相关内容"

    def get_tools(self) -> list:
        """注册到 Agent 的工具函数定义"""
        return [{
            "type": "function",
            "function": {
                "name": "vector_search",
                "description": "在企业知识库里做语义相似度检索, 适合问概念/定义/政策类问题",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "自然语言查询"},
                        "k": {"type": "integer", "description": "返回条数, 默认5"},
                    },
                    "required": ["query"],
                },
            },
        }]


class KeywordEngine:
    """
    BM25 关键词检索引擎 — 精确关键词匹配

    和 VectorEngine 互补: Vector 找语义相似, Keyword 找精确关键词 (投诉/扣分/考核 这些)
    """

    def __init__(self, vector_dir: str = None):
        import jieba
        from rank_bm25 import BM25Okapi
        self.vector_dir = vector_dir or os.environ.get("VECTOR_DIR", "data/vectors")
        self._bm25 = None
        self._chunks: List[str] = []
        self._meta: List[Dict[str, Any]] = []
        self._jieba = jieba
        self._BM25Okapi = BM25Okapi
        self._loaded = False

    def load_index(self) -> bool:
        import pickle
        chunks_path = os.path.join(self.vector_dir, "chunk_contents.pkl")
        meta_path = os.path.join(self.vector_dir, "chunk_records.pkl")

        if not os.path.exists(chunks_path):
            # 没有就从 chunk_records 里取
            alt_path = os.path.join(self.vector_dir, "chunk_records.pkl")
            if not os.path.exists(alt_path):
                return False

        with open(meta_path, "rb") as f:
            self._meta = pickle.load(f)
        # 优先用 chunk_contents.pkl, 没有就从 chunk_records 提取
        if os.path.exists(chunks_path):
            with open(chunks_path, "rb") as f:
                self._chunks = pickle.load(f)
        else:
            self._chunks = [r["content"] for r in self._meta]

        tokenized = [list(self._jieba.cut(c)) for c in self._chunks]
        self._bm25 = self._BM25Okapi(tokenized)
        self._loaded = True
        print(f"[KeywordEngine] BM25 加载完成, {len(self._chunks)} chunks")
        return True

    def search(self, query: str, k: int = 5) -> str:
        if not self._loaded:
            if not self.load_index():
                return "索引未构建"
        tokens = list(self._jieba.cut(query))
        scores = self._bm25.get_scores(tokens)
        top = np.argsort(scores)[::-1][:k]

        results = []
        for i in top:
            if scores[i] > 0 and i < len(self._meta):
                rec = self._meta[i]
                results.append(f"[{rec.get('source','?')} p{rec.get('page',-1)} score={scores[i]:.2f}]\n{rec['content']}")

        return "\n\n---\n\n".join(results) if results else "未命中文档"

    def get_tools(self) -> list:
        return [{
            "type": "function",
            "function": {
                "name": "keyword_search",
                "description": "用精确关键词在知识库中检索, 适合包含 投诉/扣分/考核/申报 等关键词的问题",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "keyword": {"type": "string", "description": "关键词或短语"},
                        "k": {"type": "integer", "description": "返回条数"},
                    },
                    "required": ["keyword"],
                },
            },
        }]
