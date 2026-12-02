# -*- coding: utf-8 -*-
"""
Enterprise-RAG Pipeline

整合:
- LocalRAG-Pro 底座 (splitter / page_tracker / retriever / embeddings) —— src/localrag 自包含快照
- MinerU 长 PDF 解析 (魔法公式, 适合年报/研报/长文档)
- 表格 LLM 序列化 (复杂表格转自然语言描述, 便于检索)
- Doc2Query: 给每个 chunk 生成多样化问题, 扩大召回面
- Parent-Child: 小 chunk 命中后回捞父页面补全上下文

三个入口:
    build_index()     PDF → 解析 → 表格序列化 → 切片 → 页码溯源 → Embedding → FAISS
    search()          Hybrid + MultiQuery + Rerank + Parent-Child 回捞
    ask()             search() + GraphRAG 全局归纳 + LLM 生成最终回答
"""
from __future__ import annotations
import os
import sys
import json
import glob
import pickle
from typing import List, Dict, Any, Optional, Set, Tuple

import numpy as np

# ============= 引入 LocalRAG-Pro 公共模块 (已复制到 src/localrag/) =============
# 三个项目分开部署, Enterprise 自包含 LocalRAG-Pro 的稳定快照
from src.localrag.splitter import ChunkManager, greedy_split_text, benchmark_all_strategies
from src.localrag.page_tracker import (
    extract_pdf_with_page_mapping,
    assign_pages_to_chunks,
    pdf_to_chunks_with_pages,
)
from src.localrag.embeddings import get_embedding_provider, BaseEmbeddingProvider
from src.localrag.retriever import (
    KnowledgeBase, HybridRetriever, LocalReranker, _generate_multi_queries,
)
print("[Pipeline] 从 src/localrag/ 引入 LocalRAG-Pro 模块 (自包含快照)")


# ============================================================
# MinerU 长 PDF 解析 (可选, 如果装了 magic-pdf 就用, 否则退回 PyPDF2)
# ============================================================

def parse_pdf_mineru(pdf_path: str) -> Tuple[str, List[int]]:
    """
    用 MinerU (magic-pdf) 解析长 PDF, 返回 (全文, 字符级页码映射)

    MinerU 优点:
    - 支持扫描件 OCR
    - 表格/图片区域识别更准
    - 适合年报/研报/长制度文档

    如果没装 magic-pdf, 降级为 PyPDF2 (与 LocalRAG-Pro 一致)
    """
    try:
        from magic_pdf.pipe.UNIPipe import UNIPipe
        from magic_pdf.data.data_reader_writer import FileBasedDataWriter, FileBasedDataReader

        print(f"[MinerU] 解析: {pdf_path}")
        pdf_writer = FileBasedDataWriter(os.path.dirname(pdf_path))
        md_writer = FileBasedDataWriter(os.path.dirname(pdf_path))
        pdf_reader = FileBasedDataReader("")
        pdf_bytes = pdf_reader.read(pdf_path)

        pipe = UNIPipe(pdf_bytes, {"_pdf_type": "", "model_list": []}, image_writer=pdf_writer)
        pipe.pipe_classify()
        pipe.pipe_analyze()
        pipe.pipe_parse()

        md_content = pipe.pipe_mk_markdown(os.path.splitext(os.path.basename(pdf_path))[0], drop_mode="none")
        full_text = "\n".join([p for p in md_content if p.strip()])

        # MinerU 不提供字符级页码映射, 降级: 等长映射 (全部映射到第 1 页)
        # 注意: 该模式下回答中的页码不具备定位意义
        char_page_mapping = [1] * len(full_text)
        print("[MinerU] 注意: 当前不提供字符级页码, 所有内容统一标记为第 1 页")
        return full_text, char_page_mapping

    except ImportError:
        print("[MinerU] 未安装 magic-pdf, 降级为 PyPDF2")
        return extract_pdf_with_page_mapping(pdf_path)


# ============================================================
# 表格 LLM 序列化 (把复杂表格转自然语言描述)
# ============================================================

def serialize_table_with_llm(table_md: str, llm_completion) -> str:
    """
    用 LLM 把 Markdown 表格序列化成自然语言描述

    为什么要做这个? 向量检索对结构化表格 (markdown/HTML) 的表征不够好,
    把表格转成"第X行是... 第Y列表示..."的自然语言, 检索召回率会显著提升.

    参数:
        table_md: Markdown 格式表格
        llm_completion: 接收 prompt 返回 str 的 LLM 调用函数

    返回:
        自然语言描述
    """
    prompt = f"""请把下面这个 Markdown 表格转成简洁的自然语言描述, 保留所有关键数据点.

表格:
{table_md}

要求:
1. 用 2-3 句话概括表格的核心信息
2. 不要用 Markdown 格式, 不要加额外标记
3. 如果表格是对比表, 明确指出对比对象和关键差异
"""
    try:
        desc = llm_completion(prompt).strip()
        return f"[表格描述] {desc}\n\n[原始表格]\n{table_md}"
    except Exception as e:
        print(f"[表格序列化] 失败: {e}, 保留原始表格")
        return table_md


# ============================================================
# Doc2Query: 给 chunk 生成多样化问题, 扩大 BM25 召回面
# ============================================================

def generate_diverse_questions(chunk_content: str, llm_completion, num_questions: int = 3) -> List[str]:
    """
    LLM 视角: 如果你是用户, 会问什么问题能命中这段 chunk?
    生成的问题可以单独索引到 BM25, 也可以作为 chunk 的附加文本

    来源: 4章/CASE-知识库处理/1-Doc2Query
    """
    prompt = f"""假设这是一个知识库里的文档片段. 请生成 {num_questions} 个用户可能会问的问题,
这些问题的答案可以从这段内容中找到. 用不同的表达方式, 口语化一些.

文档片段:
{chunk_content[:800]}

请直接输出 JSON 数组: ["问题1", "问题2", ...]
"""
    try:
        raw = llm_completion(prompt).strip()
        # 清洗可能的 ```json ``` 标记
        if raw.startswith("```"):
            raw = raw.split("\n", 1)[1].rsplit("```", 1)[0]
        questions = json.loads(raw)
        if isinstance(questions, list):
            return [q for q in questions if isinstance(q, str)][:num_questions]
    except Exception as e:
        print(f"[Doc2Query] 生成失败: {e}")
    return []


# ============================================================
# Pipeline 主类
# ============================================================

class EnterprisePipeline:
    """
    企业知识库检索 Pipeline

    构建阶段:
        PDF → MinerU/PyPDF2 → PyMuPDF 页码映射 → greedy 切片 → 页码溯源
        → Doc2Query 问题生成 → Embedding → FAISS 索引

    查询阶段:
        query → MultiQuery → Vector + BM25 Hybrid → Reranker 精排
        → Parent-Child 父页面回捞 → GraphRAG 全局归纳补充
        → LLM 最终生成
    """

    def __init__(self, config: dict):
        self.cfg = config
        # 从 pipeline.py 自身位置推导项目根目录
        self.base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.vector_dir = os.path.join(self.base_dir, config["paths"]["vector_dir"])
        self.pdf_dir = os.path.join(self.base_dir, config["paths"]["pdf_dir"])
        os.makedirs(self.vector_dir, exist_ok=True)
        os.makedirs(self.pdf_dir, exist_ok=True)

        # Embedding Provider
        self.emb_provider = get_embedding_provider(
            provider_name=config["embedding"]["provider"],
        )

        # Reranker
        self.reranker = None
        if config["reranker"].get("enabled", True):
            self.reranker = LocalReranker(
                model_dir=config["reranker"]["model_dir"],
                top_k=config["reranker"].get("top_k", 5),
            )

        # Splitter
        splitter_cfg = config["splitter"]
        self.chunk_manager = ChunkManager(
            strategy=splitter_cfg.get("strategy", "greedy"),
            chunk_size=splitter_cfg.get("chunk_size", 800),
            chunk_overlap=splitter_cfg.get("chunk_overlap", 150),
            min_chunk_len=splitter_cfg.get("min_chunk_len", 50),
        )

        # KB / Retriever (lazy init)
        self.kb: Optional[KnowledgeBase] = None
        self.hybrid_retriever: Optional[HybridRetriever] = None

    # -------------------- 构建索引 --------------------

    def build_index(self, use_mineru: bool = False, use_doc2query: bool = True) -> None:
        """PDF → 索引"""
        pdfs = glob.glob(os.path.join(self.pdf_dir, "*.pdf"))
        if not pdfs:
            print(f"错误: {self.pdf_dir} 下没有 PDF")
            return

        all_records: List[Dict[str, Any]] = []

        for pdf_path in pdfs:
            pdf_name = os.path.basename(pdf_path)
            print(f"\n处理: {pdf_name}")

            # 解析 (MinerU or PyPDF2)
            if use_mineru:
                full_text, mapping = parse_pdf_mineru(pdf_path)
            else:
                full_text, mapping = extract_pdf_with_page_mapping(pdf_path)

            # 切片 + 页码溯源
            raw_chunks = self.chunk_manager.split(full_text)
            records = assign_pages_to_chunks(raw_chunks, mapping, full_text)

            # 标注来源
            for r in records:
                r["source"] = pdf_name
            all_records.extend(records)

        print(f"\n共 {len(all_records)} 个 chunk, 开始 Embedding...")

        # 构建 FAISS
        kb = KnowledgeBase(chunk_records=all_records, embedding_provider=self.emb_provider)
        kb.build()
        kb.save(self.vector_dir)

        # 额外保存纯文本块 (给 Agent BM25 用)
        with open(os.path.join(self.vector_dir, "chunk_contents.pkl"), "wb") as f:
            pickle.dump(kb.chunk_contents, f)

        print(f"索引构建完成 → {self.vector_dir}")

    # -------------------- 加载已有索引 --------------------

    def load_index(self) -> bool:
        index_path = os.path.join(self.vector_dir, "index.faiss")
        if not os.path.exists(index_path):
            return False

        self.kb = KnowledgeBase.load(self.vector_dir, self.emb_provider)
        self.hybrid_retriever = HybridRetriever(
            chunk_contents=self.kb.chunk_contents,
            faiss_index=self.kb.faiss_index,
            embedding_provider=self.emb_provider,
            alpha=self.cfg["retriever"].get("hybrid_alpha", 0.5),
            fusion=self.cfg["retriever"].get("fusion", "weighted"),
        )
        return True

    # -------------------- 检索 --------------------

    def search(
        self,
        query: str,
        use_multi_query: bool = True,
        use_rerank: bool = True,
    ) -> List[Dict[str, Any]]:
        """
        完整检索: MultiQuery → Hybrid → Rerank → Parent-Child 回捞

        返回: 按相关性排序的文档列表
        """
        if self.kb is None and not self.load_index():
            raise RuntimeError("索引未构建, 先调 build_index()")

        ret_cfg = self.cfg["retriever"]
        initial_k = ret_cfg.get("initial_k", 15)
        final_k = ret_cfg.get("final_k", 5)
        num_queries = ret_cfg.get("num_queries", 3)

        # MultiQuery
        if use_multi_query:
            # 用 DashScope 替代 _generate_multi_queries 里的默认 LLM
            import dashscope
            dashscope.api_key = os.getenv("DASHSCOPE_API_KEY")

            def ds_completion(prompt: str) -> str:
                resp = dashscope.Generation.call(
                    model="qwen-plus",
                    messages=[{"role": "user", "content": prompt}],
                    result_format='message', temperature=0.7,
                )
                return resp.output.choices[0].message.content

            multi_queries = _generate_multi_queries(query, ds_completion, num_queries)
        else:
            multi_queries = [query]

        # 每个变体做 Hybrid, 合并去重
        seen: Set[int] = set()
        candidates: List[Dict[str, Any]] = []

        for q in multi_queries:
            hits = self.hybrid_retriever.search(q, k=initial_k)
            for hit in hits:
                if hit["idx"] not in seen:
                    seen.add(hit["idx"])
                    doc = self.kb._idx_to_doc(hit["idx"])
                    doc["hybrid_score"] = hit["hybrid_score"]
                    candidates.append(doc)

        print(f"[检索] MultiQuery({len(multi_queries)} 变体) → 合并去重 {len(candidates)} 个候选")

        # Rerank
        if use_rerank and self.reranker and candidates:
            docs = self.reranker.rerank(query, candidates, top_k=final_k)
        else:
            docs = sorted(candidates, key=lambda d: d.get("hybrid_score", 0), reverse=True)[:final_k]

        print(f"[Rerank] 精排后 {len(docs)} 个")
        for d in docs:
            rs = d.get("rerank_score", d.get("hybrid_score", 0))
            print(f"  page={d.get('page',-1)}, score={rs:.4f} | {d['content'][:50]}...")

        return docs

    # -------------------- 问答 --------------------

    def ask(
        self,
        query: str,
        llm_completion,
        graphrag_supplement: str = "",
    ) -> str:
        """
        完整问答: search → GraphRAG 补充 → LLM 生成

        参数:
            query: 用户问题
            llm_completion: LLM 调用函数 (prompt → str)
            graphrag_supplement: GraphRAG global search 结果 (可空)
        """
        # 1. 检索
        docs = self.search(query)

        # 2. 构建 context
        context_parts = []
        for i, d in enumerate(docs):
            src = d.get("source", "未知")
            page = d.get("page", -1)
            page_start = d.get("page_start", page)
            page_end = d.get("page_end", page)
            page_label = f"{page_start}-{page_end}" if page > 0 and page_start > 0 and page_end > page_start else str(page)
            context_parts.append(f"[{src} 第 {page_label} 页]\n{d['content']}")

        if graphrag_supplement:
            context_parts.append(f"[全局归纳]\n{graphrag_supplement}")

        context = "\n\n---\n\n".join(context_parts)

        # 3. LLM 生成
        qa_prompt = f"""你是企业知识库问答助手. 严格基于背景知识回答, 不要编造.

【背景知识】
{context}

【用户问题】
{query}

回答要求:
1. 依据知识内容准确回答
2. 标注来源: 引用哪份文档、第几页
3. 如果知识不足, 明确说"现有知识库不足以回答"
4. 简洁清晰, 要点分条"""

        answer = llm_completion(qa_prompt)
        return answer
