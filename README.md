# Enterprise-RAG-Platform

> 企业级智能问答平台 —— Agent 多引擎 (FAISS + BM25 + SQLite) + GraphRAG 全局归纳 + MinerU

## 项目定位

解决 Native RAG "逐页拼接但不会全局归纳" 和 "只能检索但不会推理" 的问题。

三种检索方式可独立或组合使用:

| 方式 | 适用问题 | 示例 |
|------|---------|------|
| Native RAG | 事实性查询 | "投诉一次扣多少分" → page 5 |
| Agent 多引擎 | 多源 / 需要推理 | "投诉几次不合格" → keyword_search + 业绩准入分值推理 |
| GraphRAG Global | 全局归纳 / 框架 | "考核框架是什么" → 五维一体体系 |

## 当前实现边界

以下能力已有函数实现或配置项, 但尚未接入主流程, 属于后续扩展:

- Parent-Child 回捞: `parent_child_enabled` 默认关闭, `search()` 尚未实现父页面回捞
- Doc2Query: `generate_diverse_questions()` 已实现, `build_index()` 未调用
- 表格 LLM 序列化: `serialize_table_with_llm()` 已实现, MinerU 解析流程未调用

MinerU 模式说明: MinerU 不提供字符级页码, 该模式下所有内容统一标记为第 1 页, 页码不具备定位意义; 需要页码溯源时使用默认 PyPDF2 模式。

## 目录结构

```
Enterprise-RAG-Platform/
├── main.py                  # CLI: build / query / agent / graphrag-build / graphrag-query
├── config.yaml
├── requirements.txt
├── src/
│   ├── pipeline.py          # 核心: MinerU 解析 + 切片 + 页码溯源
│   ├── graph_rag.py         # 薄封装微软 GraphRAG CLI
│   ├── localrag/            # LocalRAG-Pro 稳定快照 (5 模块)
│   │   ├── splitter.py
│   │   ├── page_tracker.py
│   │   ├── embeddings.py
│   │   ├── retriever.py
│   │   └── query_rewriter.py
│   └── agent/
│       ├── agent.py         # Agent 主循环 (LLM 决策 → tool_call → 回灌)
│       ├── llm.py           # OpenAI 兼容接口 (DashScope)
│       ├── logger.py
│       └── engines/
│           ├── database.py  # SQLite 结构化引擎 (自动建表 + 演示数据, 只读查询)
│           └── vector_db.py # VectorEngine + KeywordEngine
├── graphrag/
│   └── graphrag_demo/       # GraphRAG 输入 / 输出 / prompts (运行后填充)
└── data/
    ├── pdfs/
    ├── vectors/
    └── sqlite/enterprise.db
```

## 快速开始

```bash
# 1. 安装依赖
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

# 2. 配置 API Key
copy .env.example .env
# 填入 DASHSCOPE_API_KEY

# 3. 放 PDF 进 data/pdfs/

# 4. 构建 RAG 索引
python main.py build

# 5. 三种查询方式

# 5.1 Native RAG
python main.py query "客户经理被投诉扣多少分"

# 需要全局归纳时, 显式追加 --graphrag (默认不触发, 避免每次查询等待子进程)
python main.py query "考核框架是什么" --graphrag

# 5.2 Agent 多引擎
python main.py agent "投诉多少次会导致考核不合格"

# 5.3 GraphRAG Global Search (需要先跑 5.4)
python main.py graphrag-build        # 实体抽取 + 图谱构建
python main.py graphrag-query "考核体系怎么与薪酬挂钩"
```

显式 `--graphrag` 请求失败或未返回有效归纳时，最终结果会明确提示“本次仅使用 Native RAG”；自动补充失败不会阻断普通问答。

## Agent 多引擎

LLM 作为"总指挥"，根据问题类型自动路由:

```
┌─────────────── Agent 主循环 (最多 5 轮) ────────────────┐
│                                                          │
│  用户 query                                              │
│    → LLM 判断意图                                        │
│    ├─ 概念/定义  → vector_search  (FAISS 语义)           │
│    ├─ 投诉/扣分  → keyword_search (BM25 关键词)          │
│    └─ 多少/总计  → sql_query       (SQLite 结构化)       │
│                                                          │
│  拿到结果 → 判断是否需要进一步搜索 → 生成最终回答          │
│  (每轮工具调用结果回灌给 LLM, 形成闭环)                   │
│                                                          │
└──────────────────────────────────────────────────────────┘
```

模型接口异常会明确显示 `Agent 执行失败: LLM 调用失败...`，不再把错误 JSON 当作回答返回；成功或失败都会关闭数据库连接。

SQLite 默认在表为空时写入演示数据，便于开箱验证数值类问题；接入真实数据后，把 `config.yaml` 中的 `agent.seed_demo_data` 设为 `false`。

## GraphRAG vs Native RAG

GraphRAG 专门解决 Native RAG "只看局部、不会全局归纳" 的短板。下面用同一份 9 页浦发考核办法对比:

| 问题 | Native RAG | GraphRAG Global |
|------|-----------|-----------------|
| "考核框架是什么" | 逐页拼接 5 个 chunk | 五维一体: 政策嵌套 / 年度周期 / 四级职级 / 多维 KPI / 跨部门治理 |
| "薪酬怎么挂钩" | 拼接 3 段原文 | 闭环体系: 岗位动态 → 职级-薪酬-行政身份 → 业务验真 → 制度刚性 |

## 自包含架构

本项目的 HybridSearch / Reranker / 页码溯源 / QueryRewriter / Embedding 五个核心模块已作为**稳定快照**内置到 `src/localrag/` 目录，三个仓库完全独立，clone 下来就能直接跑:

```
Enterprise-RAG-Platform  (独立仓库)
  ├── src/pipeline.py       # 主流水线
  ├── src/localrag/          # ← 内置 LocalRAG-Pro 快照 (5 个模块)
  │   ├── splitter.py
  │   ├── page_tracker.py
  │   ├── embeddings.py
  │   ├── retriever.py
  │   └── query_rewriter.py
  ├── src/agent/
  ├── src/graph_rag.py
  └── graphrag/graphrag_demo/
```

与 [LocalRAG-Pro](https://github.com/Euler5151/LocalRAG-Pro) 仓库的关系:
- Enterprise 内置了 LocalRAG-Pro 的稳定快照，代码同源
- 三个项目**独立部署、独立迭代**，互不阻塞
- 喜欢追最新版的用户可以手动 `git pull` LocalRAG-Pro 后把 `*.py` 复制进来

当前5个公共模块已与 LocalRAG-Pro 对应文件逐文件同步，包括可选 RRF 和页码区间。Native RAG 默认使用 `retriever.fusion: weighted`，可配置为 `rrf`；跨页 chunk 会保存 `page_start/page_end` 并在 context 中显示为“第 N-M 页”。旧索引仍可读取，但需要重新运行 `python main.py build` 才能生成真实页码区间。

## 可选: MinerU 长 PDF 解析

```bash
# 额外装 MinerU (可选, 没装自动降级 PyPDF2)
pip install magic-pdf -i https://pypi.tuna.tsinghua.edu.cn/simple

# 用 MinerU 重新构建索引
python main.py build --mineru
```

## 技术栈

| 组件 | 选型 |
|------|------|
| LLM | DashScope qwen-plus |
| Embedding | DashScope text-embedding-v1 (默认), BGE-M3 / GTE-Qwen2 可切 |
| Reranker | 本地 BAAI/bge-reranker-large (三级降级加载) |
| 向量库 | FAISS |
| 关键词 | rank_bm25 + jieba |
| 结构化 | SQLite |
| GraphRAG | 微软官方 graphrag 3.3.0 |
| PDF 解析 | PyPDF2 (默认) / MinerU (可选) |

## 许可

本项目采用 [MIT](LICENSE) 许可证。
