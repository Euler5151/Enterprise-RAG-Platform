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

### 核心优势

| 优势 | 具体做法与实测 |
|------|----------------|
| **多引擎 Agent 路由** | LLM 作为总指挥，按意图在 FAISS 语义 / BM25 关键词 / SQLite 结构化之间路由，function calling 结果回灌形成闭环，最多 5 轮。实测首引擎命中 30/30、任意命中 30/30 |
| **GraphRAG 全局归纳** | 薄封装微软官方 graphrag 3.3.0，不改其内部代码；Global Search 的输出作为「全局归纳上下文」注入作答，解决逐页拼接不会归纳的问题 |
| **结构化 + 非结构化统一入口** | 同一条链路里既有向量检索与关键词检索，也能对 SQLite 做只读 SQL 查询（自动拦截非 SELECT/WITH），数值类问题不必靠文本猜 |
| **页码可溯源** | 逐页提取文本并记录字符级页码归属，跨页 chunk 记录 `page_start/page_end`，回答与检索结果都能标注「第 N-M 页」 |
| **自包含可复现** | 内置 LocalRAG-Pro 五个核心模块的稳定快照，`clone → build → query` 即可运行，不依赖其他仓库 |
| **四类离线评估** | 5 文档 112 chunk 上检索 43 题（38 严格 + 5 语义改写）：纯 Hybrid 语义 Hit@1 74.42%，加 Reranker 90.70%，页码命中 97.67%；路由 30/30（SQL 答案 14/16）；端到端答案命中 93.02%、知识库外拒答 100%；GraphRAG 与 Native 概念覆盖对比，脚本与标注均在 `benchmarks/` |

**在四个项目中的定位**：唯一做「多引擎编排 + 全局归纳」的企业级完整链路；检索底座来自 LocalRAG-Pro，多模态能力交给 Multimodal-RAG，复杂表格交给 Table-RAG-Competition。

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
├── benchmarks/              # 离线评估: 检索 / Agent 路由 / 端到端答案 / GraphRAG 对比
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

## 评估

评估脚本在 `benchmarks/`，均不依赖人工打分，可复现。评测语料是仓库自带的 5 份 PDF（1 份考核办法 + 4 份中芯国际研报），切片后共 112 个 chunk；标注规模如下，所有关键词、语义等价组与页码都已和 PDF 原文逐条核对：

| 标注文件 | 条数 | 用途 |
|----------|------|------|
| `qa_eval.jsonl` | 43（38 严格 + 5 语义改写） | 检索质量、端到端答案 |
| `unanswerable_eval.jsonl` | 5 | 知识库外拒答 |
| `routing_eval.jsonl` | 30（其中 16 条带 SQL 期望值） | Agent 路由与答案正确性 |
| `graphrag_eval.jsonl` | 3 | GraphRAG 与 Native 概念覆盖对比 |

### 1. 检索质量

`python benchmarks/eval_retrieval.py`（top_k=5）：

| 配置 | 严格 Hit@1 | 严格 Hit@3 | 严格 Hit@5 | 严格 MRR@5 | 语义 Hit@1 | 语义 Hit@3 | 语义 Hit@5 | 语义 MRR@5 |
|------|-----------|-----------|-----------|------------|-----------|-----------|-----------|------------|
| 纯 Hybrid（BM25 + Vector） | 76.32% | 84.21% | 84.21% | 0.7982 | 74.42% | 81.40% | 81.40% | 0.7752 |
| + MultiQuery | 73.68% | 84.21% | 86.84% | 0.7917 | 72.09% | 83.72% | 86.05% | 0.7810 |
| + MultiQuery + Reranker | **89.47%** | **92.11%** | **94.74%** | **0.9088** | **90.70%** | **93.02%** | **95.35%** | **0.9194** |

口径说明：

- 严格指标只统计 38 条带 `keywords` 的题，Top-k 内出现任一标注关键词即算命中，命中强度另由关键词召回衡量
- 语义指标覆盖全部 43 题，其中 5 条改写问法由人工 `semantic_keyword_groups` 判定：任一组内关键词全部出现才算命中
- 每条标注都带 `expected_source`，检索结果必须来自正确文档，避免不同 PDF 的同一页码互相串号
- 关键词召回@5 在三种配置下分别为 84.21% / 86.84% / 94.74%；页码命中@5 分别为 81.40% / 88.37% / 97.67%（43 条带页码标注，允许跨页 `page_start..page_end` 区间）

结论：多文档语料下 **Reranker 是决定性组件**，把语义 Hit@1 从 72.09% 提到 90.70%、MRR 从 0.7810 提到 0.9194；MultiQuery 的作用是扩大召回面，语义 Hit@5 提升 4.65pp，但 Hit@1 略降 2.33pp，本质是用精度换召回。

剩余漏召回 2 条（q34 光大证券 1Q25 资本开支、q36 调研纪要 1Q25 EBITDA）已确认证据 chunk 存在，但未进入 Top-5，属于当前检索链路在大语料下的真实短板。

### 2. Agent 路由准确性

`python benchmarks/eval_routing.py`：

| 指标 | 结果 |
|------|------|
| 首引擎命中率 | 100.00%（30/30） |
| 任意引擎命中率 | 100.00%（30/30） |
| SQL 答案正确率 | 87.50%（14/16） |

按期望引擎分组：`sql_query` 17/17、`keyword_search` 7/7、`vector_search` 6/6，无混淆。30 题均为单轮完成，未触发多轮补检索，因此该结果说明基础路由判断正确，不代表复杂多跳场景的表现。

SQL 答案正确性由 16 条带 `expected_answer_contains` 的题单独校验，14 条通过；2 条失败均暴露同一个短板——**问题用中文业务词，演示库里存的是英文/简称**：

- r09「理财产品的平均价格」：Agent 过滤 `category = '理财产品'`，而库内值为 `理财`，返回空结果
- r10「待支付状态订单的总金额」：Agent 过滤 `status = '待支付'`，而库内值为 `pending`，得出 0 元

这说明当前 SQL 生成只在 schema 上做字面映射，缺少「先查 `DISTINCT` 取值再过滤」的步骤，属于真实能力边界，不调整评测数据。

### 3. 端到端答案质量

`python benchmarks/eval_answer.py`，跑完整链路（检索 + LLM 生成），覆盖 43 条可答题与 5 条不可答题：

| 指标 | 结果 | 判定口径 |
|------|------|----------|
| 答案命中率 | 93.02%（40/43） | 回答包含全部标注关键词，或命中任一语义等价组 |
| 页码引用命中率 | 93.02%（40/43） | 引用页码与期望页有交集，且回答提到正确来源 |
| 拒答率 | 100.00%（5/5） | 5 条知识库外问题出现拒答用语 |
| 平均延迟 | 19.41s（最大 29.15s） | 单题检索 + 生成的墙钟时间，共 48 题 |

未命中已逐条定位：

- q34 / q36：光大证券 1Q25 资本开支、调研纪要 1Q25 EBITDA 的证据 chunk 存在，但未进入检索 Top-5；回答明确说明「现有知识库无法给出」，属于真实漏召回
- s02：回答只覆盖「二年以上银行工作」，漏掉「大专以上学历」，属于生成侧不完整
- q13 / q31：页级引用落在跨页 chunk 的另一端点（q13 事实在第 3 页、引用第 4 页；q31 事实在第 4 页、引用第 3 页），来源文档正确

评估前会先做文本归一化：去掉空白、Markdown 加粗符号与反引号，日期统一为 `YYYYMMDD`，页码区间分隔符兼容 `-`、`–`、`—`、`~`、`～`、`至`；多文档场景还要求回答提到 `expected_source`。这一步是必要的——初版严格匹配会把「每发现一次扣 **50分**」「2025年5月9日」和「…管理考核暂行办法」分别误判为未命中。

### 4. GraphRAG Global 与 Native RAG 对比

`python benchmarks/eval_graphrag.py --show-answers`，指标为「标注概念词在回答中的覆盖率」。该组数据是单文档基线：GraphRAG 索引只含考核办法，表中的 Native 数值也是在该单文档索引上测得；仓库扩充到 5 文档后复跑 Native 会得到不同覆盖率，因此这组只用于观察两种回答形态的差异，不与其他多文档指标横向比较。

| 问题 | Native | GraphRAG |
|------|--------|----------|
| 考核体系整体框架 | 3/4 | 1/4 |
| 激励与约束机制如何设计 | 4/4 | 0/4 |
| 从准入到聘任的完整流程 | 4/4 | 3/4 |
| **平均** | **91.67%** | **33.33%** |

**这个指标存在明确的测量偏差，不能直接读成「Native 更好」**：关键字面覆盖会奖励「照抄原文」的回答。Native 会大段引用原文并标注页码，天然命中标注词；GraphRAG 输出的是抽象归纳，并附 `[Data: Reports]` 溯源，会改写术语（例如把「奖金/季度」归纳成「固定+浮动双轨薪酬结构」），因此被词面覆盖低估。

人工阅读三条回答后的判断是：GraphRAG 在**结构化归纳**上更强（分层小标题、制度依据、机制闭环），Native 在**事实溯源**上更强（原文引用 + 页码）。两者的差异是回答形态不同，而非简单的高低之分。要客观比较需要人工相关性打分或 LLM-as-judge，当前脚本不做这件事。

### 5. 复现命令

```bash
# 检索（含消融）
python benchmarks/eval_retrieval.py
python benchmarks/eval_retrieval.py --no-rerank
python benchmarks/eval_retrieval.py --no-multi-query --no-rerank

# 路由 + SQL 答案正确性
python benchmarks/eval_routing.py

# 端到端答案 + 拒答率 + 延迟
python benchmarks/eval_answer.py
python benchmarks/eval_answer.py --show-answers

# GraphRAG 对比（需要先跑 graphrag-build）
python benchmarks/eval_graphrag.py --show-answers
```

### 6. 评估局限

- 语料为 5 份 PDF、112 个 chunk，仍属小规模；q34/q36 已经暴露大语料下的漏召回，数值不能直接外推到百级文档
- 检索严格指标用字符串判定，同义改写可能漏判；5 条改写题用人工等价组兜底，仍不是语义相似度
- 答案命中同样是字符串判定：已做空白、Markdown 加粗、日期格式归一化，但回答改写或把源文档错别字改对时仍可能判未命中
- 页码引用按页级比对，并要求回答提到正确来源；跨页 chunk 可能引用区间内的另一页（q13），属于页级引用的固有粒度误差
- SQL 答案正确率只有 16 条带期望值的题，且依赖演示库的取值命名
- 延迟在 20s 量级，主要耗在 CPU 精排与 MultiQuery 调用，仅适合同机横向对比
- 阈值类参数（`hybrid_alpha`、`initial_k` 等）未做网格搜索，当前取值是工程默认值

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

当前5个公共模块来自 LocalRAG-Pro 的稳定快照，包括可选 RRF 和页码区间；其中 `page_tracker.py` 在本仓库额外修正了规范化匹配的坐标错位（跨页 chunk 页码向后偏移），修复保留原有三级匹配策略。Native RAG 默认使用 `retriever.fusion: weighted`，可配置为 `rrf`；跨页 chunk 会保存 `page_start/page_end` 并在 context 中显示为“第 N-M 页”。旧索引仍可读取，但需要重新运行 `python main.py build` 才能生成真实页码区间。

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
