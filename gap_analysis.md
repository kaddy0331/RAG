# RAG 项目能力差距对比（当前实现 vs 目标描述）

| 目标能力 | 当前项目现状 | 缺少/待扩展 |
|---|---|---|
| 文档上传入库 + 对话双端 | 已有两个 Streamlit 页面：`app_file_uploader.py`、`app_qa.py` | 基础能力已具备，可保留并升级 |
| 面向“课程文档”知识库 | 目前只支持单个 `.txt` 上传，没做课程结构化元数据 | 需支持 `pdf/docx/md`、批量上传、课程/章节/课时元数据 |
| 文本切分与向量索引 | 已有 `RecursiveCharacterTextSplitter + Chroma` | 缺少按文档类型自适应切分、段落标题保留、chunk 质量控制 |
| 多轮对话管理 | 已有本地文件会话历史（`file_history_store.py`） | 缺少会话隔离策略、历史摘要压缩、可配置记忆窗口 |
| 稠密向量检索 | 已有 Chroma 检索（`vector_stores.py`） | 需补检索参数治理（topk/阈值/过滤）、召回可观测性 |
| BM25 稀疏检索 | 当前没有 | 需要新增 BM25 索引与检索链路 |
| Hybrid 检索融合 | 当前没有 | 需要做 BM25 + Dense 的融合（如 RRF/加权合并） |
| HyDE 假设文档扩展 | 当前没有 | 需要在检索前新增 HyDE Query 扩展步骤 |
| Rerank 重排序 | 当前没有 | 需要接入 reranker（DashScope 或本地模型）做二次排序 |
| Prompt 编排串联 | 当前仅基础 prompt（`rag.py`） | 需要分层 Prompt（检索意图、答案约束、引用格式、拒答策略） |
| 检索到生成的工程化链路 | 当前是单链直连 | 需要改为 `query -> HyDE -> hybrid recall -> rerank -> prompt -> LLM` 的流水线 |
| 评测与质量闭环 | 当前没有 | 需要离线评测集、召回率/命中率/答案质量指标、A/B 对比 |

## 总结

当前项目属于“基础版 Dense-RAG”。  
与目标描述相比，核心缺口集中在 4 个模块：`BM25`、`Hybrid 检索融合`、`HyDE`、`Rerank`，以及围绕课程文档场景的工程化增强能力。

