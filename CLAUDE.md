# CLAUDE.md — 编程智能体操作说明

## 项目概述

企业知识库智能问答 Agent，面向公司年报场景的 RAG + Agent 应用。
用户自然语言提问 → Agent 路由 → RAG 检索 → 生成答案 → 反思校验 → 带引用输出。

## 技术栈

- **LLM**: DeepSeek API (`deepseek-chat`, OpenAI 兼容协议)
- **Embedding**: BAAI/bge-small-zh-v1.5 (本地, CPU)
- **PDF 解析**: PyMuPDF (fitz)
- **向量库**: FAISS
- **前端**: Streamlit
- **依赖管理**: requirements.txt

## 项目结构

```
├── app.py              # Streamlit 前端入口
├── main.py             # CLI 命令行入口
├── requirements.txt    # Python 依赖
├── .env.example        # 环境变量模板
├── src/
│   ├── agent.py        # Agent 核心 (路由→检索→生成→反思)
│   ├── llm_client.py   # 统一 DeepSeek LLM 客户端
│   ├── embedding.py    # 本地 BGE embedding 模块
│   ├── tools.py        # 工具注册与定义
│   ├── pdf_parser.py   # PyMuPDF PDF 解析
│   ├── ingestion.py    # 向量库 & BM25 索引构建
│   ├── retrieval.py    # 向量检索 & 混合检索
│   ├── reranking.py    # LLM 重排
│   ├── prompts.py      # Prompt 模板 & Pydantic Schema
│   └── text_splitter.py # 文本分块
├── data/               # 知识库数据
├── tests/              # 测试用例
├── docs/               # 架构图 & 设计文档
└── screenshots/        # 运行截图
```

## 启动方式

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 配置 API Key
cp .env.example .env
# 编辑 .env，填入 DEEPSEEK_API_KEY

# 3. 启动 Streamlit 前端
streamlit run app.py

# 或使用 CLI
python main.py --help
```

## 代码规范

- Python 3.10+
- 类型注解使用 typing 标准库
- LLM 调用统一走 `src/llm_client.py` 的 `LLMClient`
- Embedding 统一走 `src/embedding.py`
- 工具定义在 `src/tools.py`，通过 `ToolRegistry` 注册
- 新增设计模式需在 agent.py 中显式标注

## 注意事项

- `.env` 文件不得提交 Git，已加入 `.gitignore`
- 不要在代码中硬编码 API Key
- PDF 解析为 CPU 密集型操作，大文件可能较慢
- 本地 BGE 模型首次运行会自动下载（约 100MB）
