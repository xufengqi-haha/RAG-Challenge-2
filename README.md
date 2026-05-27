# 企业知识库智能问答 Agent

基于 RAG + Agent 设计模式的企业年报智能问答系统。
用户通过自然语言提问，Agent 自动完成问题路由、知识检索、答案生成与反思校验，输出带溯源的答案。

## 功能特性

- **智能路由**: 自动识别单公司查询 vs 多公司比较，分流处理
- **RAG 检索**: 向量检索 + LLM 重排，精确定位年报相关段落
- **结构化推理**: 逐步推理 + 页码引用，答案可溯源
- **反思校验**: 自动检测幻觉页码，答案质量自评估
- **Streamlit 交互界面**: 对话式问答，推理过程可视化

## 快速开始

### 环境要求

- Python 3.10+
- CPU 即可运行（无需 GPU）

### 安装

```bash
pip install -r requirements.txt
```

### 配置

```bash
cp .env.example .env
```

编辑 `.env`，填入 DeepSeek API Key（[获取地址](https://platform.deepseek.com/api_keys)）:

```
DEEPSEEK_API_KEY=sk-your-key-here
```

### 启动

```bash
# Streamlit 前端（推荐）
streamlit run app.py

# 或命令行模式
python main.py --help
```

## 项目结构

```
├── app.py              # Streamlit 前端入口
├── main.py             # CLI 命令行入口
├── CLAUDE.md           # 编程智能体操作说明
├── README.md           # 项目说明（本文件）
├── requirements.txt    # Python 依赖
├── .env.example        # 环境变量模板
├── src/                # 源代码
│   ├── agent.py        # Agent 核心主控
│   ├── llm_client.py   # 统一 LLM 客户端
│   ├── embedding.py    # 本地 Embedding 模块
│   ├── tools.py        # 工具注册与定义
│   ├── pdf_parser.py   # PDF 解析
│   ├── ingestion.py    # 向量库构建
│   ├── retrieval.py    # 检索模块
│   ├── reranking.py    # LLM 重排
│   └── prompts.py      # Prompt 模板
├── data/               # 知识库数据
├── tests/              # 测试用例
├── docs/               # 架构图与设计文档
└── screenshots/        # 运行截图
```

## 演示样例

1. **单公司信息查询**: "南方航空股份有限公司的CEO是谁？"
2. **数值指标查询**: "万科企业股份有限公司2022年总资产是多少？"
3. **多公司比较**: "2022年哪家公司营收更高，'工商银行'还是'建设银行'？"

## 设计模式

项目应用了 6 种课程智能体设计模式，详见 `report.md` 第 4 节。

## 已知限制

- PDF 解析采用 PyMuPDF，复杂表格提取精度低于专用 OCR 方案
- 本地 BGE embedding 模型首次运行需下载（约 100MB）
- DeepSeek API 需要网络连接

## 致谢

本项目基于 [RAG-Challenge-2](https://github.com/IlyaRice/RAG-Challenge-2) 冠军方案重构，原始方案使用 Docling + OpenAI + DashScope 等多 provider 架构，本项目统一为 DeepSeek + 本地 embedding 的简化方案。
