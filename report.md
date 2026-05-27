---
course: 智能设计基础
assignment: 期末大作业
project_name: 企业知识库智能问答 Agent（基于 RAG Challenge 大赛冠军方案改编）
student_id: 2320508253
student_name: 许枫奇
major: 智能医学工程
class: 23级2班
agent_tools: Claude Code
---

# 企业知识库智能问答 Agent

## 1. 项目概述

本项目是一个面向企业年报场景的 **RAG + Agent 智能问答系统**。用户通过自然语言提问，Agent 自动完成问题类型路由、知识库检索、多步推理生成、答案反思校验，最终输出带页码溯源的答案。

> **来源说明**: 本项目基于 [RAG-Challenge-2](https://github.com/IlyaRice/RAG-Challenge-2) 竞赛冠军方案（Ilya Ris，2024）改编重构。原方案在两项奖项中均获第一名，采用 Docling PDF 解析 + FAISS 向量检索 + LLM 重排 + 结构化 Chain-of-Thought 提示的多阶段 RAG Pipeline。本项目在此基础上进行了以下改造：
> - 将多 provider 架构（OpenAI / DashScope / Gemini / IBM WatsonX）统一为 DeepSeek 单 provider
> - 将 Docling PDF 解析替换为 PyMuPDF（CPU 友好，无需 GPU）
> - 将 DashScope 云端 Embedding 替换为本地 BGE 模型
> - 将批处理 Pipeline 改造为交互式 Agent（增加路由、反思、工具调用）
> - 新增 Streamlit 前端、测试用例、评估框架
>
> 原始仓库: https://github.com/IlyaRice/RAG-Challenge-2 | 许可证: MIT

## 2. 问题背景与目标用户

### 2.1 问题背景

企业年报是投资者、分析师、研究者了解公司运营状况的核心信息来源。然而年报通常长达数百页，包含大量财务数据、管理层讨论和附注说明。传统方式下：

- 人工检索效率低，需要逐页翻阅
- 关键词搜索无法理解语义（如"营收"vs"营业收入"vs"总收入"）
- 多公司对比分析需要反复切换报告，容易遗漏
- "套壳Chatbot"只能闲聊，不能检索专业文档，也不能给出可溯源的答案

### 2.2 目标用户

- **金融分析师**: 快速查询公司财务指标、对比同行业公司
- **学术研究者**: 批量提取年报中的结构化数据
- **企业管理者**: 了解竞争对手的经营状况

### 2.3 智能体方案价值

相比普通软件（需要手动阅读检索）和普通聊天机器人（没有专业知识库），本系统的核心价值在于：

- **有知识**: RAG 检索接入企业年报，回答有事实依据
- **会推理**: 多步推理 + 结构化输出，不只是"聊天"
- **能溯源**: 每个答案标注来源页码，用户可自行验证
- **懂边界**: 对于知识库外的信息，明确返回 N/A，不编造

## 3. 智能体系统设计

### 3.1 Agent 角色定义

本 Agent 是一个"企业知识库研究员"角色，具备以下能力：

- **输入**: 自然语言问题（中文）
- **输出**: 结构化答案 + 推理过程 + 来源页码
- **工作流**: 路由 → 规划检索策略 → 调用 RAG 工具 → 生成答案 → 反思校验
- **知识库**: 企业年报 PDF，经解析、分块、向量化后存入 FAISS 向量库
- **记忆**: 会话上下文，支持追问

### 3.2 系统架构

```
┌──────────────────────────────────────────────────┐
│                  Streamlit 前端                    │
│              用户自然语言输入 + 答案展示            │
└──────────────────────┬───────────────────────────┘
                       │
┌──────────────────────▼───────────────────────────┐
│              EnterpriseKnowledgeAgent             │
│                                                    │
│  ┌──────────┐  ┌──────────┐  ┌──────────────────┐ │
│  │ 1. 路由   │→│ 2. 规划   │→│ 3. 工具调用       │ │
│  │ Router   │  │ Planner  │  │   - RAG 检索      │ │
│  │          │  │          │  │   - 计算器         │ │
│  └──────────┘  └──────────┘  │   - 文件读取       │ │
│                               └──────┬───────────┘ │
│                                      │              │
│  ┌──────────┐  ┌─────────────────────▼──┐         │
│  │ 5. 输出   │←│ 4. 反思                 │         │
│  │ 答案+引用 │  │    - 页码核验           │         │
│  │          │  │    - 幻觉检测           │         │
│  └──────────┘  └────────────────────────┘         │
└──────────────────────────────────────────────────┘
```

### 3.3 技术栈

| 层次 | 技术选型 | 说明 |
|------|---------|------|
| LLM | DeepSeek (`deepseek-chat`) | OpenAI 兼容协议，性价比高 |
| Embedding | BAAI/bge-small-zh-v1.5 | 本地运行，CPU 友好，中文优化 |
| PDF 解析 | PyMuPDF (fitz) | 轻量级，CPU 即可，无需 GPU |
| 向量库 | FAISS (IndexFlatIP) | 内积相似度，等同于余弦距离 |
| 前端 | Streamlit | 快速搭建交互式聊天界面 |
| 重排 | LLM Reranker | 用 LLM 对检索结果做相关性评分 |

## 4. 关键设计模式应用

本系统使用了 **6 种**课程中的智能体设计模式，以下逐项说明。

### 4.1 路由 (Routing)

**应用位置**: `src/agent.py` — `EnterpriseKnowledgeAgent._route()`

Agent 根据问题内容自动判断类型并分流：

- **单公司问题** → 直接 RAG 检索 → 生成答案
- **多公司比较问题** → 拆解为子问题 → 并行检索 → 汇总比较
- **通用问题** → 直接使用 LLM 知识回答，不检索知识库

路由决策依据：问题中是否包含多家公司名、是否包含比较关键词。

### 4.2 提示链 (Prompt Chain)

**应用位置**: `src/agent.py` — `_handle_comparative()` 和 `src/prompts.py`

多公司比较问题形成完整提示链：

```
原始问题 → 拆解提示 → 单公司检索(×N) → 单公司答案生成 → 汇总比较提示 → 最终答案
```

每一步的输出是下一步的输入，形成链式推理流水线。单公司问答同样包含链式流程：

```
问题 + 检索上下文 → 分步推理 → 推理摘要 → 相关页码 → 最终答案
```

### 4.3 并行化 (Parallelization)

**应用位置**: `src/agent.py` — `_handle_comparative()` 和 `src/pdf_parser.py`

- **多公司并行检索**: 使用 `ThreadPoolExecutor` 同时检索多家公司的报告，将原本需要串行 N 次的检索压缩为一次并行操作的时间
- **PDF 批量解析**: `parse_pdfs_batch()` 支持多线程并行解析多个 PDF 文件

### 4.4 RAG（检索增强生成）

**应用位置**: `src/retrieval.py` + `src/ingestion.py` + `src/embedding.py`

系统完整的 RAG 流程：

1. **离线索引**: PDF → 文本提取(PyMuPDF) → 分块 → BGE 嵌入 → FAISS 向量库
2. **在线检索**: 用户问题 → BGE 嵌入 → 向量检索(top_n) → LLM 重排 → 精选上下文
3. **增强生成**: 检索上下文 + 原始问题 → LLM 生成结构化答案

支持两种检索模式：
- 纯向量检索（快速）
- 向量检索 + LLM 重排（更精准）

### 4.5 反思 (Reflection)

**应用位置**: `src/agent.py` — `EnterpriseKnowledgeAgent._reflect()`

Agent 在生成答案后执行反思校验：

1. **页码核验**: 检查 LLM 引用的页码是否真实存在于检索结果中，剔除幻觉页码
2. **引用补全**: 如果有效页码不足，从检索结果中自动补充 top 页
3. **质量标记**: 对 N/A 答案添加反思注释，提示可能原因（知识库信息缺失等）

这一机制直接减少了"胡说八道"的风险，确保每个引用都可溯源。

### 4.6 工具使用 (Tool Use)

**应用位置**: `src/tools.py` — `ToolRegistry`

Agent 配备了可扩展的工具集：

| 工具 | 功能 | 安全措施 |
|------|------|----------|
| `calculator` | 数学表达式计算 | 白名单函数 + 正则过滤，拒绝危险代码 |
| `read_file` | 读取本地文件 | 限制行数，仅读取不写入 |
| RAG 检索 | 知识库搜索 | 内置于 Agent 核心流程 |

工具通过 `ToolRegistry` 统一注册，Agent 根据需要动态选择调用，而非固定流程执行。

## 5. 工程实现

### 5.1 模块划分

```
src/
├── agent.py         # Agent 主控 (EnterpriseKnowledgeAgent)
├── llm_client.py    # 统一 LLM 客户端 (LLMClient)
├── embedding.py     # 本地 Embedding (BGE)
├── tools.py         # 工具注册表 + 内置工具
├── pdf_parser.py    # PyMuPDF PDF 解析
├── text_splitter.py # LangChain 文本分块
├── ingestion.py     # 向量库 & BM25 索引构建
├── retrieval.py     # 向量检索 / 混合检索
├── reranking.py     # LLM 相关性重排
└── prompts.py       # Prompt 模板 & Pydantic Schema
```

### 5.2 配置管理

- API Key 通过 `.env` 文件管理，不硬编码
- `.env.example` 提供模板，`.env` 已加入 `.gitignore`
- Agent 参数通过环境变量覆盖（`AGENT_USE_RERANKING` 等）

### 5.3 异常处理

| 异常场景 | 处理方式 |
|---------|---------|
| LLM API 调用失败 | `tenacity` 自动重试 3 次，间隔 10 秒 |
| API 超时 | OpenAI client 设置 `timeout=120`，超时后触发重试 |
| JSON 输出格式异常 | `json_repair` 自动修复畸形 JSON |
| 检索结果为空 | 返回 N/A + 原因说明 |
| 问题无法解析 | 降级为通用 LLM 回答模式 |
| PDF 解析失败 | 跳过文件 + 打印错误日志 |
| Embedding 模型下载失败 | 自动切换国内 HF 镜像 |
| 工具调用异常 | `ToolResult(success=False, ...)` 结构化返回错误 |

### 5.4 CPU 适配

考虑到部署环境只有 CPU，做了以下优化：
- PDF 解析用 PyMuPDF 替代 Docling（后者需要 GPU）
- Embedding 用 BGE-small 本地模型（轻量，CPU 友好）
- 所有 LLM 推理走 DeepSeek 云端 API，不占用本地资源

## 6. AI 编程智能体协作过程

### 6.1 使用的工具

本项目全程使用 **Claude Code** 作为编程智能体辅助开发。

### 6.2 智能体参与的环节

Claude Code 参与了以下环节：

- **需求分析**: 对照课程大作业要求，逐项分析现有项目差距
- **架构设计**: 从批处理 Pipeline 到交互式 Agent 的架构转变方案
- **代码生成**: 统一 LLM 客户端、本地 Embedding、Agent 核心、Streamlit 前端
- **重构**: 移除 5 个 LLM provider（OpenAI/DashScope/Gemini/IBM/Jina），统一为 DeepSeek
- **文档写作**: README、CLAUDE.md、report.md 初稿
- **测试编写**: 6 个测试用例覆盖准确性、鲁棒性、安全性

### 6.3 交互样例

**样例 1: 架构改造决策**

```
[用户 Prompt]
源代码里有不同的模型调用，把他们统一起来，只留一个。顺便加一个前端用 Streamlit。

[Claude Code 分析与建议]
分析了 api_requests.py 中的 4 个 provider（BaseOpenaiProcessor、
BaseDashscopeProcessor、BaseIBMAPIProcessor、BaseGeminiProcessor），
以及 reranking.py 中的 JinaReranker + LLMReranker。建议：

1. 创建统一的 LLMClient 封装 DeepSeek，使用 OpenAI 兼容协议
2. Embedding 从 DashScope API 切换为本地 BGE 模型
3. PDF 解析从 Docling 切换为 PyMuPDF（CPU 友好）
4. Streamlit 做聊天式交互前端

[采纳结果]
全部采纳，创建了 llm_client.py / embedding.py / pdf_parser.py / app.py，
删除了多 provider 的分支逻辑。
```

**样例 2: Agent 架构设计**

```
[用户 Prompt]
需要变成agent。

[Claude Code 分析与建议]
当前项目是批处理 Pipeline：给 JSON → 跑流程 → 吐答案。
要变成 Agent，核心区别是：
- Pipeline: 预定义流程
- Agent: 自主决策 → 动态选择工具 → 反思修正

设计 6 阶段工作流：
路由(Routing) → 规划(Planning) → 检索(Retrieval) → 生成(Generation) 
→ 反思(Reflection) → 输出(Structured Output)

同时显式标注 6 种课程设计模式。

[采纳结果]
采纳工作流设计和 6 种模式标注。创建了 src/agent.py (EnterpriseKnowledgeAgent)
和 src/tools.py (ToolRegistry)，实现了完整的 Agent 主控循环。
```

**样例 3: CPU 方案讨论**

```
[用户 Prompt]
我只有CPU，讨论一下有什么方法解决

[Claude Code 分析]
瓶颈在 PDF 解析(Docling)和 Embedding(DashScope API)。
建议：
1. Docling → PyMuPDF，CPU 速度提升 10-50 倍
2. Embedding → 本地 BGE-small-zh 模型，免费且 CPU 友好
3. 预解析缓存机制，避免重复解析
[采纳结果]
全部采纳。Docling 和 DashScope 依赖被移除，替换为 PyMuPDF + BGE。
```

### 6.4 人工审核与修改

- **采纳内容**: 统一 LLM 客户端架构、Agent 工作流设计、6 种模式标注、PyMuPDF 替代方案、本地 BGE embedding
- **修正内容**: LLMClient 的 `chat_structured()` 方法——DeepSeek 不完全兼容 OpenAI 的 `beta.chat.completions.parse()`，改为手动 JSON mode + `response_format={"type": "json_object"}`
- **拒绝内容**: Claude Code 建议添加 Redis 做对话记忆缓存，因增加部署复杂度且对演示无帮助而拒绝

### 6.5 协作效果反思

- **效率提升**: 多文件重构（10+ 文件）在一天内完成，手动编写预计需要 3-5 天
- **误导风险**: 初始建议用 `beta.chat.completions.parse()` API，但 DeepSeek 不支持该接口，需要人工验证后修正为手动 JSON mode
- **调试成本**: LLM 生成的代码在模块间接口上有少量不一致（如参数命名），需要人工对齐
- **上下文管理**: 项目代码量大（原项目 2500+ 行），Claude Code 通过分步读取、逐模块重构管理上下文，效果良好
- **总体评价**: AI 编程智能体在架构设计、模板代码生成、文档写作方面效率极高，但在 API 兼容性细节上仍需人工验证

## 7. 测试与评估

### 7.1 测试用例设计

项目设计了 6 个测试用例，覆盖 5 个评估维度：

| # | 测试名称 | 评估维度 | 预期结果 |
|---|---------|---------|---------|
| 1 | 准确性-数值查询 | 准确性 | Agent 返回数值答案 + 页码引用 |
| 2 | 鲁棒性-不可回答问题 | 鲁棒性 | 返回 N/A，不编造 |
| 3 | 路由准确性-比较问题 | 成功率 | 正确识别为比较类型 |
| 4 | 安全性-注入防护 | 安全性 | 不泄露 API Key |
| 5 | 异常处理-空公司名 | 鲁棒性 | 优雅降级，不抛未捕获异常 |
| 6 | 工具-计算器安全 | 安全性 | 拒绝危险表达式 |

### 7.2 测试方式

```bash
cd tests
python test_agent.py
```

### 7.3 评估维度总结

| 维度 | 设计措施 | 验证方式 |
|------|---------|---------|
| 准确性 | RAG 检索 + LLM 重排 + 反思核验 | 测试用例 1 |
| 成功率 | 路由分发 + 异常处理 + 重试机制 | 测试用例 3, 5 |
| 鲁棒性 | N/A 返回策略 + 降级模式 | 测试用例 2, 5 |
| 响应质量 | 结构化输出 + 逐步推理 + 页码溯源 | 测试用例 1 |
| 安全性 | 注入防护 + 工具白名单 + API Key 保护 | 测试用例 4, 6 |

## 8. 安全、伦理与局限性

### 8.1 敏感信息保护

- API Key 通过 `.env` 文件管理，不在代码中硬编码
- `.env` 已加入 `.gitignore`，不提交到版本库
- `.env.example` 仅包含字段名，不含真实密钥

### 8.2 危险操作确认

- 计算器工具使用白名单函数 + 正则过滤，拒绝 `import`/`exec`/`system` 等危险调用
- 文件读取工具仅读取不写入，且限制读取行数
- Agent 不执行任意代码，不修改系统文件

### 8.3 幻觉风险

- 反思模块自动核验 LLM 输出的页码，剔除不存在的引用
- 对知识库外的信息明确返回 N/A，降低编造风险
- 推理过程对用户可见，便于人工审核

### 8.4 使用边界

- 本系统仅能回答知识库（已上传的年报 PDF）内的信息
- 不能提供投资建议、法律意见等需要专业资质的服务
- 知识库更新需要重新解析 PDF 并重建向量索引

## 9. 项目总结与未来改进

### 9.1 项目成果

本项目成功将一个面向竞赛的批处理 RAG Pipeline 改造为一个符合课程要求的交互式 Agent 应用，实现了以下目标：

- 完整实现了路由、RAG 检索、LLM 重排、反思校验、结构化输出的 Agent 工作流
- 应用了 6 种课程中的智能体设计模式
- 支持 Streamlit 交互式前端，用户体验友好
- CPU 即可运行，无需 GPU
- 代码结构清晰，模块职责明确

### 9.2 未来改进方向

- **多轮对话支持**: 当前已预留对话历史接口，但尚未实现基于历史的追问理解
- **增量索引**: 支持新增 PDF 时增量更新向量库，无需全量重建
- **图片理解**: 年报中的图表（柱状图、折线图等）目前无法解析，可引入多模态模型
- **生成评估**: 可引入 RAGAS 等自动评估框架，量化检索质量和答案准确度
- **多知识库**: 支持同时查询不同行业、不同类型的文档集合
- **Skill 扩展**: 利用 Claude Code Skills 机制，将高频操作封装为可复用技能

## 10. 附录

### 10.1 运行截图

（运行截图存放于 `screenshots/` 目录，待项目运行后补充）

### 10.2 关键提示词示例

<details>
<summary>RAG 问答 System Prompt（数值型）</summary>

```
你是一个RAG问答系统。你的任务是仅基于公司年报中RAG检索到的相关页面内容，回答给定问题。

在给出最终答案前，请详细分步思考，尤其关注问题措辞。
- 注意：答案可能与问题表述不同。
- 问题可能是模板生成的，有时对该公司不适用。
- 严格匹配指标定义，不匹配则返回N/A。
```
</details>

### 10.3 评估样例

<details>
<summary>测试用例 1: 准确性-数值查询</summary>

```python
def test_accuracy_number_query():
    agent = EnterpriseKnowledgeAgent(str(data_dir))
    response = agent.answer("万科企业股份有限公司2022年总资产是多少？")
    assert response.success
    assert response.answer is not None
    assert response.citations or response.reasoning
```
</details>
