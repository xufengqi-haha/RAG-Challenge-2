"""企业知识库智能问答 Agent — 核心主控
设计模式: 路由(Routing) → 规划(Planning) → 工具调用(Tool Use) → 反思(Reflection) → 输出
"""
import json
import re
import os
from pathlib import Path
from typing import Optional, List, Dict
from concurrent.futures import ThreadPoolExecutor, as_completed

from src.llm_client import LLMClient
from src.retrieval import VectorRetriever, HybridRetriever
from src.tools import ToolRegistry, ToolResult, tool_calculator, tool_read_file


class AgentConfig:
    """Agent 配置"""
    def __init__(self, data_dir: Path):
        self.data_dir = Path(data_dir)
        self.documents_dir = self.data_dir / "databases" / "chunked_reports"
        self.vector_db_dir = self.data_dir / "databases" / "vector_dbs"
        self.use_reranking = bool(os.getenv("AGENT_USE_RERANKING", "true"))
        self.top_n = int(os.getenv("AGENT_TOP_N", "10"))
        self.rerank_sample_size = int(os.getenv("AGENT_RERANK_SAMPLE", "30"))


class AgentResponse:
    """Agent 回答的标准化输出"""
    def __init__(
        self,
        answer,
        reasoning: str = "",
        citations: list = None,
        question_type: str = "",
        tool_calls: list = None,
        error: str = "",
    ):
        self.answer = answer
        self.reasoning = reasoning
        self.citations = citations or []
        self.question_type = question_type
        self.tool_calls = tool_calls or []
        self.error = error
        self.success = not error

    def to_dict(self) -> dict:
        return {
            "answer": self.answer,
            "reasoning": self.reasoning,
            "citations": self.citations,
            "question_type": self.question_type,
            "tool_calls": self.tool_calls,
            "success": self.success,
            "error": self.error,
        }


class EnterpriseKnowledgeAgent:
    """企业年报知识库智能体

    工作流: 路由 → 检索(RAG) → 生成 → 反思 → 输出
    """

    def __init__(self, data_dir: str = None):
        if data_dir is None:
            # 默认使用项目 data/test_set
            data_dir = Path(__file__).parent.parent / "data" / "test_set"
        self.config = AgentConfig(Path(data_dir))
        self.llm = LLMClient()
        self.tools = ToolRegistry()
        self._setup_tools()
        self._conversation_history: List[dict] = []

    def _setup_tools(self):
        self.tools.register(
            "calculator", tool_calculator,
            "安全执行数学表达式，支持 +-*/ 和 sqrt/log/sin/cos 等函数",
            {"expression": "数学表达式字符串"},
        )
        self.tools.register(
            "read_file", tool_read_file,
            "读取本地文件内容（限定行数）",
            {"file_path": "文件路径", "max_lines": "最大读取行数，默认200"},
        )

    def _load_companies(self) -> List[str]:
        """从准备好的知识库中加载所有公司名"""
        names = set()
        doc_dir = self.config.documents_dir
        if not doc_dir.exists():
            return []
        for f in doc_dir.glob("*.json"):
            try:
                with open(f, "r", encoding="utf-8") as fh:
                    doc = json.load(fh)
                cn = doc.get("metainfo", {}).get("company_name", "")
                if cn:
                    names.add(cn)
            except Exception:
                pass
        return sorted(names, key=len, reverse=True)

    # ── 阶段 1: 路由 ──

    def _route(self, question: str) -> dict:
        """判断问题类型，返回路由信息"""
        companies = self._extract_companies(question)
        # 多公司比较问题
        if len(companies) > 1:
            comparison_keywords = ["哪家", "哪一家", "哪个", "哪一", "比较", "最高", "最低", "最多", "最少", "更大", "更小"]
            is_comparative = any(kw in question for kw in comparison_keywords)
            if is_comparative:
                return {"type": "comparative", "companies": companies}
            return {"type": "multi_company", "companies": companies}

        if len(companies) == 1:
            return {"type": "single_company", "company": companies[0]}

        # 无法识别公司名的通用问题
        return {"type": "general", "companies": []}

    def _extract_companies(self, question: str) -> List[str]:
        """从问题中提取公司名"""
        all_companies = self._load_companies()
        found = []
        remaining = question
        for cn in all_companies:
            escaped = re.escape(cn)
            if re.search(rf'{escaped}(?:\W|$)', remaining, re.IGNORECASE):
                found.append(cn)
                remaining = re.sub(rf'{escaped}(?:\W|$)', '', remaining, flags=re.IGNORECASE, count=1)
        # fallback: 引号中的内容
        if not found:
            found = re.findall(r'["“]([^"”]+)["”]', question)
        return found

    # ── 阶段 2 & 3: 工具调用(检索) ──

    def _retrieve_context(self, company_name: str, question: str) -> List[Dict]:
        """为单个公司执行 RAG 检索"""
        docs_dir = self.config.documents_dir
        vec_dir = self.config.vector_db_dir

        if not docs_dir.exists() or not vec_dir.exists():
            return []

        if self.config.use_reranking:
            retriever = HybridRetriever(vec_dir, docs_dir)
            return retriever.retrieve_by_company_name(
                company_name=company_name,
                query=question,
                llm_reranking_sample_size=self.config.rerank_sample_size,
                top_n=self.config.top_n,
                return_parent_pages=True,
            )
        else:
            retriever = VectorRetriever(vec_dir, docs_dir)
            return retriever.retrieve_by_company_name(
                company_name=company_name,
                query=question,
                top_n=self.config.top_n,
                return_parent_pages=True,
            )

    # ── 阶段 4: 生成 + 反思 ──

    def _generate_answer(self, question: str, context_text: str, schema: str) -> dict:
        """调用 LLM 生成结构化答案"""
        try:
            return self.llm.get_answer_from_rag_context(
                question=question,
                rag_context=context_text,
                schema=schema,
            )
        except Exception as e:
            return {"final_answer": "N/A", "error": str(e), "step_by_step_analysis": "", "relevant_pages": []}

    def _reflect(self, question: str, answer: dict, retrieval_results: List[Dict]) -> dict:
        """反思校验：验证 LLM 引用的页码是否真实存在于检索结果中"""
        claimed = answer.get("relevant_pages", []) or []
        retrieved_pages = {r["page"] for r in retrieval_results} if retrieval_results else set()

        valid_pages = [p for p in claimed if p in retrieved_pages]
        removed = set(claimed) - set(valid_pages)
        if removed:
            print(f"[反思] 移除 {len(removed)} 个幻觉页码: {removed}")

        # 如果有效页码不足，从检索结果补充
        if len(valid_pages) < 2 and retrieval_results:
            for r in retrieval_results:
                if r["page"] not in valid_pages:
                    valid_pages.append(r["page"])
                    if len(valid_pages) >= 2:
                        break
        # 最多保留 8 页
        valid_pages = valid_pages[:8]

        answer["relevant_pages"] = valid_pages

        # 如果答案异常，触发自我检查
        if answer.get("final_answer") in (None, "N/A", ""):
            answer["reflection_note"] = "检索上下文可能不足以回答该问题，建议确认知识库是否包含相关信息"
        else:
            answer["reflection_note"] = "答案已通过页码核验"

        return answer

    # ── 公共接口 ──

    def answer(self, question: str, chat_history: List[dict] = None) -> AgentResponse:
        """主入口：接收自然语言问题，返回 AgentResponse"""
        tool_calls_log = []

        # 1. 路由
        route = self._route(question)
        tool_calls_log.append({"tool": "router", "input": question, "output": route})

        if route["type"] in ("general",):
            # 通用问题，直接用 LLM 回答（不使用知识库）
            try:
                raw = self.llm.chat(
                    system_content="你是一个企业知识库助手。回答用户的问题，如果信息不足请如实告知。",
                    user_content=question,
                )
                return AgentResponse(answer=raw, question_type="general", tool_calls=tool_calls_log)
            except Exception as e:
                return AgentResponse(answer="", error=str(e), question_type="general", tool_calls=tool_calls_log)

        # 2. 单公司问题
        if route["type"] == "single_company":
            company = route["company"]
            results = self._retrieve_context(company, question)
            tool_calls_log.append({
                "tool": "rag_retrieval",
                "input": {"company": company, "question": question},
                "output": f"检索到 {len(results)} 条结果",
            })

            if not results:
                return AgentResponse(
                    answer="N/A",
                    reasoning=f"未在 {company} 的知识库中找到相关信息",
                    question_type="single_company",
                    tool_calls=tool_calls_log,
                )

            context = self._format_context(results)
            schema = self._infer_schema(question)
            raw_answer = self._generate_answer(question, context, schema)
            tool_calls_log.append({
                "tool": "llm_generate",
                "input": {"schema": schema},
                "output": raw_answer.get("final_answer"),
            })

            # 反思
            verified = self._reflect(question, raw_answer, results)

            return AgentResponse(
                answer=verified.get("final_answer"),
                reasoning=verified.get("step_by_step_analysis", ""),
                citations=[{"page": p} for p in verified.get("relevant_pages", [])],
                question_type="single_company",
                tool_calls=tool_calls_log,
            )

        # 3. 多公司比较问题
        if route["type"] == "comparative":
            return self._handle_comparative(question, route["companies"], tool_calls_log)

        # fallback
        return AgentResponse(
            answer="无法确定问题类型",
            error=f"不支持的路由类型: {route['type']}",
            question_type=route["type"],
            tool_calls=tool_calls_log,
        )

    def _handle_comparative(self, question: str, companies: List[str], tool_calls_log: list) -> AgentResponse:
        """处理多公司比较问题：拆解 → 并行检索 → 汇总比较"""
        # 拆解为单公司问题
        try:
            rephrased = self.llm.rephrase_comparative(question, companies)
        except Exception as e:
            return AgentResponse(answer="", error=f"问题拆解失败: {str(e)}", question_type="comparative")

        tool_calls_log.append({
            "tool": "rephrase",
            "input": {"companies": companies},
            "output": rephrased,
        })

        # 并行检索每个公司
        individual = {}

        def _process(company):
            sub_q = rephrased.get(company, question)
            results = self._retrieve_context(company, sub_q)
            if not results:
                return company, {"final_answer": "N/A", "error": "无检索结果"}
            ctx = self._format_context(results)
            ans = self._generate_answer(sub_q, ctx, "number")
            return company, ans

        with ThreadPoolExecutor(max_workers=min(len(companies), 5)) as ex:
            futures = {ex.submit(_process, c): c for c in companies}
            for f in as_completed(futures):
                c, ans = f.result()
                individual[c] = ans

        tool_calls_log.append({
            "tool": "parallel_retrieval",
            "input": {"companies": companies},
            "output": {c: a.get("final_answer") for c, a in individual.items()},
        })

        # 汇总比较
        comparative = self._generate_answer(question, json.dumps(individual, ensure_ascii=False), "comparative")
        tool_calls_log.append({
            "tool": "llm_comparative",
            "output": comparative.get("final_answer"),
        })

        return AgentResponse(
            answer=comparative.get("final_answer"),
            reasoning=comparative.get("step_by_step_analysis", ""),
            citations=[],
            question_type="comparative",
            tool_calls=tool_calls_log,
        )

    def _format_context(self, results: List[Dict]) -> str:
        parts = []
        for r in results:
            parts.append(f'[第{r["page"]}页]:\n"""\n{r["text"]}\n"""')
        return "\n\n---\n\n".join(parts)

    def _infer_schema(self, question: str) -> str:
        """根据问题关键词推断答案类型"""
        q = question.lower()
        if any(kw in q for kw in ["是否", "有没有", "会不会", "能不能", "是不是"]):
            return "boolean"
        if any(kw in q for kw in ["多少", "多大", "几年", "金额", "营收", "资产", "利润", "收入", "成本", "费用", "百分比", "占比"]):
            return "number"
        if any(kw in q for kw in ["哪些", "列表", "列出", "名单", "姓名", "名字"]):
            return "names"
        return "name"

    def reset(self):
        """重置对话历史"""
        self._conversation_history = []
