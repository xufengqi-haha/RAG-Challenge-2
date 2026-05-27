"""统一 LLM 客户端 — 仅对接 DeepSeek API (OpenAI 兼容协议)"""
import os
import json
from typing import Optional, Type
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel
from tenacity import retry, stop_after_attempt, wait_fixed

load_dotenv()

DEFAULT_MODEL = "deepseek-chat"
REASONER_MODEL = "deepseek-reasoner"


class LLMClient:
    """DeepSeek 统一调用入口，同时支持普通对话与结构化输出"""

    def __init__(self, model: str = DEFAULT_MODEL):
        self._client = OpenAI(
            api_key=os.getenv("DEEPSEEK_API_KEY"),
            base_url="https://api.deepseek.com",
            timeout=120,
            max_retries=2,
        )
        self.model = model
        self.last_usage = {}  # 记录最近一次调用的 token 用量

    @retry(wait=wait_fixed(10), stop=stop_after_attempt(3))
    def chat(
        self,
        system_content: str = "You are a helpful assistant.",
        user_content: str = "",
        temperature: float = 0.3,
        model: Optional[str] = None,
    ) -> str:
        """普通文本对话，返回字符串"""
        m = model or self.model
        resp = self._client.chat.completions.create(
            model=m,
            temperature=temperature,
            messages=[
                {"role": "system", "content": system_content},
                {"role": "user", "content": user_content},
            ],
        )
        self.last_usage = {
            "model": resp.model,
            "input_tokens": resp.usage.prompt_tokens,
            "output_tokens": resp.usage.completion_tokens,
        }
        return resp.choices[0].message.content

    @retry(wait=wait_fixed(10), stop=stop_after_attempt(3))
    def chat_structured(
        self,
        response_format: Type[BaseModel],
        system_content: str = "You are a helpful assistant.",
        user_content: str = "",
        temperature: float = 0.1,
        model: Optional[str] = None,
    ) -> dict:
        """结构化输出——利用 DeepSeek 的 JSON mode + Pydantic schema 约束。

        DeepSeek 的 structured output 通过 response_format 传递 JSON Schema：
        - 使用 chat.completions.parse() (OpenAI SDK >=1.51) 或
        - 手动构造 JSON Schema + chat.completions.create()

        DeepSeek 不完全支持 beta.chat.completions.parse，但支持
        response_format={"type": "json_object"} + 在 system prompt 中描述 schema。
        这里采用手动 JSON mode，更稳定。
        """
        m = model or self.model
        schema_json = response_format.model_json_schema()
        schema_str = json.dumps(schema_json, ensure_ascii=False, indent=2)

        full_system = (
            system_content
            + "\n\n你必须严格按以下JSON Schema输出，字段顺序需保持一致：\n```json\n"
            + schema_str
            + "\n```\n你的回答只能是合法JSON，不要加任何前言、注释或三引号。"
        )

        resp = self._client.chat.completions.create(
            model=m,
            temperature=temperature,
            messages=[
                {"role": "system", "content": full_system},
                {"role": "user", "content": user_content},
            ],
            response_format={"type": "json_object"},
        )
        self.last_usage = {
            "model": resp.model,
            "input_tokens": resp.usage.prompt_tokens,
            "output_tokens": resp.usage.completion_tokens,
        }
        raw = resp.choices[0].message.content
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            # 尝试用 json_repair 修复
            from json_repair import repair_json
            repaired = repair_json(raw)
            return json.loads(repaired)

    def get_answer_from_rag_context(self, question: str, rag_context, schema: str, model: Optional[str] = None) -> dict:
        """RAG 问答的统一入口——根据问题类型选 prompt + schema，返回结构化答案。

        schema 取值: name | number | boolean | names | comparative
        """
        from src import prompts as p

        m = model or self.model

        if schema == "name":
            system = p.AnswerWithRAGContextNamePrompt.system_prompt_with_schema
            response_fmt = p.AnswerWithRAGContextNamePrompt.AnswerSchema
            user = p.AnswerWithRAGContextNamePrompt.user_prompt
        elif schema == "number":
            system = p.AnswerWithRAGContextNumberPrompt.system_prompt_with_schema
            response_fmt = p.AnswerWithRAGContextNumberPrompt.AnswerSchema
            user = p.AnswerWithRAGContextNumberPrompt.user_prompt
        elif schema == "boolean":
            system = p.AnswerWithRAGContextBooleanPrompt.system_prompt_with_schema
            response_fmt = p.AnswerWithRAGContextBooleanPrompt.AnswerSchema
            user = p.AnswerWithRAGContextBooleanPrompt.user_prompt
        elif schema == "names":
            system = p.AnswerWithRAGContextNamesPrompt.system_prompt_with_schema
            response_fmt = p.AnswerWithRAGContextNamesPrompt.AnswerSchema
            user = p.AnswerWithRAGContextNamesPrompt.user_prompt
        elif schema == "comparative":
            system = p.ComparativeAnswerPrompt.system_prompt_with_schema
            response_fmt = p.ComparativeAnswerPrompt.AnswerSchema
            user = p.ComparativeAnswerPrompt.user_prompt
        else:
            raise ValueError(f"不支持的问题类型: {schema}")

        answer = self.chat_structured(
            response_format=response_fmt,
            system_content=system,
            user_content=user.format(context=rag_context, question=question),
            model=m,
        )
        if "step_by_step_analysis" not in answer:
            answer.setdefault("step_by_step_analysis", "")
            answer.setdefault("reasoning_summary", "")
            answer.setdefault("relevant_pages", [])
        return answer

    def rephrase_comparative(self, question: str, companies: list[str]) -> dict[str, str]:
        """将多公司比较问题拆解为单公司问题"""
        from src import prompts as p

        answer = self.chat_structured(
            response_format=p.RephrasedQuestionsPrompt.RephrasedQuestions,
            system_content=p.RephrasedQuestionsPrompt.system_prompt_with_schema,
            user_content=p.RephrasedQuestionsPrompt.user_prompt.format(
                question=question,
                companies=", ".join(f'"{c}"' for c in companies),
            ),
        )
        return {item["company_name"]: item["question"] for item in answer.get("questions", [])}

    def rerank_single(self, query: str, doc_text: str) -> dict:
        """单文档相关性评分"""
        from src import prompts as p

        return self.chat_structured(
            response_format=p.RetrievalRankingSingleBlock,
            system_content=p.RerankingPrompt.system_prompt_rerank_single_block,
            user_content=f'Here is the query:\n"{query}"\n\nHere is the retrieved text block:\n"""\n{doc_text}\n"""\n',
            temperature=0,
        )

    def rerank_batch(self, query: str, doc_texts: list[str]) -> dict:
        """批量文档相关性评分"""
        from src import prompts as p

        blocks = "\n\n---\n\n".join(
            [f'Block {i+1}:\n\n"""\n{t}\n"""' for i, t in enumerate(doc_texts)]
        )
        return self.chat_structured(
            response_format=p.RetrievalRankingMultipleBlocks,
            system_content=p.RerankingPrompt.system_prompt_rerank_multiple_blocks,
            user_content=f'Here is the query: "{query}"\n\nHere are the retrieved text blocks:\n{blocks}\n\nYou should provide exactly {len(doc_texts)} rankings, in order.',
            temperature=0,
        )
