"""企业知识库智能问答 — Streamlit 前端"""
import sys
from pathlib import Path

# 确保 src 在 path 中
sys.path.insert(0, str(Path(__file__).parent))

import streamlit as st
from src.agent import EnterpriseKnowledgeAgent, AgentResponse

st.set_page_config(page_title="企业知识库智能问答 Agent", page_icon="📚", layout="wide")

# ── 初始化 Agent ──
@st.cache_resource
def get_agent():
    return EnterpriseKnowledgeAgent()

agent = get_agent()

# ── 侧边栏 ──
with st.sidebar:
    st.title("📚 企业知识库 Agent")
    st.markdown("### 关于本系统")
    st.markdown("""
    基于 **RAG + Agent** 的企业年报智能问答系统。

    **核心能力:**
    - 年报知识检索与问答
    - 多公司数据比较分析
    - 答案溯源与页码引用
    - 结构化推理过程展示

    **设计模式:**
    - 路由 Routing
    - 提示链 Prompt Chain
    - 并行化 Parallelization
    - RAG 检索增强
    - 反思 Reflection
    - 工具使用 Tool Use
    """)

    st.divider()
    st.markdown("### 示例问题")
    examples = [
        "南方航空股份有限公司的CEO是谁？",
        "万科企业股份有限公司2022年总资产是多少？",
        "中国平安保险股份有限公司年报是否宣布了分红政策变更？",
        "2022年哪家公司营收更高，'工商银行'还是'建设银行'？",
    ]
    for ex in examples:
        if st.button(ex, use_container_width=True):
            st.session_state.pending_question = ex

    if st.button("🗑️ 清空对话", use_container_width=True):
        st.session_state.messages = []
        agent.reset()
        st.rerun()

# ── 主界面 ──
st.title("📚 企业知识库智能问答 Agent")
st.caption("基于 RAG 的年报问答系统 — 支持自然语言提问、多公司比较、答案溯源")

# 初始化消息历史
if "messages" not in st.session_state:
    st.session_state.messages = []
if "pending_question" not in st.session_state:
    st.session_state.pending_question = None

# 渲染历史消息
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "assistant" and isinstance(msg.get("response"), AgentResponse):
            resp = msg["response"]
            if resp.success:
                st.markdown(f"**答案:** {resp.answer}")
                if resp.reasoning:
                    with st.expander("📝 推理过程"):
                        st.markdown(resp.reasoning)
                if resp.citations:
                    pages = ", ".join(str(c.get("page", "")) for c in resp.citations)
                    st.caption(f"📖 来源页码: {pages}")
            else:
                st.error(f"❌ {resp.error}")
        elif msg["role"] == "assistant":
            st.markdown(msg.get("content", ""))
        else:
            st.markdown(msg["content"])

# 处理待发送的问题
if st.session_state.pending_question:
    prompt = st.session_state.pending_question
    st.session_state.pending_question = None

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Agent 思考中..."):
            response = agent.answer(prompt)

        if response.success:
            st.markdown(f"**答案:** {response.answer}")
            if response.reasoning:
                with st.expander("📝 推理过程"):
                    st.markdown(response.reasoning)
            if response.citations:
                pages = ", ".join(str(c.get("page", "")) for c in response.citations)
                st.caption(f"📖 来源页码: {pages}")
            st.caption(f"🏷️ 问题类型: {response.question_type}")
        else:
            st.error(f"❌ {response.error}")

    st.session_state.messages.append({"role": "assistant", "response": response})
    st.rerun()

# 输入框
if prompt := st.chat_input("输入你的问题，例如：某某公司2022年营收是多少？"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Agent 思考中..."):
            response = agent.answer(prompt)

        if response.success:
            st.markdown(f"**答案:** {response.answer}")
            if response.reasoning:
                with st.expander("📝 推理过程"):
                    st.markdown(response.reasoning)
            if response.citations:
                pages = ", ".join(str(c.get("page", "")) for c in response.citations)
                st.caption(f"📖 来源页码: {pages}")
            st.caption(f"🏷️ 问题类型: {response.question_type}")
        else:
            st.error(f"❌ {response.error}")

    st.session_state.messages.append({"role": "assistant", "response": response})
    st.rerun()
