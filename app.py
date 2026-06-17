"""LangChain ReAct 智能体可视化界面（Streamlit）"""

import streamlit as st

from agent_demo import ask_with_trace, build_agent

st.set_page_config(
    page_title="ReAct 智能体 Demo",
    page_icon="🧮",
    layout="wide",
)

st.markdown(
    """
    <style>
    .react-card {
        border-radius: 10px;
        padding: 14px 16px;
        margin-bottom: 12px;
        border-left: 4px solid #888;
        background: rgba(128, 128, 128, 0.08);
    }
    .react-action { border-left-color: #ff9800; }
    .react-observation { border-left-color: #4caf50; }
    .react-answer { border-left-color: #2196f3; }
    .react-label {
        font-size: 0.85rem;
        font-weight: 600;
        opacity: 0.75;
        margin-bottom: 6px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

EXAMPLE_QUESTIONS = [
    "23 * 47 等于多少？",
    "一个班有 35 人，每人交 12.5 元班费，一共收多少？",
    "(128 + 256) / 16 的结果是多少？",
    "100 的 15% 是多少？",
]


def render_react_step(step: dict) -> None:
    if step["type"] == "action":
        st.markdown(
            f"""
            <div class="react-card react-action">
                <div class="react-label">步骤 {step['step']} · Action（调用工具）</div>
                <div><b>{step['tool']}</b>({step['args']})</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    elif step["type"] == "observation":
        st.markdown(
            f"""
            <div class="react-card react-observation">
                <div class="react-label">Observation（工具返回）</div>
                <div>{step['content']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    elif step["type"] == "answer":
        st.markdown(
            f"""
            <div class="react-card react-answer">
                <div class="react-label">Answer（最终回答）</div>
                <div>{step['content']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_flow_diagram(steps: list[dict]) -> None:
    if not steps:
        st.info("暂无 ReAct 步骤")
        return

    nodes = ["用户提问"]
    for step in steps:
        if step["type"] == "action":
            nodes.append(f"调用 {step['tool']}")
        elif step["type"] == "observation":
            nodes.append("读取结果")
        elif step["type"] == "answer":
            nodes.append("生成回答")

    mermaid = "graph LR\n"
    for index, label in enumerate(nodes):
        safe_label = label.replace('"', "'")
        mermaid += f'    n{index}["{safe_label}"]\n'
    for index in range(len(nodes) - 1):
        mermaid += f"    n{index} --> n{index + 1}\n"

    st.markdown(f"```mermaid\n{mermaid}```")


def init_session_state() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "traces" not in st.session_state:
        st.session_state.traces = []
    if "agent" not in st.session_state:
        st.session_state.agent = None


def get_agent():
    if st.session_state.agent is None:
        st.session_state.agent = build_agent()
    return st.session_state.agent


init_session_state()

st.title("🧮 LangChain ReAct 智能体 Demo")
st.caption("遇到数学计算会自动调用 calculator 工具，右侧实时展示 ReAct 推理过程")

with st.sidebar:
    st.header("示例问题")
    for example in EXAMPLE_QUESTIONS:
        if st.button(example, use_container_width=True, key=f"example_{example}"):
            st.session_state.pending_question = example

    st.divider()
    st.markdown("**ReAct 循环**")
    st.markdown(
        """
        1. **Reason** — 模型理解问题  
        2. **Act** — 调用 calculator  
        3. **Observe** — 读取计算结果  
        4. **Answer** — 生成最终回答
        """
    )

    if st.button("清空对话", use_container_width=True):
        st.session_state.messages = []
        st.session_state.traces = []
        st.rerun()

col_chat, col_trace = st.columns([1, 1], gap="large")

with col_chat:
    st.subheader("💬 对话")
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

with col_trace:
    st.subheader("🔍 ReAct 过程")
    if st.session_state.traces:
        latest_trace = st.session_state.traces[-1]
        st.markdown(f"**问题：** {latest_trace['question']}")
        render_flow_diagram(latest_trace["steps"])
        st.divider()
        for step in latest_trace["steps"]:
            render_react_step(step)
    else:
        st.info("发送问题后，这里会展示工具调用过程")

question = st.chat_input("输入数学问题，例如：23 * 47 等于多少？")

if "pending_question" in st.session_state:
    question = st.session_state.pop("pending_question")

if question:
    st.session_state.messages.append({"role": "user", "content": question})

    with col_chat:
        with st.chat_message("user"):
            st.markdown(question)

    try:
        agent = get_agent()
        with st.spinner("智能体思考中..."):
            answer, steps, _ = ask_with_trace(agent, question)

        st.session_state.messages.append({"role": "assistant", "content": answer})
        st.session_state.traces.append({"question": question, "steps": steps})
        st.rerun()

    except Exception as exc:
        st.error(f"运行失败：{exc}")
        st.session_state.messages.pop()
