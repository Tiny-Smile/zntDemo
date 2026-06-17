"""
LangChain 极简智能体 Demo（ReAct 工具调用）

遇到数学计算时，智能体会自动调用 calculator 工具，无需手动计算。
"""

import ast
import operator
import os
import re
from typing import Any

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_openai import ChatOpenAI

load_dotenv()

# 仅允许基础四则运算，避免 eval 安全风险
_ALLOWED_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _safe_eval(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_OPS:
        return _ALLOWED_OPS[type(node.op)](_safe_eval(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_OPS:
        return _ALLOWED_OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    raise ValueError(f"不支持的表达式: {ast.dump(node)}")


def _calculate(expression: str) -> str:
    cleaned = expression.strip().replace("^", "**")
    cleaned = re.sub(r"\s+", "", cleaned)
    if not cleaned:
        raise ValueError("表达式不能为空")

    tree = ast.parse(cleaned, mode="eval")
    result = _safe_eval(tree.body)

    if isinstance(result, float) and result.is_integer():
        result = int(result)
    return str(result)


@tool
def calculator(expression: str) -> str:
    """执行数学计算。支持 +、-、*、/、//、%、** 和括号。"""
    try:
        return _calculate(expression)
    except Exception as exc:
        return f"计算失败: {exc}"


def build_agent():
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("请先在 .env 中设置 OPENAI_API_KEY（可参考 .env.example）")

    model_name = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    base_url = os.getenv("OPENAI_BASE_URL")

    model_kwargs = {"model": model_name, "api_key": api_key, "temperature": 0}
    if base_url:
        model_kwargs["base_url"] = base_url

    model = ChatOpenAI(**model_kwargs)

    return create_agent(
        model=model,
        tools=[calculator],
        system_prompt=(
            "你是一个数学助手。"
            "遇到任何数学计算，必须调用 calculator 工具，不要心算。"
            "拿到工具结果后，用中文简洁回答用户。"
        ),
    )


def extract_react_steps(messages: list[BaseMessage]) -> list[dict[str, Any]]:
    """将消息列表解析为 ReAct 步骤，供 CLI 与可视化界面使用。"""
    steps: list[dict[str, Any]] = []
    step_num = 0

    for message in messages:
        if isinstance(message, AIMessage):
            if message.tool_calls:
                step_num += 1
                for tool_call in message.tool_calls:
                    steps.append(
                        {
                            "type": "action",
                            "step": step_num,
                            "tool": tool_call["name"],
                            "args": tool_call["args"],
                        }
                    )
            elif message.content:
                steps.append({"type": "answer", "content": message.content})
        elif isinstance(message, ToolMessage):
            steps.append({"type": "observation", "content": message.content})

    return steps


def extract_final_answer(messages: list[BaseMessage]) -> str:
    for message in reversed(messages):
        if isinstance(message, AIMessage) and message.content and not message.tool_calls:
            return message.content
    return "未获得有效回答。"


def print_react_trace(messages: list[BaseMessage]) -> None:
    """打印 ReAct 循环：思考 -> 调用工具 -> 观察结果 -> 最终回答。"""
    for step in extract_react_steps(messages):
        if step["type"] == "action":
            print(f"\n[步骤 {step['step']}] 调用工具: {step['tool']}")
            print(f"  参数: {step['args']}")
        elif step["type"] == "observation":
            print(f"[观察] {step['content']}")
        elif step["type"] == "answer":
            print(f"\n[智能体] {step['content']}")


def ask(agent, question: str) -> str:
    answer, _, messages = ask_with_trace(agent, question)
    print(f"\n[用户] {question}")
    print_react_trace(messages)
    return answer


def ask_with_trace(agent, question: str) -> tuple[str, list[dict[str, Any]], list[BaseMessage]]:
    result = agent.invoke({"messages": [HumanMessage(content=question)]})
    messages = result["messages"]
    steps = extract_react_steps(messages)
    answer = extract_final_answer(messages)
    return answer, steps, messages


def main() -> None:
    agent = build_agent()

    demo_questions = [
        "23 * 47 等于多少？",
        "一个班有 35 人，每人交 12.5 元班费，一共收多少？",
        "(128 + 256) / 16 的结果是多少？",
    ]

    print("=" * 56)
    print(" LangChain ReAct 智能体 Demo（自动调用计算器）")
    print("=" * 56)

    for question in demo_questions:
        print("\n" + "-" * 56)
        answer = ask(agent, question)
        print(f"\n>>> 最终答案: {answer}")

    print("\n" + "=" * 56)
    print("Demo 完成。运行 streamlit run app.py 可打开可视化界面。")


if __name__ == "__main__":
    main()
