"""Agent 工具集：知识检索 / 课表查询 / 计算器 / 转人工。

工具是真的会执行的（不是给模型看的假 schema）：
- search_campus_kb：走完整混合检索，返回命中的条款与来源；
- get_class_schedule：定位选课、补退选、考试周相关条款；
- calculate：AST 白名单求值，只允许数字与 + - * / ( )，不做 eval；
- escalate_to_staff：返回对应部门的官方渠道，并置转人工标记。
"""

from __future__ import annotations

import ast
import operator
from dataclasses import dataclass
from typing import Any, Callable

from ..rag.retriever import RetrievalResult, retrieve

ALLOWED_OPS: dict[type, Callable[..., Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.USub: operator.neg,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

TOOL_SPECS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_campus_kb",
            "description": "检索校园已审核知识库，获取课程、宿舍、食堂、医保、学费、就业、网络、国际交流等具体条款。回答任何学校事实前都应先调用。",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "检索关键词，尽量包含问题里的实体，如「研究生宿舍 费用」"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_class_schedule",
            "description": "查询选课时间、补退选时间、考试周安排等教务时间节点。",
            "parameters": {
                "type": "object",
                "properties": {"topic": {"type": "string", "description": "想查的时间节点，如「选课」「补退选」「考试周」"}},
                "required": ["topic"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "做四则运算，用于学费差额、学分差值、报销金额等计算。",
            "parameters": {
                "type": "object",
                "properties": {"expression": {"type": "string", "description": "只含数字与 + - * / ( ) 的表达式，如 3500-2000"}},
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "escalate_to_staff",
            "description": "当问题需要人工处理（投诉、个案申诉、政策解释争议）时，给出对应部门与官方渠道。",
            "parameters": {
                "type": "object",
                "properties": {"topic": {"type": "string", "description": "需要转人工的事项，如「学费逾期」「心理咨询」"}},
                "required": ["topic"],
            },
        },
    },
]

DEPARTMENTS: dict[str, str] = {
    "教务": "教务处（求真楼 108 室相邻办公区），选课与成绩问题可先在教务处系统提交工单。",
    "学费": "财务处（求真楼 108 室），逾期缴费需现场办理。",
    "心理": "心理健康教育中心（学生活动中心 305 室），预约电话 010-6449-2160。",
    "就业": "就业指导中心（求真楼 2 层），简历门诊每周三 14:00-17:00。",
    "网络": "网络中心（图书馆 3 层），服务电话 010-6449-2150。",
    "后勤": "后勤服务中心，报修电话 010-6449-2130。",
    "保卫": "保卫处 24 小时值班电话 010-6449-2110。",
}


@dataclass
class ToolOutcome:
    name: str
    args: dict[str, Any]
    ok: bool
    output: str
    retrieval: RetrievalResult | None = None
    escalated: bool = False

    def to_event(self) -> dict[str, Any]:
        return {"name": self.name, "args": self.args, "ok": self.ok, "output": self.output[:400]}


def safe_calc(expression: str) -> tuple[bool, str]:
    expression = (expression or "").strip()
    if not expression or len(expression) > 80:
        return False, "表达式为空或过长"
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError:
        return False, "表达式语法错误"

    def ev(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float)):
                return float(node.value)
            raise ValueError("只允许数字")
        if isinstance(node, ast.BinOp) and type(node.op) in ALLOWED_OPS:
            return ALLOWED_OPS[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in ALLOWED_OPS:
            return ALLOWED_OPS[type(node.op)](ev(node.operand))
        raise ValueError("包含不允许的运算")

    try:
        value = ev(tree)
    except (ValueError, ZeroDivisionError) as exc:
        return False, f"无法计算：{exc}"
    text = f"{value:.2f}".rstrip("0").rstrip(".") if isinstance(value, float) else str(value)
    return True, text


def search_campus_kb(query: str) -> ToolOutcome:
    result = retrieve(query)
    if not result.chunks:
        return ToolOutcome("search_campus_kb", {"query": query}, False, "未检索到相关条款", result)
    bullets = []
    for chunk in result.chunks[:3]:
        bullets.append(f"- 《{chunk.title}》" + chunk.text.replace("\n", " ")[:260])
    return ToolOutcome("search_campus_kb", {"query": query}, True, "\n".join(bullets), result)


def get_class_schedule(topic: str) -> ToolOutcome:
    query = f"{topic} 选课时间 补退选 考试周 课程安排"
    result = retrieve(query)
    text = "\n".join(f"- {c.title}：{c.text[:200]}" for c in result.chunks[:2]) or "未检索到教务时间节点"
    return ToolOutcome("get_class_schedule", {"topic": topic}, bool(result.chunks), text, result)


def calculate(expression: str) -> ToolOutcome:
    ok, output = safe_calc(expression)
    return ToolOutcome("calculate", {"expression": expression}, ok, output)


def escalate_to_staff(topic: str) -> ToolOutcome:
    for key, info in DEPARTMENTS.items():
        if key in topic:
            return ToolOutcome("escalate_to_staff", {"topic": topic}, True, info, escalated=True)
    return ToolOutcome(
        "escalate_to_staff",
        {"topic": topic},
        True,
        "建议先联系教务处（选课与成绩）或学生工作处（奖助与生活）咨询；紧急情况可拨打保卫处 010-6449-2110。",
        escalated=True,
    )


REGISTRY: dict[str, Callable[..., ToolOutcome]] = {
    "search_campus_kb": search_campus_kb,
    "get_class_schedule": get_class_schedule,
    "calculate": calculate,
    "escalate_to_staff": escalate_to_staff,
}


def run_tool(name: str, args: dict[str, Any]) -> ToolOutcome:
    fn = REGISTRY.get(name)
    if fn is None:
        return ToolOutcome(name, args, False, f"未知工具：{name}")
    try:
        return fn(**args)
    except TypeError as exc:
        return ToolOutcome(name, args, False, f"参数不合法：{exc}")
    except Exception as exc:  # noqa: BLE001 - 工具失败不能拖垮整个请求
        return ToolOutcome(name, args, False, f"工具执行异常：{type(exc).__name__}")
