"""工具注册与定义 — Agent 可调用的工具集"""
import json
import re
import math
from pathlib import Path
from typing import Optional


class ToolResult:
    def __init__(self, success: bool, content: str, metadata: dict = None):
        self.success = success
        self.content = content
        self.metadata = metadata or {}


class ToolRegistry:
    """工具注册表，Agent 通过它发现和调用工具"""

    def __init__(self):
        self._tools = {}

    def register(self, name: str, func, description: str, parameters: dict = None):
        self._tools[name] = {
            "func": func,
            "description": description,
            "parameters": parameters or {},
        }

    def list_tools(self) -> str:
        lines = []
        for name, info in self._tools.items():
            params = json.dumps(info["parameters"], ensure_ascii=False)
            lines.append(f"- **{name}**{params}: {info['description']}")
        return "\n".join(lines)

    def execute(self, name: str, **kwargs) -> ToolResult:
        if name not in self._tools:
            return ToolResult(False, f"未知工具: {name}")
        try:
            return self._tools[name]["func"](**kwargs)
        except Exception as e:
            return ToolResult(False, f"工具 '{name}' 执行失败: {str(e)}")


# ── 内置工具实现 ──

def tool_calculator(expression: str) -> ToolResult:
    """安全的数学计算器"""
    # 只允许数字、运算符、括号、空格和常见数学函数
    safe_pattern = r'^[\d\s\+\-\*/\(\)\.\,\%\^eEsqrtpownlogabsinco]+$'
    cleaned = expression.strip()
    if not re.match(safe_pattern, cleaned):
        return ToolResult(False, f"表达式包含不允许的字符: {expression}")
    # 白名单函数映射
    allowed_names = {
        "sqrt": math.sqrt, "pow": math.pow, "log": math.log,
        "abs": abs, "sin": math.sin, "cos": math.cos,
        "pi": math.pi, "e": math.e,
    }
    try:
        result = eval(cleaned, {"__builtins__": {}}, allowed_names)
        return ToolResult(True, str(result))
    except Exception as e:
        return ToolResult(False, f"计算错误: {str(e)}")


def tool_read_file(file_path: str, max_lines: int = 200) -> ToolResult:
    """读取本地文件内容"""
    p = Path(file_path)
    if not p.exists():
        return ToolResult(False, f"文件不存在: {file_path}")
    try:
        with open(p, "r", encoding="utf-8") as f:
            lines = f.readlines()
        content = "".join(lines[:max_lines])
        return ToolResult(True, content, {"total_lines": len(lines), "shown": min(len(lines), max_lines)})
    except Exception as e:
        return ToolResult(False, f"读取文件失败: {str(e)}")
