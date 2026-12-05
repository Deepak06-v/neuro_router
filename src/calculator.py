"""Safe AST-based arithmetic calculator (strictly no eval or exec)."""

from __future__ import annotations

import ast
import json
import operator
import re
from dataclasses import dataclass
from typing import Any

from src.llm_client import GroqLLMClient

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_PURE_EXPR_RE = re.compile(r"^[\d\s\+\-\*/%\(\)\.,]+$")
_INLINE_EXPR_RE = re.compile(r"(\(?\d+(?:\.\d+)?(?:\s*[\+\-\*/%]\s*\(?\d+(?:\.\d+)?\)?)+)")

EXPRESSION_EXTRACTOR_PROMPT = """Extract a single pure arithmetic expression to answer the student's calculation question.
Use ONLY numbers and operators (+, -, *, /, //, %, **, parentheses).
If policy rules (such as grace periods, caps, percentages, or grade point values) are provided in the context, apply them accurately in the formula.
Note: When a problem asks how many additional consecutive items/classes/points are needed to raise a current ratio or percentage to a target rate, remember that adding x items increases BOTH the numerator and the denominator: solve (current + x) / (total + x) = target_rate before writing the arithmetic expression.
Return ONLY valid JSON:
{"expression": "<math expression or null if insufficient numbers>", "explanation": "<1 short sentence>"}
"""


class UnsafeExpressionError(ValueError):
    """Raised when an expression contains disallowed syntax or unsafe values."""


def safe_eval_expr(expression: str) -> float:
    """Safely evaluate a basic arithmetic expression using Python's AST (no eval)."""
    cleaned = expression.strip().replace(",", "")
    if not cleaned:
        raise UnsafeExpressionError("Empty arithmetic expression.")
    if len(cleaned) > 200:
        raise UnsafeExpressionError("Expression exceeds maximum length (200 chars).")

    try:
        tree = ast.parse(cleaned, mode="eval")
    except SyntaxError as exc:
        raise UnsafeExpressionError(f"Invalid arithmetic syntax: {exc}") from exc

    def _eval_node(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval_node(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise UnsafeExpressionError("Only numeric constants are allowed.")
            return float(node.value)
        if isinstance(node, ast.UnaryOp):
            op_fn = _UNARY_OPS.get(type(node.op))
            if op_fn is None:
                raise UnsafeExpressionError(f"Disallowed unary operator: {type(node.op).__name__}")
            return float(op_fn(_eval_node(node.operand)))
        if isinstance(node, ast.BinOp):
            op_fn = _BIN_OPS.get(type(node.op))
            if op_fn is None:
                raise UnsafeExpressionError(f"Disallowed operator: {type(node.op).__name__}")
            left = _eval_node(node.left)
            right = _eval_node(node.right)
            if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
                raise UnsafeExpressionError("Division by zero.")
            if isinstance(node.op, ast.Pow):
                if abs(right) > 100 or (abs(left) > 1e6 and abs(right) > 6):
                    raise UnsafeExpressionError("Exponent exceeds safe bounds.")
            return float(op_fn(left, right))
        raise UnsafeExpressionError(f"Disallowed expression node: {type(node).__name__}")

    result = _eval_node(tree)
    return round(result, 6)


def _format_number(val: float) -> str:
    if val.is_integer():
        return str(int(val))
    return f"{val:.4f}".rstrip("0").rstrip(".")


@dataclass
class CalculationOutput:
    ok: bool
    expression: str | None
    value: float | None
    formatted: str
    explanation: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    retry_wait_ms: float = 0.0


class SafeCalculator:
    """Evaluates direct arithmetic or extracts word-problem formulas safely via AST."""

    def __init__(self, llm_client: GroqLLMClient | None = None) -> None:
        self.llm_client = llm_client

    def compute(
        self,
        query: str,
        retrieval_docs: list[dict[str, Any]] | None = None,
    ) -> CalculationOutput:
        stripped = query.strip()

        # Fast-path 1: pure math expression input (zero LLM calls).
        if _PURE_EXPR_RE.match(stripped) and any(op in stripped for op in "+-*/%"):
            try:
                val = safe_eval_expr(stripped)
                fmt = _format_number(val)
                return CalculationOutput(
                    ok=True,
                    expression=stripped,
                    value=val,
                    formatted=f"{stripped} = {fmt}",
                    explanation="Evaluated pure arithmetic directly via safe AST.",
                )
            except UnsafeExpressionError as exc:
                return CalculationOutput(
                    ok=False,
                    expression=stripped,
                    value=None,
                    formatted=f"Calculation error: {exc}",
                    explanation=str(exc),
                )

        # Path 2: use small LLM to map word problem + policy rules into a pure math expression.
        llm_prompt_tokens = 0
        llm_completion_tokens = 0
        llm_tokens = 0
        llm_cost_usd = 0.0
        llm_latency_ms = 0.0
        llm_retry_wait_ms = 0.0
        if self.llm_client is not None:
            context_lines = [f"Question: {query}"]
            if retrieval_docs:
                snippets = "\n".join(
                    f"- {d.get('title', 'Policy')}: {d.get('text', '')}"
                    for d in retrieval_docs[:3]
                )
                context_lines.append(f"Policy context:\n{snippets}")

            resp = self.llm_client.chat(
                "small",
                [
                    {"role": "system", "content": EXPRESSION_EXTRACTOR_PROMPT},
                    {"role": "user", "content": "\n\n".join(context_lines)},
                ],
                temperature=0.0,
                max_completion_tokens=700,
                reasoning_effort="medium",
                response_format={"type": "json_object"},
            )
            llm_prompt_tokens = resp.prompt_tokens
            llm_completion_tokens = resp.completion_tokens
            llm_tokens = resp.total_tokens
            llm_cost_usd = resp.cost_usd
            llm_latency_ms = resp.latency_ms
            llm_retry_wait_ms = resp.retry_wait_ms
            if resp.ok and resp.text:
                try:
                    data = json.loads(resp.text)
                    expr = data.get("expression")
                    expl = str(data.get("explanation", "")).strip()
                    if isinstance(expr, str) and expr.strip():
                        val = safe_eval_expr(expr)
                        fmt = _format_number(val)
                        return CalculationOutput(
                            ok=True,
                            expression=expr.strip(),
                            value=val,
                            formatted=f"{expr.strip()} = {fmt}" + (f" ({expl})" if expl else ""),
                            explanation=expl or "Extracted formula and computed via safe AST.",
                            prompt_tokens=llm_prompt_tokens,
                            completion_tokens=llm_completion_tokens,
                            tokens=llm_tokens,
                            cost_usd=llm_cost_usd,
                            latency_ms=llm_latency_ms,
                            retry_wait_ms=llm_retry_wait_ms,
                        )
                except Exception:  # noqa: BLE001
                    pass

        # Fallback: extract an inline arithmetic expression if one is present.
        match = _INLINE_EXPR_RE.search(stripped)
        if match:
            expr = match.group(1)
            try:
                val = safe_eval_expr(expr)
                fmt = _format_number(val)
                return CalculationOutput(
                    ok=True,
                    expression=expr,
                    value=val,
                    formatted=f"{expr} = {fmt}",
                    explanation="Evaluated inline arithmetic expression via safe AST.",
                    prompt_tokens=llm_prompt_tokens,
                    completion_tokens=llm_completion_tokens,
                    tokens=llm_tokens,
                    cost_usd=llm_cost_usd,
                    latency_ms=llm_latency_ms,
                    retry_wait_ms=llm_retry_wait_ms,
                )
            except UnsafeExpressionError as exc:
                return CalculationOutput(
                    ok=False,
                    expression=expr,
                    value=None,
                    formatted=f"Calculation error: {exc}",
                    explanation=str(exc),
                    prompt_tokens=llm_prompt_tokens,
                    completion_tokens=llm_completion_tokens,
                    tokens=llm_tokens,
                    cost_usd=llm_cost_usd,
                    latency_ms=llm_latency_ms,
                    retry_wait_ms=llm_retry_wait_ms,
                )

        return CalculationOutput(
            ok=False,
            expression=None,
            value=None,
            formatted="No evaluable arithmetic expression found.",
            explanation="Could not extract a numeric formula.",
            prompt_tokens=llm_prompt_tokens,
            completion_tokens=llm_completion_tokens,
            tokens=llm_tokens,
            cost_usd=llm_cost_usd,
            latency_ms=llm_latency_ms,
            retry_wait_ms=llm_retry_wait_ms,
        )


def make_calculate_handler(calculator: SafeCalculator):
    """Create a GraphExecutor tool handler for the 'calculate' node."""

    def _handle(context: dict[str, Any]) -> dict[str, Any]:
        out = calculator.compute(context["query"], context.get("retrieval_docs"))
        if out.ok and out.value is not None:
            context["calc_result"] = out.formatted
            context["calc_value"] = out.value
        else:
            context["calc_result"] = None
            context["calc_value"] = None
        return {
            "component": "safe_ast_calculator",
            "prompt_tokens": out.prompt_tokens,
            "completion_tokens": out.completion_tokens,
            "total_tokens": out.tokens,
            "cost_usd": out.cost_usd,
            "latency_ms": out.latency_ms,
            "retry_wait_ms": out.retry_wait_ms,
            "summary": out.formatted,
        }

    return _handle
