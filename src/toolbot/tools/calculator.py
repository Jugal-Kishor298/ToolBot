"""Safe AST-based calculator tool with exponent and size guards."""

from __future__ import annotations

import ast
import math
import operator
from typing import Any

from toolbot.schemas import ToolResult

MAX_EXPR_LEN = 200
MAX_AST_DEPTH = 20
MAX_EXPONENT = 1000
MAX_INT_BITS = 4096

_BIN_OPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS: dict[type[ast.unaryop], Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


class CalculatorError(Exception):
    """Raised when an arithmetic expression is invalid or unsafe."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def _ast_depth(node: ast.AST) -> int:
    children = list(ast.iter_child_nodes(node))
    if not children:
        return 1
    return 1 + max(_ast_depth(child) for child in children)


def _check_number(val: int | float) -> int | float:
    if isinstance(val, bool) or isinstance(val, complex):
        raise CalculatorError("INVALID_TYPE", "Booleans and complex numbers are not allowed.")
    if isinstance(val, int):
        if val.bit_length() > MAX_INT_BITS:
            raise CalculatorError(
                "NUMBER_TOO_LARGE",
                f"Integer exceeds {MAX_INT_BITS}-bit limit.",
            )
    elif isinstance(val, float):
        if not math.isfinite(val):
            raise CalculatorError("NON_FINITE_RESULT", "Result is not finite (inf or nan).")
    else:
        raise CalculatorError("INVALID_TYPE", f"Unsupported value type: {type(val).__name__}")
    return val


def _eval_node(node: ast.AST) -> int | float:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)

    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise CalculatorError("INVALID_LITERAL", "Only numeric literals are allowed.")
        return _check_number(node.value)

    if isinstance(node, ast.UnaryOp):
        op_fn = _UNARY_OPS.get(type(node.op))
        if op_fn is None:
            raise CalculatorError("UNSUPPORTED_OP", f"Unsupported unary operator: {type(node.op).__name__}")
        return _check_number(op_fn(_eval_node(node.operand)))

    if isinstance(node, ast.BinOp):
        op_fn = _BIN_OPS.get(type(node.op))
        if op_fn is None:
            raise CalculatorError("UNSUPPORTED_OP", f"Unsupported operator: {type(node.op).__name__}")

        left = _eval_node(node.left)
        right = _eval_node(node.right)

        if isinstance(node.op, (ast.Div, ast.Mod)) and right == 0:
            raise CalculatorError("DIVISION_BY_ZERO", "Division or modulo by zero.")

        if isinstance(node.op, ast.Pow):
            if abs(right) > MAX_EXPONENT:
                raise CalculatorError(
                    "EXPONENT_TOO_LARGE",
                    f"Exponent {right} exceeds limit of |{MAX_EXPONENT}|.",
                )
            if isinstance(left, int) and left not in (-1, 0, 1) and isinstance(right, int) and right > 0:
                estimated_bits = right * left.bit_length()
                if estimated_bits > MAX_INT_BITS:
                    raise CalculatorError(
                        "NUMBER_TOO_LARGE",
                        f"Exponentiation result would exceed {MAX_INT_BITS}-bit limit.",
                    )

        try:
            result = op_fn(left, right)
        except OverflowError as exc:
            raise CalculatorError("OVERFLOW", "Arithmetic overflow.") from exc
        except ZeroDivisionError as exc:
            raise CalculatorError("DIVISION_BY_ZERO", "Division or modulo by zero.") from exc

        return _check_number(result)

    raise CalculatorError(
        "DISALLOWED_SYNTAX",
        f"Disallowed syntax element: {type(node).__name__}",
    )


def evaluate_expression(expression: str) -> int | float:
    """Safely parse and evaluate an arithmetic expression string."""
    if not isinstance(expression, str) or not expression.strip():
        raise CalculatorError("EMPTY_EXPRESSION", "Expression must be a non-empty string.")
    if len(expression) > MAX_EXPR_LEN:
        raise CalculatorError("EXPRESSION_TOO_LONG", f"Expression exceeds {MAX_EXPR_LEN} characters.")

    try:
        tree = ast.parse(expression.strip(), mode="eval")
    except SyntaxError as exc:
        raise CalculatorError("SYNTAX_ERROR", f"Invalid expression syntax: {exc.msg}") from exc

    if _ast_depth(tree) > MAX_AST_DEPTH:
        raise CalculatorError("AST_TOO_DEEP", f"Expression exceeds max AST depth of {MAX_AST_DEPTH}.")

    return _eval_node(tree)


def run_calculator(expression: str) -> ToolResult:
    """Execute the calculator tool and return a normalized ToolResult."""
    try:
        value = evaluate_expression(expression)
    except CalculatorError as exc:
        return ToolResult(
            tool="calculator",
            status="error",
            error_code=exc.code,
            content=f"Calculator error ({exc.code}): {exc.message}",
        )

    if isinstance(value, float) and value.is_integer():
        formatted = f"{value:g}"
    else:
        formatted = str(value)

    return ToolResult(
        tool="calculator",
        status="ok",
        content=f"{expression.strip()} = {formatted}",
        metadata={"value": value},
    )
