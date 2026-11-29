"""Abstract Syntax Tree (AST) mathematical expression validator and safe vectorized evaluator (REQ-SEC-002).

Strictly parses incoming formula payloads against a predefined mathematical whitelist of
operators, functions, and market data columns. Rejects any `import`, attribute access,
dunder access, or non-whitelisted call with HTTP 422 (`ASTValidationError`), and never
invokes Python `eval()` or `exec()`.
"""

from __future__ import annotations

import ast
from typing import Any

import numpy as np
import pandas as pd


class ASTValidationError(ValueError):
    """Raised when an incoming formula violates the mathematical AST whitelist (HTTP 422, REQ-SEC-002)."""

    def __init__(self, message: str, status_code: int = 422) -> None:
        super().__init__(f"HTTP {status_code} Unprocessable Entity: {message}")
        self.status_code = status_code


ALLOWED_VARIABLES: frozenset[str] = frozenset(
    {
        "open",
        "high",
        "low",
        "close",
        "volume",
        "vwap",
        "returns",
        "sma_10",
        "sma_20",
        "sma_50",
        "ema_12",
        "ema_26",
        "std_10",
        "std_20",
        "std_50",
        "vol_20",
        "atr_14",
        "rsi_14",
        "mom_20",
        "mom_60",
        "zscore_20",
    }
)

ALLOWED_FUNCTIONS: frozenset[str] = frozenset(
    {
        "sqrt",
        "log",
        "abs",
        "exp",
        "tanh",
        "sign",
        "clip",
        "minimum",
        "maximum",
        "where",
    }
)

ALLOWED_BINOPS = (
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.Pow,
)

ALLOWED_UNARYOPS = (
    ast.UAdd,
    ast.USub,
)


def _validate_ast_node(node: ast.AST) -> None:
    """Recursively verify that every AST node belongs strictly to the mathematical whitelist."""
    if isinstance(node, ast.Expression):
        _validate_ast_node(node.body)
        return

    if isinstance(node, ast.Constant):
        if not isinstance(node.value, (int, float)) or isinstance(node.value, bool):
            raise ASTValidationError(f"Non-numeric constant '{node.value!r}' is forbidden.")
        return

    if isinstance(node, ast.Name):
        if node.id not in ALLOWED_VARIABLES:
            raise ASTValidationError(
                f"Identifier '{node.id}' is not in the mathematical variable whitelist."
            )
        return

    if isinstance(node, ast.BinOp):
        if not isinstance(node.op, ALLOWED_BINOPS):
            raise ASTValidationError(f"Binary operator '{type(node.op).__name__}' is forbidden.")
        _validate_ast_node(node.left)
        _validate_ast_node(node.right)
        return

    if isinstance(node, ast.UnaryOp):
        if not isinstance(node.op, ALLOWED_UNARYOPS):
            raise ASTValidationError(f"Unary operator '{type(node.op).__name__}' is forbidden.")
        _validate_ast_node(node.operand)
        return

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in ALLOWED_FUNCTIONS:
            func_name = ast.dump(node.func)
            raise ASTValidationError(
                f"Function call '{func_name}' is outside the mathematical whitelist."
            )
        if node.keywords:
            raise ASTValidationError("Keyword arguments in function calls are forbidden.")
        for arg in node.args:
            _validate_ast_node(arg)
        return

    raise ASTValidationError(
        f"AST construct '{type(node).__name__}' is forbidden in quantitative formula payloads."
    )


def validate_expression(formula: str) -> bool:
    """Parse `formula` using Python's `ast` module and raise `ASTValidationError` (HTTP 422)
    for any statement or expression outside the predefined mathematical whitelist (REQ-SEC-002).
    """
    if not isinstance(formula, str) or not formula.strip():
        raise ASTValidationError("Formula must be a non-empty string.")

    stripped = formula.strip()
    try:
        tree = ast.parse(stripped, mode="eval")
    except SyntaxError as exc:
        # Check if the payload was a statement such as `import os` that fails `mode="eval"`
        raise ASTValidationError(
            f"Generated alpha logic failed syntax/expression validation: {exc.msg}"
        ) from exc

    _validate_ast_node(tree)
    return True


def _eval_node_safe(node: ast.AST, env: dict[str, Any]) -> Any:
    """Recursively evaluate a validated AST node over NumPy/Pandas arrays without ever invoking eval()/exec()."""
    if isinstance(node, ast.Expression):
        return _eval_node_safe(node.body, env)
    if isinstance(node, ast.Constant):
        return float(node.value)
    if isinstance(node, ast.Name):
        return env[node.id]
    if isinstance(node, ast.UnaryOp):
        val = _eval_node_safe(node.operand, env)
        return +val if isinstance(node.op, ast.UAdd) else -val
    if isinstance(node, ast.BinOp):
        left = _eval_node_safe(node.left, env)
        right = _eval_node_safe(node.right, env)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            return left / np.where(np.abs(right) < 1e-12, 1e-12, right)
        if isinstance(node.op, ast.Pow):
            return np.power(np.clip(np.abs(left), 1e-12, 1e6), np.clip(right, -4.0, 4.0))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fn = node.func.id
        args = [_eval_node_safe(a, env) for a in node.args]
        if fn == "sqrt":
            return np.sqrt(np.maximum(args[0], 0.0))
        if fn == "log":
            return np.log(np.maximum(args[0], 1e-12))
        if fn == "abs":
            return np.abs(args[0])
        if fn == "exp":
            return np.exp(np.clip(args[0], -20.0, 20.0))
        if fn == "tanh":
            return np.tanh(args[0])
        if fn == "sign":
            return np.sign(args[0])
        if fn == "clip":
            return np.clip(args[0], args[1], args[2])
        if fn == "minimum":
            return np.minimum(args[0], args[1])
        if fn == "maximum":
            return np.maximum(args[0], args[1])
    raise ASTValidationError("Invalid AST node encountered during evaluation.")


def evaluate_ast_formula(formula: str, df: pd.DataFrame) -> pd.Series:
    """Validate `formula` via `validate_expression` and evaluate it deterministically over `df`
    without calling Python `eval()` or `exec()` (REQ-SEC-002).
    """
    validate_expression(formula)
    tree = ast.parse(formula.strip(), mode="eval")

    close = df["close"].to_numpy(dtype=np.float64)
    open_arr = df.get("open", df["close"]).to_numpy(dtype=np.float64)
    high = df.get("high", df["close"]).to_numpy(dtype=np.float64)
    low = df.get("low", df["close"]).to_numpy(dtype=np.float64)
    volume = df.get("volume", pd.Series(1.0, index=df.index)).to_numpy(dtype=np.float64)

    close_s = pd.Series(close, index=df.index)
    ret_s = close_s.pct_change().fillna(0.0)
    sma_10 = close_s.rolling(10, min_periods=1).mean().to_numpy(dtype=np.float64)
    sma_20 = close_s.rolling(20, min_periods=1).mean().to_numpy(dtype=np.float64)
    sma_50 = close_s.rolling(50, min_periods=1).mean().to_numpy(dtype=np.float64)
    ema_12 = close_s.ewm(span=12, adjust=False).mean().to_numpy(dtype=np.float64)
    ema_26 = close_s.ewm(span=26, adjust=False).mean().to_numpy(dtype=np.float64)
    std_10 = close_s.rolling(10, min_periods=1).std().bfill().fillna(1.0).replace(0.0, 1.0).to_numpy(dtype=np.float64)
    std_20 = close_s.rolling(20, min_periods=1).std().bfill().fillna(1.0).replace(0.0, 1.0).to_numpy(dtype=np.float64)
    std_50 = close_s.rolling(50, min_periods=1).std().bfill().fillna(1.0).replace(0.0, 1.0).to_numpy(dtype=np.float64)
    vol_20 = ret_s.rolling(20, min_periods=1).std().bfill().fillna(0.01).replace(0.0, 0.01).to_numpy(dtype=np.float64)
    mom_20 = close_s.pct_change(20).fillna(0.0).to_numpy(dtype=np.float64)
    mom_60 = close_s.pct_change(60).fillna(0.0).to_numpy(dtype=np.float64)
    zscore_20 = (close - sma_20) / std_20

    env: dict[str, Any] = {
        "open": open_arr,
        "high": high,
        "low": low,
        "close": close,
        "volume": volume,
        "vwap": 0.5 * (high + low),
        "returns": ret_s.to_numpy(dtype=np.float64),
        "sma_10": sma_10,
        "sma_20": sma_20,
        "sma_50": sma_50,
        "ema_12": ema_12,
        "ema_26": ema_26,
        "std_10": std_10,
        "std_20": std_20,
        "std_50": std_50,
        "vol_20": vol_20,
        "atr_14": np.maximum(high - low, 1e-4),
        "rsi_14": 50.0 + 25.0 * np.tanh(zscore_20),
        "mom_20": mom_20,
        "mom_60": mom_60,
        "zscore_20": zscore_20,
    }

    raw_signal = np.asarray(_eval_node_safe(tree, env), dtype=np.float64)
    raw_signal = np.nan_to_num(raw_signal, nan=0.0, posinf=0.0, neginf=0.0)
    return pd.Series(raw_signal, index=df.index, name="alpha_signal")
