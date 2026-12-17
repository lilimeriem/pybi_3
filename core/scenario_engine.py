"""Isolated scenario calculations. No operation writes into the active Workspace."""
from __future__ import annotations
import ast, operator, re
import numpy as np
import pandas as pd
from core import filter_engine

_BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv, ast.Pow: operator.pow}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}

def _formula_node(node, frame, variables):
    if isinstance(node, ast.Expression): return _formula_node(node.body, frame, variables)
    if isinstance(node, ast.Constant) and type(node.value) in (int, float): return node.value
    if isinstance(node, ast.Name) and node.id in variables: return pd.to_numeric(frame[variables[node.id]], errors="coerce")
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN:
        left, right = _formula_node(node.left, frame, variables), _formula_node(node.right, frame, variables)
        if isinstance(node.op, ast.Pow) and (not np.isscalar(right) or abs(right) > 4): raise ValueError("Power must be a numeric constant between -4 and 4.")
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            result = _BIN[type(node.op)](left, right)
        if isinstance(result, pd.Series): return result.replace([np.inf, -np.inf], np.nan)
        if not np.isfinite(result): raise ValueError("Formula result is not finite.")
        return result
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY: return _UNARY[type(node.op)](_formula_node(node.operand, frame, variables))
    raise ValueError("Formula supports only numeric columns, constants, +, -, *, /, **, and parentheses. Calls and other expressions are not allowed.")

def evaluate_formula(df: pd.DataFrame, expression: str) -> pd.Series:
    """Evaluate arithmetic over [Column names] without eval/exec or arbitrary functions."""
    expression = (expression or "").strip()
    if not expression or len(expression) > 300: raise ValueError("Enter a formula of at most 300 characters.")
    variables = {}
    def repl(match):
        col = match.group(1).strip()
        if col not in df.columns: raise ValueError(f"Column '{col}' does not exist.")
        if not pd.api.types.is_numeric_dtype(df[col]): raise ValueError(f"Column '{col}' must be numeric.")
        name = f"C{len(variables)}"; variables[name] = col; return name
    safe = re.sub(r"\[([^\]]+)\]", repl, expression)
    if "[" in safe or "]" in safe: raise ValueError("Reference columns with brackets, for example [Revenue].")
    try: tree = ast.parse(safe, mode="eval")
    except SyntaxError as exc: raise ValueError(f"Invalid formula: {exc.msg}.") from None
    result = _formula_node(tree, df, variables)
    if np.isscalar(result): result = pd.Series(result, index=df.index)
    return pd.to_numeric(result, errors="coerce").replace([np.inf, -np.inf], np.nan)

def apply_operation(df: pd.DataFrame, operation: dict) -> tuple[pd.DataFrame, int]:
    """Apply one declared scenario operation to a new frame and return (copy, affected rows)."""
    out = df.copy(deep=True)
    if operation.get("type") == "formula":
        name = str(operation.get("name", "")).strip()
        if not name or name in out.columns: raise ValueError("Enter a new formula column name that does not already exist.")
        out[name] = evaluate_formula(out, operation.get("expression", ""))
        return out, int(out[name].notna().sum())
    col = operation.get("column")
    if col not in out.columns: raise ValueError(f"Column '{col}' does not exist.")
    if not pd.api.types.is_numeric_dtype(out[col]): raise ValueError(f"Column '{col}' must be numeric for this operation.")
    mask = filter_engine.evaluate(out, {"groups": [{"match": "all", "conditions": [operation["where"]]}]}) if operation.get("where") else pd.Series(True, index=out.index)
    x = pd.to_numeric(out.loc[mask, col], errors="coerce").replace([np.inf, -np.inf], np.nan)
    kind, value = operation.get("type"), float(operation.get("value", 0))
    if kind == "percent": out.loc[mask, col] = x * (1 + value / 100)
    elif kind == "add": out.loc[mask, col] = x + value
    elif kind == "subtract": out.loc[mask, col] = x - value
    elif kind == "multiply": out.loc[mask, col] = x * value
    elif kind == "set": out.loc[mask, col] = value
    else: raise ValueError("Choose a supported scenario operation.")
    out[col] = pd.to_numeric(out[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
    return out, int(mask.sum())

def run(df: pd.DataFrame, operations: list[dict]) -> tuple[pd.DataFrame, list[dict]]:
    result = df.copy(deep=True); log = []
    for i, op in enumerate(operations, 1):
        before = result
        result, affected = apply_operation(result, op)
        log.append({"Step": i, "Operation": op.get("type"), "Target": op.get("column", op.get("name", "")), "Rows affected": affected,
                    "New columns": ", ".join(c for c in result.columns if c not in before.columns)})
    return result, log

def compare(base: pd.DataFrame, scenarios: dict[str, pd.DataFrame], metrics: list[str], aggregation="sum") -> pd.DataFrame:
    funcs = {"sum": "sum", "mean": "mean", "median": "median", "min": "min", "max": "max"}
    if aggregation not in funcs: raise ValueError("Choose a supported KPI aggregation.")
    rows=[]
    for name, frame in [("Baseline", base), *scenarios.items()]:
        row={"Scenario": name}
        for col in metrics:
            if col not in frame.columns: row[col]=np.nan; continue
            s=pd.to_numeric(frame[col],errors="coerce").replace([np.inf,-np.inf],np.nan).dropna()
            row[col]=getattr(s,funcs[aggregation])() if len(s) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)
