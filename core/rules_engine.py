"""User-defined validation rules. Rules are only what the user defines; nothing is invented."""
import re
import numpy as np, pandas as pd
from core import filter_engine as fe
from core.data_profiler import parse_dates

RULE_TYPES = {"range": "Value must be within a range", "nonneg": "Value must not be negative", "notnull": "Value must not be missing", "unique": "Values must be unique",
              "allowed": "Value must be one of a list", "format": "Text must match a pattern", "date_order": "End date must not precede start date",
              "compare": "Compare two numeric columns", "formula": "A must equal B (op) C", "conditional": "IF condition THEN requirement"}
CMP = {">": lambda a, b: a > b, ">=": lambda a, b: a >= b, "<": lambda a, b: a < b, "<=": lambda a, b: a <= b, "==": lambda a, b: a == b, "!=": lambda a, b: a != b}
OPS = {"+": lambda b, c: b + c, "-": lambda b, c: b - c, "×": lambda b, c: b * c, "÷": lambda b, c: b / c.replace(0, np.nan)}

def _need(df, *cols):
    for c in cols:
        if c not in df.columns: raise ValueError(f"Column '{c}' does not exist.")
def _numeric(df, c):
    _need(df, c); return pd.to_numeric(df[c], errors="coerce")
def _dates(df, c):
    _need(df, c); s = df[c]; return s if pd.api.types.is_datetime64_any_dtype(s) else parse_dates(s)[0]

def violations(df, r) -> tuple:
    """(boolean mask of violating rows, human-readable explanation)."""
    t, p = r["type"], r.get("params", {}); 
    if t == "range":
        x = _numeric(df, p["column"]); lo, hi = p.get("min"), p.get("max")
        if lo is None and hi is None: raise ValueError("Enter a minimum and/or maximum.")
        if lo is not None and hi is not None and lo > hi: raise ValueError("Minimum must not exceed maximum.")
        bad = x.notna() & ((x < lo) if lo is not None else False) | x.notna() & ((x > hi) if hi is not None else False)
        return bad.fillna(False), f"{p['column']} must be between {lo if lo is not None else '-∞'} and {hi if hi is not None else '∞'}"
    if t == "nonneg": x = _numeric(df, p["column"]); return (x < 0).fillna(False), f"{p['column']} must be ≥ 0"
    if t == "notnull": _need(df, p["column"]); return df[p["column"]].isna(), f"{p['column']} must not be missing"
    if t == "unique":
        cols = p["columns"]; _need(df, *cols)
        if not cols: raise ValueError("Select at least one column.")
        return df.duplicated(subset=cols, keep=False) & df[cols].notna().all(axis=1), f"{', '.join(cols)} must be unique"
    if t == "allowed":
        _need(df, p["column"]); vals = {str(v).strip() for v in p["values"]}
        if not vals: raise ValueError("Enter the allowed values.")
        s = df[p["column"]]; return s.notna() & ~s.astype(str).str.strip().isin(vals), f"{p['column']} must be one of {sorted(vals)[:6]}"
    if t == "format":
        _need(df, p["column"]); rx = fe.validate_regex(p["pattern"]); s = df[p["column"]]
        return s.notna() & ~s.astype(str).str.fullmatch(rx.pattern, na=False), f"{p['column']} must match {p['pattern']}"
    if t == "date_order":
        a, b = _dates(df, p["start"]), _dates(df, p["end"]); return (b < a).fillna(False), f"{p['end']} must not be before {p['start']}"
    if t == "compare":
        a, b = _numeric(df, p["a"]), _numeric(df, p["b"]); ok = CMP[p["op"]](a, b); return (a.notna() & b.notna() & ~ok), f"{p['a']} {p['op']} {p['b']}"
    if t == "formula":
        a, b, c = _numeric(df, p["a"]), _numeric(df, p["b"]), _numeric(df, p["c"]); exp = OPS[p["op"]](b, c); tol = float(p.get("tol", 0.01))
        both = a.notna() & exp.notna(); return both & ~np.isclose(a, exp, rtol=tol, atol=tol), f"{p['a']} = {p['b']} {p['op']} {p['c']} (tolerance {tol:g})"
    if t == "conditional":
        fe.validate_condition(df, p["if"]); fe.validate_condition(df, p["then"])
        return fe.condition_mask(df, p["if"]) & ~fe.condition_mask(df, p["then"]), f"IF {fe.describe(df, p['if'])} THEN {fe.describe(df, p['then'])}"
    raise ValueError(f"Unknown rule type '{t}'.")

def run(df, rules):
    """Summary table + dict id -> mask. A broken rule is reported, never crashes the page."""
    rows, masks = [], {}
    for r in rules:
        try:
            m, why = violations(df, r); masks[r["id"]] = m; n = int(m.sum())
            rows.append({"Rule": r["name"], "Violations": n, "% of rows": round(n / max(len(df), 1) * 100, 2), "Status": "OK" if n == 0 else "violated", "Meaning": why})
        except (ValueError, KeyError, TypeError, re.error) as e:
            rows.append({"Rule": r["name"], "Violations": None, "% of rows": None, "Status": "cannot run", "Meaning": str(e)})
    return pd.DataFrame(rows, columns=["Rule", "Violations", "% of rows", "Status", "Meaning"]), masks
