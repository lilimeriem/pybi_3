"""Row filtering: a filter is an OR/AND combination of groups, each group an ALL/ANY of conditions. Never modifies data."""
import re
import numpy as np, pandas as pd
from core.data_profiler import kind_of, parse_dates, suggested_conversion

NUM_OPS = [("eq", "equals"), ("ne", "not equal"), ("gt", "greater than"), ("ge", "greater than or equal"), ("lt", "less than"), ("le", "less than or equal"),
           ("between", "between"), ("outside", "outside range"), ("missing", "is missing"), ("notmissing", "is not missing"), ("inf", "is infinite")]
TXT_OPS = [("eq", "equals"), ("ne", "does not equal"), ("contains", "contains"), ("notcontains", "does not contain"), ("startswith", "starts with"), ("endswith", "ends with"),
           ("in", "is one of"), ("notin", "is not one of"), ("empty", "is empty"), ("notempty", "is not empty"), ("missing", "is missing"), ("notmissing", "is not missing"),
           ("baddate", "is not a valid date"), ("badnumber", "is not a valid number"), ("regex", "matches regular expression (advanced)")]
DATE_OPS = [("before", "before"), ("after", "after"), ("between", "between"), ("on", "on date"), ("lastdays", "within last N days of the latest date"),
            ("missing", "is missing"), ("notmissing", "is not missing"), ("baddate", "is not a valid date")]
NO_VALUE = {"missing", "notmissing", "inf", "empty", "notempty", "baddate", "badnumber"}
TWO_VALUE = {"between", "outside"}

def filter_kind(df, col):
    k = kind_of(df[col])
    if k == "numeric": return "numeric"
    if k == "datetime" or suggested_conversion(df[col]) == "datetime": return "datetime"
    return "text"

def ops_for(kind): return {"numeric": NUM_OPS, "datetime": DATE_OPS}.get(kind, TXT_OPS)
def op_label(kind, op): return dict(ops_for(kind)).get(op, op)

def validate_regex(p: str):
    if not p: raise ValueError("Enter a regular expression.")
    if len(p) > 200: raise ValueError("Regular expression is too long (max 200 characters).")
    if re.search(r"\([^)]*[+*][^)]*\)[+*{]", p): raise ValueError("This pattern has nested repetition and could be extremely slow. Simplify it.")
    try: return re.compile(p)
    except re.error as e: raise ValueError(f"Invalid regular expression: {e}")

def _num(v):
    try: return float(v)
    except (TypeError, ValueError): raise ValueError(f"'{v}' is not a number.")
def _ts(v):
    try: return pd.Timestamp(v)
    except Exception: raise ValueError(f"'{v}' is not a valid date.")

def validate_condition(df, c):
    col, op = c.get("col"), c.get("op")
    if col not in df.columns: raise ValueError(f"Column '{col}' does not exist (it may have been renamed or deleted).")
    kind = filter_kind(df, col)
    if op not in dict(ops_for(kind)): raise ValueError(f"'{op}' cannot be used on {kind} column '{col}'.")
    if op in NO_VALUE: return
    v = c.get("value")
    if kind == "numeric":
        a = _num(v)
        if op in TWO_VALUE and _num(c.get("value2")) < a: raise ValueError("The second value must not be smaller than the first.")
    elif kind == "datetime":
        if op == "lastdays":
            if _num(v) < 0: raise ValueError("Days must not be negative.")
        else:
            a = _ts(v)
            if op == "between" and _ts(c.get("value2")) < a: raise ValueError("The end date must not precede the start date.")
    else:
        if op in ("in", "notin"):
            if not c.get("values"): raise ValueError("Select at least one value.")
        elif op == "regex": validate_regex(str(v or ""))
        elif v is None or str(v) == "": raise ValueError("Enter a value.")

def condition_mask(df, c) -> pd.Series:
    validate_condition(df, c); col, op = c["col"], c["op"]; kind = filter_kind(df, col); cs = bool(c.get("cs", False)); s0 = df[col]
    if kind == "numeric":
        x = pd.to_numeric(s0, errors="coerce"); v = _num(c.get("value")) if op not in NO_VALUE else None
        m = {"eq": lambda: x == v, "ne": lambda: x.notna() & (x != v), "gt": lambda: x > v, "ge": lambda: x >= v, "lt": lambda: x < v, "le": lambda: x <= v,
             "between": lambda: x.between(v, _num(c.get("value2"))), "outside": lambda: x.notna() & ~x.between(v, _num(c.get("value2"))),
             "missing": lambda: x.isna(), "notmissing": lambda: x.notna(), "inf": lambda: pd.Series(np.isinf(x.to_numpy(dtype=float, na_value=np.nan)), index=x.index)}[op]()
        return m.fillna(False).astype(bool)
    if kind == "datetime":
        d = s0 if pd.api.types.is_datetime64_any_dtype(s0) else parse_dates(s0)[0]
        if op == "missing": return s0.isna()
        if op == "notmissing": return s0.notna()
        if op == "baddate": return s0.notna() & d.isna()
        if op == "before": return (d < _ts(c["value"])).fillna(False)
        if op == "after": return (d >= _ts(c["value"]).normalize() + pd.Timedelta(days=1)).fillna(False) if _ts(c["value"]).normalize() == _ts(c["value"]) else (d > _ts(c["value"])).fillna(False)
        if op == "on": return (d.dt.normalize() == _ts(c["value"]).normalize()).fillna(False)
        if op == "between": return d.between(_ts(c["value"]), _ts(c["value2"]).normalize() + pd.Timedelta(days=1) - pd.Timedelta(1, "ns")).fillna(False)
        if op == "lastdays": return (d >= d.max() - pd.Timedelta(days=_num(c["value"]))).fillna(False) if d.notna().any() else pd.Series(False, index=df.index)
    s = s0.astype("string"); low = (lambda x: x) if cs else (lambda x: x.str.lower()); v = str(c.get("value", "")); lv = v if cs else v.lower()
    if op == "missing": return s0.isna()
    if op == "notmissing": return s0.notna()
    if op == "empty": return (s.str.strip() == "").fillna(False)
    if op == "notempty": return (s.notna() & (s.str.strip() != "")).fillna(False)
    if op == "baddate":
        ok = s.notna() & (s.str.strip() != ""); return (ok & parse_dates(s0)[0].isna()).fillna(False)
    if op == "badnumber":
        ok = s.notna() & (s.str.strip() != ""); return (ok & pd.to_numeric(s.str.strip(), errors="coerce").isna()).fillna(False)
    if op in ("in", "notin"):
        vals = [str(x) if cs else str(x).lower() for x in c["values"]]; hit = low(s).isin(vals).fillna(False)
        return hit if op == "in" else (s.notna() & ~hit)
    if op == "regex": return s.str.contains(validate_regex(v) if cs else re.compile(validate_regex(v).pattern, re.I), regex=True, na=False)
    ls = low(s)
    m = {"eq": lambda: ls == lv, "ne": lambda: s.notna() & (ls != lv), "contains": lambda: ls.str.contains(lv, regex=False, na=False),
         "notcontains": lambda: s.notna() & ~ls.str.contains(lv, regex=False, na=False), "startswith": lambda: ls.str.startswith(lv, na=False),
         "endswith": lambda: ls.str.endswith(lv, na=False)}[op]()
    return m.fillna(False).astype(bool)

def empty_spec(): return {"groups": [], "between": "AND"}

def evaluate(df, spec) -> pd.Series:
    """Rows matching the filter. Groups combine with spec['between'] (AND/OR); within a group 'all'/'any'."""
    masks = []
    for g in spec.get("groups", []):
        ms = [condition_mask(df, c) for c in g.get("conditions", [])]
        if not ms: continue
        r = ms[0]
        for m in ms[1:]: r = (r & m) if g.get("match", "all") == "all" else (r | m)
        masks.append(r)
    if not masks: return pd.Series(True, index=df.index)
    r = masks[0]
    for m in masks[1:]: r = (r & m) if spec.get("between", "AND") == "AND" else (r | m)
    return r

def describe(df, c) -> str:
    try: kind = filter_kind(df, c["col"])
    except Exception: return f"{c.get('col')} (missing column)"
    op = c["op"]; lbl = op_label(kind, op)
    if op in NO_VALUE: return f"{c['col']} {lbl}"
    if op in ("in", "notin"): return f"{c['col']} {lbl} [{', '.join(map(str, c.get('values', [])[:3]))}{'…' if len(c.get('values', [])) > 3 else ''}]"
    if op in TWO_VALUE or (op == "between"): return f"{c['col']} {lbl} {c.get('value')} and {c.get('value2')}"
    return f"{c['col']} {lbl} {c.get('value')}"

def count_conditions(spec): return sum(len(g.get("conditions", [])) for g in spec.get("groups", []))
