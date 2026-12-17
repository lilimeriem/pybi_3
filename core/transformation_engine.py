"""Transformation operations (same contract as cleaning_engine)."""
import numpy as np, pandas as pd
from core.ops_base import P, Op, need_numeric
from core.data_profiler import parse_dates
NUM, CAT, DT, TXT = ("numeric",), ("categorical", "text"), ("datetime",), ("categorical", "text")

def _newcol(df, name):
    name = (name or "").strip()
    if not name: raise ValueError("Enter a name for the new column.")
    if name in df.columns: raise ValueError(f"A column named '{name}' already exists.")
    return name
def _arith(a, op, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        r = {"+": a + b, "-": a - b, "×": a * b, "÷": a / b}[op]
    return r.replace([np.inf, -np.inf], np.nan)

def create_column(df, new_name, column, operator, operand, column_b=None, constant=0.0):
    name = _newcol(df, new_name); need_numeric(df, column)
    if operand == "column":
        if not column_b: raise ValueError("Select the second column.")
        need_numeric(df, column_b); b = df[column_b]
    else: b = constant
    df[name] = _arith(df[column], operator, b); return df
def feature_engineering(df, new_name, kind, column, column_b):
    name = _newcol(df, new_name); need_numeric(df, column); need_numeric(df, column_b)
    op = {"ratio (A ÷ B)": "÷", "product (A × B)": "×", "difference (A − B)": "-", "sum (A + B)": "+"}[kind]
    df[name] = _arith(df[column], op, df[column_b]); return df
def delete_columns(df, columns):
    if not columns: raise ValueError("Select at least one column.")
    if len(columns) >= df.shape[1]: raise ValueError("You cannot delete every column.")
    return df.drop(columns=columns)
def rename_column(df, column, new_name):
    name = (new_name or "").strip()
    if not name: raise ValueError("Enter a new name.")
    if name != column and name in df.columns: raise ValueError(f"A column named '{name}' already exists.")
    return df.rename(columns={column: name})
def math_op(df, column, function, new_name=""):
    need_numeric(df, column); x = df[column]
    if function == "log" and (x.dropna() <= 0).any(): raise ValueError("log needs all values > 0. Remove or fix non-positive values first.")
    if function == "sqrt" and (x.dropna() < 0).any(): raise ValueError("sqrt needs all values ≥ 0.")
    f = {"log": np.log, "sqrt": np.sqrt, "square": np.square, "absolute": np.abs, "round": np.round}[function]
    df[_newcol(df, new_name or f"{function}_{column}")] = f(x); return df
def string_op(df, column, operation, find="", replace_with="", new_name=""):
    s = df[column].astype("string")
    r = {"upper": s.str.upper, "lower": s.str.lower, "length": s.str.len, "title": s.str.title}.get(operation)
    if operation == "replace":
        if not find: raise ValueError("Enter the text to find.")
        res = s.str.replace(find, replace_with, regex=False)
    else: res = r()
    df[_newcol(df, new_name or f"{operation}_{column}")] = res; return df
def date_extract(df, column, part, new_name=""):
    d = df[column].dt
    res = {"year": d.year, "month": d.month, "day": d.day, "weekday": d.day_name(), "quarter": d.quarter, "hour": d.hour}[part]
    df[_newcol(df, new_name or f"{column}_{part}")] = res; return df
def group_aggregate(df, group_by, column, agg):
    if not group_by: raise ValueError("Select at least one column to group by.")
    need_numeric(df, column)
    if column in group_by: raise ValueError("The value column must differ from the grouping columns.")
    return df.groupby(group_by, dropna=False)[column].agg(agg).reset_index().rename(columns={column: f"{agg}_{column}"})
def one_hot(df, column, drop_first=False):
    if df[column].nunique() > 30: raise ValueError(f"'{column}' has {df[column].nunique()} categories; one-hot is limited to 30.")
    d = pd.get_dummies(df[column], prefix=column, drop_first=drop_first, dtype=int)
    return pd.concat([df.drop(columns=[column]), d], axis=1)
def label_encode(df, column, new_name=""):
    codes, _ = pd.factorize(df[column]); df[_newcol(df, new_name or f"{column}_code")] = pd.Series(codes, index=df.index).where(df[column].notna()); return df
def _scaled(df, columns, fn, mode, suffix):
    if not columns: raise ValueError("Select at least one column.")
    for c in columns:
        need_numeric(df, c); df[c if mode == "Replace column" else f"{c}_{suffix}"] = fn(df[c])
    return df
def standardize(df, columns, mode="Replace column"):
    return _scaled(df, columns, lambda s: (s - s.mean()) / s.std() if s.std() else s * 0.0, mode, "std")
def minmax(df, columns, new_min=0.0, new_max=1.0, mode="Replace column"):
    if new_min >= new_max: raise ValueError("New minimum must be smaller than new maximum.")
    return _scaled(df, columns, lambda s: new_min + (s - s.min()) / (s.max() - s.min()) * (new_max - new_min) if s.max() != s.min() else s * 0.0 + new_min, mode, "scaled")
def binning(df, column, bins, method, new_name=""):
    need_numeric(df, column); bins = int(bins)
    if bins < 2: raise ValueError("Use at least 2 bins.")
    try: res = pd.cut(df[column], bins=bins) if method == "equal width" else pd.qcut(df[column], q=bins, duplicates="drop")
    except ValueError as e: raise ValueError(f"Cannot bin this column: {e}")
    df[_newcol(df, new_name or f"{column}_bin")] = res.astype(str).where(df[column].notna()); return df

def combine_date_time(df, date_column, time_column, new_name):
    name = _newcol(df, new_name); d = parse_dates(df[date_column])[0]
    td = pd.to_timedelta(df[time_column].astype("string").str.strip().str.replace(".", ":", regex=False), errors="coerce")
    if d.notna().sum() == 0: raise ValueError(f"No valid dates found in '{date_column}'.")
    df[name] = d + td; return df

def _delete_insight(df, columns=None, **_):
    num = [c for c in (columns or []) if pd.api.types.is_numeric_dtype(df[c])]; rest = [c for c in df.columns if c not in (columns or []) and pd.api.types.is_numeric_dtype(df[c])]
    out = {}
    for c in num[:8]:
        r = df[rest].apply(lambda s: s.corr(df[c])).abs().dropna() if rest else []
        if len(r): out[f"{c}: strongest link with a kept column"] = f"{r.idxmax()} (|r| = {r.max():.2f})"
    out["note"] = "Delete a column only if YOU decide it is redundant or irrelevant. A high correlation alone is not a reason."
    return out

OPS = {o.key: o for o in [
    Op("create_column", "Create new column", "Calculate a new column from existing ones", create_column,
       [P("new_name", "New column name", "text", "new_column"), P("column", "Column A", "column", kinds=NUM),
        P("operator", "Operation", "select", "+", ["+", "-", "×", "÷"]), P("operand", "With", "select", "constant", ["constant", "column"]),
        P("column_b", "Column B", "column", kinds=NUM, required=False), P("constant", "Constant", "number", 1.0)]),
    Op("feature_engineering", "Feature engineering", "Combine two numeric columns into a new feature (ratio, product…)", feature_engineering,
       [P("new_name", "New feature name", "text", "feature"), P("kind", "Combine as", "select", "ratio (A ÷ B)", ["ratio (A ÷ B)", "product (A × B)", "difference (A − B)", "sum (A + B)"]),
        P("column", "Column A", "column", kinds=NUM), P("column_b", "Column B", "column", kinds=NUM)]),
    Op("delete_columns", "Delete columns", "Remove columns you do not need", delete_columns, [P("columns", "Columns to delete", "columns")]),
    Op("rename_column", "Rename column", "Give a column a clearer name", rename_column, [P("column", "Column", "column"), P("new_name", "New name", "text")]),
    Op("math_op", "Mathematical operation", "Apply log, square root, square, absolute value or rounding", math_op,
       [P("column", "Column", "column", kinds=NUM), P("function", "Function", "select", "log", ["log", "sqrt", "square", "absolute", "round"]), P("new_name", "New column name (optional)", "text", "", required=False)]),
    Op("string_op", "String operation", "Change text case, count characters or replace text", string_op,
       [P("column", "Column", "column", kinds=TXT), P("operation", "Operation", "select", "upper", ["upper", "lower", "title", "length", "replace"]),
        P("find", "Find (for replace)", "text", "", required=False), P("replace_with", "Replace with", "text", "", required=False), P("new_name", "New column name (optional)", "text", "", required=False)]),
    Op("date_extract", "Date extraction", "Pull year, month, weekday… out of a date", date_extract,
       [P("column", "Date column", "column", kinds=DT), P("part", "Extract", "select", "year", ["year", "month", "day", "weekday", "quarter", "hour"]), P("new_name", "New column name (optional)", "text", "", required=False)]),
    Op("group_aggregate", "Grouping and aggregation", "Summarize values per group (replaces the table with the summary)", group_aggregate,
       [P("group_by", "Group by", "columns"), P("column", "Value column", "column", kinds=NUM), P("agg", "Aggregation", "select", "sum", ["sum", "mean", "median", "min", "max", "count", "std"])]),
    Op("one_hot", "One-hot encoding", "Convert categories into binary 0/1 columns", one_hot,
       [P("column", "Column", "column", kinds=CAT), P("drop_first", "Drop first category", "bool", False)]),
    Op("label_encode", "Label encoding", "Convert categories into numbers (0, 1, 2…)", label_encode,
       [P("column", "Column", "column", kinds=CAT), P("new_name", "New column name (optional)", "text", "", required=False)]),
    Op("standardize", "Standardization", "Put numerical values on a comparable scale (mean 0, spread 1)", standardize,
       [P("columns", "Columns", "columns", kinds=NUM), P("mode", "Result", "select", "Replace column", ["Replace column", "Add new column"])]),
    Op("minmax", "Min-max normalization", "Rescale numerical values to a chosen range", minmax,
       [P("columns", "Columns", "columns", kinds=NUM), P("new_min", "New minimum", "number", 0.0), P("new_max", "New maximum", "number", 1.0),
        P("mode", "Result", "select", "Replace column", ["Replace column", "Add new column"])]),
    Op("binning", "Binning", "Group numbers into ranges (e.g. low / medium / high)", binning,
       [P("column", "Column", "column", kinds=NUM), P("bins", "Number of bins", "number", 4), P("method", "Method", "select", "equal width", ["equal width", "equal count"]), P("new_name", "New column name (optional)", "text", "", required=False)]),
]}
OPS['delete_columns'].insight = _delete_insight
OPS['delete_columns'].hint = 'Feature selection: remove columns you judge redundant (see the correlated-features helper above).'
OPS["combine_date_time"] = Op("combine_date_time", "Combine date and time", "Merge a date column and a time column into one timestamp", combine_date_time,
    [P("date_column", "Date column", "column"), P("time_column", "Time column", "column"), P("new_name", "New column name", "text", "timestamp")],
    "Day-first dates like 25/05/2004 are detected automatically; times like 19.00.00 are accepted. Check the preview for rows that become missing.")
