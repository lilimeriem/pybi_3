"""Cleaning operations. Each fn takes a COPY of the dataframe plus parameters and returns a new dataframe."""
import numpy as np, pandas as pd
from core import filter_engine as fe, edit_engine as ee
from core.data_profiler import parse_dates
from core.ops_base import P, Op, need_numeric
from core.quality_engine import outlier_bounds, outlier_mask, METHODS

NUM, ANY = ("numeric",), None
TXT = ("categorical", "text")

def drop_missing(df, columns=None, how="any"):
    return df.dropna(subset=columns or None, how=how).reset_index(drop=True)
def impute_mean(df, column): need_numeric(df, column); df[column] = df[column].fillna(df[column].mean()); return df
def impute_median(df, column): need_numeric(df, column); df[column] = df[column].fillna(df[column].median()); return df
def impute_mode(df, column):
    m = df[column].mode()
    if len(m) == 0: raise ValueError(f"'{column}' has no values to take a mode from.")
    df[column] = df[column].fillna(m.iloc[0]); return df
def impute_constant(df, column, value):
    if value in (None, ""): raise ValueError("Enter a value.")
    if pd.api.types.is_numeric_dtype(df[column]):
        try: value = float(value)
        except ValueError: raise ValueError(f"'{column}' is numeric; '{value}' is not a number.")
    df[column] = df[column].fillna(value); return df
def drop_duplicates(df, columns=None, keep="first"):
    return df.drop_duplicates(subset=columns or None, keep=False if keep == "none" else keep).reset_index(drop=True)
def _method(m): return METHODS[m][0]
def outliers_remove(df, column, method, threshold):
    need_numeric(df, column); lo, hi = outlier_bounds(df[column], _method(method), threshold)
    return df[~((df[column] < lo) | (df[column] > hi))].reset_index(drop=True)
def outliers_cap(df, column, method, threshold):
    need_numeric(df, column); lo, hi = outlier_bounds(df[column], _method(method), threshold)
    df[column] = df[column].clip(lo, hi); return df
def convert_type(df, column, to, date_format="auto", number_format="auto"):
    s = df[column]
    if to == "numeric":
        t = s.astype("string").str.strip()
        std, comma = pd.to_numeric(t, errors="coerce"), pd.to_numeric(t.str.replace(",", ".", regex=False), errors="coerce")
        thou = pd.to_numeric(t.str.replace(".", "", regex=False).str.replace(",", ".", regex=False), errors="coerce")
        pick = {"standard (1234.5)": std, "decimal comma (1234,5)": comma, "thousands dot + decimal comma (1.234,5)": thou}.get(number_format)
        df[column] = pick if pick is not None else max([std, comma], key=lambda x: x.notna().sum())
    elif to == "integer": df[column] = pd.to_numeric(s, errors="coerce").round().astype("Int64")
    elif to == "datetime": df[column] = parse_dates(s, date_format)[0]
    elif to == "text": df[column] = s.astype("string")
    elif to == "category": df[column] = s.astype("category")
    return df
def clean_strings(df, column, case="keep", collapse_spaces=True, strip=True):
    s = df[column].astype("string")
    if strip: s = s.str.strip()
    if collapse_spaces: s = s.str.replace(r"\s+", " ", regex=True)
    s = {"lower": s.str.lower, "upper": s.str.upper, "title": s.str.title}.get(case, lambda: s)()
    df[column] = s; return df
def strip_whitespace(df, columns=None):
    for c in (columns or [c for c in df.columns if df[c].dtype == object or pd.api.types.is_string_dtype(df[c])]):
        df[c] = df[c].astype("string").str.strip()
    return df
def normalize_categories(df, column):
    s = df[column].astype("string"); key = s.str.strip().str.lower().str.replace(r"\s+", " ", regex=True)
    canon = s.str.strip().groupby(key).agg(lambda x: x.value_counts().index[0])
    df[column] = key.map(canon); return df
def fix_invalid(df, column, rule, minimum=None, maximum=None, replacement="missing"):
    need_numeric(df, column)
    bad = df[column] < 0 if rule == "Negative values" else ((df[column] < minimum) | (df[column] > maximum))
    if rule != "Negative values" and (minimum is None or maximum is None): raise ValueError("Enter a minimum and a maximum.")
    if rule != "Negative values" and minimum > maximum: raise ValueError("Minimum must not exceed maximum.")
    if replacement == "missing": df.loc[bad, column] = np.nan
    elif replacement == "absolute value": df.loc[bad, column] = df.loc[bad, column].abs()
    else: df.loc[bad, column] = df.loc[~bad, column].median()
    return df

def fill_forward(df, column): df[column] = df[column].ffill(); return df
def fill_backward(df, column): df[column] = df[column].bfill(); return df
def interpolate(df, column, method="linear"):
    need_numeric(df, column); df[column] = df[column].interpolate(method=method); return df
def outliers_to_missing(df, column, method, threshold):
    need_numeric(df, column); m = outlier_mask(df[column], _method(method), threshold)
    df[column] = df[column].astype(float).mask(m); return df
def outliers_winsorize(df, column, lower_pct, upper_pct):
    need_numeric(df, column)
    if not (0 <= lower_pct < upper_pct <= 100): raise ValueError("Percentiles must satisfy 0 ≤ lower < upper ≤ 100.")
    df[column] = df[column].clip(df[column].quantile(lower_pct / 100), df[column].quantile(upper_pct / 100)); return df
def replace_with_missing(df, columns, rule, value=0.0):
    if not columns: raise ValueError("Select at least one column.")
    for c in columns:
        need_numeric(df, c); s = df[c].astype(float)
        df[c] = s.mask(s == value) if rule == "A specific value" else s.mask(s < 0) if rule == "Negative values" else s.replace([np.inf, -np.inf], np.nan)
    return df

def drop_empty_rows(df): return df.dropna(how="all").reset_index(drop=True)
def drop_empty_columns(df): return df.dropna(axis=1, how="all")
def replace_values(df, column, find, replace_with, match="exact"):
    if not find: raise ValueError("Enter the value to find.")
    if pd.api.types.is_numeric_dtype(df[column]): raise ValueError(f"'{column}' is numeric. Use 'Replace values where condition holds' or 'Replace values with missing'.")
    s = df[column].astype("string"); m = (s == find) if match == "exact" else s.str.contains(find, regex=False, na=False)
    df[column] = s.mask(m, replace_with); return df
def merge_categories(df, column, values, into):
    if not values: raise ValueError("Select the categories to merge.")
    if not (into or "").strip(): raise ValueError("Enter the name of the merged category.")
    s = df[column].astype("string"); df[column] = s.mask(s.isin([str(v) for v in values]), into.strip()); return df
def rare_categories(df, column, threshold_pct, label="Other"):
    if not (label or "").strip(): raise ValueError("Enter a label for rare categories.")
    s = df[column].astype("string"); share = s.value_counts(normalize=True) * 100; rare = share[share < threshold_pct].index
    df[column] = s.mask(s.isin(rare), label.strip()); return df
def group_impute(df, column, group_by, stat):
    if not group_by: raise ValueError("Select at least one grouping column.")
    if column in group_by: raise ValueError("The column to fill must not be a grouping column.")
    if stat != "mode": need_numeric(df, column)
    g = df.groupby(group_by, dropna=False)[column]
    fill = g.transform(stat) if stat != "mode" else g.transform(lambda x: x.mode().iloc[0] if x.notna().any() else np.nan)
    df[column] = df[column].fillna(fill); return df
ALL_OPS = {lbl: k for k, lbl in fe.NUM_OPS + fe.TXT_OPS + fe.DATE_OPS}
def _cond(df, cond_column, cond_op, cond_value, cond_value2=""):
    key = ALL_OPS[cond_op]; c = {"col": cond_column, "op": key, "value": cond_value, "value2": cond_value2, "values": [x.strip() for x in str(cond_value).split(",") if x.strip()]}
    return c
def replace_where(df, column, new_value, cond_column, cond_op, cond_value="", cond_value2=""):
    c = _cond(df, cond_column, cond_op, cond_value, cond_value2); m = fe.condition_mask(df, c)
    if not m.any(): raise ValueError("No records match this condition, so nothing would change.")
    val = ee.coerce_value(df[column], new_value)
    if pd.api.types.is_integer_dtype(df[column]) and pd.isna(val): df[column] = df[column].astype("Float64")
    df.loc[m, column] = val; return df
def apply_limits(df, column, lower, upper, action):
    need_numeric(df, column)
    try: lo = float(lower) if str(lower).strip() != "" else None; hi = float(upper) if str(upper).strip() != "" else None
    except ValueError: raise ValueError("Limits must be numbers (or empty for no limit).")
    if lo is None and hi is None: raise ValueError("Enter a lower and/or upper limit.")
    if lo is not None and hi is not None and lo > hi: raise ValueError("Lower limit must not exceed upper limit.")
    x = df[column]; bad = ((x < lo) if lo is not None else False) | ((x > hi) if hi is not None else False)
    if action == "remove rows": return df[~bad].reset_index(drop=True)
    if action == "set to missing": df[column] = x.astype(float).mask(bad); return df
    df[column] = x.clip(lo, hi); return df

# ---- insights: facts shown before the user applies anything ----
def _out_insight(df, column, method, threshold, **_):
    m = _method(method); lo, hi = outlier_bounds(df[column], m, threshold); mk = outlier_mask(df[column], m, threshold)
    return {"Method": f"{method} (k={threshold:g})", "Lower bound": "none" if np.isinf(lo) else f"{lo:.4g}", "Upper bound": "none" if np.isinf(hi) else f"{hi:.4g}",
            "Rows affected": f"{int(mk.sum())} ({mk.mean() * 100:.1f}%)", "note": "A statistical outlier is not always an error: check whether the values are plausible before changing them."}
def _wins_insight(df, column, lower_pct, upper_pct, **_):
    s = df[column]; lo, hi = s.quantile(lower_pct / 100), s.quantile(upper_pct / 100)
    return {"Lower limit": f"{lo:.4g}", "Upper limit": f"{hi:.4g}", "Values that will be capped": int(((s < lo) | (s > hi)).sum())}
def _impute_insight(df, column, **_):
    s = df[column]; out = {"Missing in this column": int(s.isna().sum())}
    if pd.api.types.is_numeric_dtype(s) and s.notna().sum() > 2:
        sk = s.skew(); out.update({"Mean": f"{s.mean():.4g}", "Median": f"{s.median():.4g}", "Skewness": f"{sk:.2f}"})
        out["note"] = "Roughly symmetric: mean and median are close, either is reasonable." if abs(sk) < .5 else "Skewed or with extreme values: the median is usually safer than the mean."
    else: out["note"] = "Text/category column: the mode (most frequent value) is the usual choice."
    return out
def _dup_insight(df, columns=None, keep="first", **_):
    sub = columns or None; n = int(df.duplicated(subset=sub, keep=False if keep == "none" else keep).sum())
    return {"Records that will be removed": n, "Comparing": ", ".join(columns) if columns else "all columns"}
def _dropmiss_insight(df, columns=None, how="any", **_):
    sub = columns or list(df.columns); m = df[sub].isna(); n = int((m.any(axis=1) if how == "any" else m.all(axis=1)).sum())
    return {"Rows that will be removed": n, "Share of rows": f"{n / max(len(df), 1) * 100:.1f}%"}
def _fill_insight(df, column, **_):
    return {"Missing in this column": int(df[column].isna().sum()), "note": "Use only when row order is meaningful (e.g. time or sequence). Leading gaps stay missing for forward fill / interpolation."}

OPS = {o.key: o for o in [
    Op("drop_missing", "Missing-value removal", "Delete rows that have missing values", drop_missing,
       [P("columns", "Only look at columns (empty = all)", "columns", required=False), P("how", "Delete row if", "select", "any", ["any", "all"])]),
    Op("impute_mean", "Mean imputation", "Replace missing values with the average", impute_mean, [P("column", "Column", "column", kinds=NUM)]),
    Op("impute_median", "Median imputation", "Replace missing values with the middle value", impute_median, [P("column", "Column", "column", kinds=NUM)]),
    Op("impute_mode", "Mode imputation", "Replace missing values with the most frequent value", impute_mode, [P("column", "Column", "column")]),
    Op("impute_constant", "Constant-value imputation", "Replace missing values with a value you choose", impute_constant,
       [P("column", "Column", "column"), P("value", "Value", "text", "0")]),
    Op("drop_duplicates", "Duplicate removal", "Remove repeated records", drop_duplicates,
       [P("columns", "Compare only these columns (empty = all)", "columns", required=False), P("keep", "Keep", "select", "first", ["first", "last", "none"])]),
    Op("outliers_remove", "Outlier removal", "Delete rows with unusually distant values", outliers_remove,
       [P("column", "Column", "column", kinds=NUM), P("method", "Method", "select", "IQR", list(METHODS)), P("threshold", "Threshold k", "number", 1.5)]),
    Op("outliers_cap", "Outlier capping", "Pull extreme values back to the limit instead of deleting rows", outliers_cap,
       [P("column", "Column", "column", kinds=NUM), P("method", "Method", "select", "IQR", list(METHODS)), P("threshold", "Threshold k", "number", 1.5)]),
    Op("convert_type", "Data type correction", "Change a column to the right type (number, date, text…)", convert_type,
       [P("column", "Column", "column"), P("to", "Convert to", "select", "numeric", ["numeric", "integer", "datetime", "text", "category"])]),
    Op("clean_strings", "String cleaning", "Tidy text: spaces and letter case", clean_strings,
       [P("column", "Column", "column", kinds=TXT), P("case", "Letter case", "select", "keep", ["keep", "lower", "upper", "title"]),
        P("collapse_spaces", "Collapse repeated spaces", "bool", True), P("strip", "Trim ends", "bool", True)]),
    Op("strip_whitespace", "Whitespace removal", "Remove spaces at the start and end of text", strip_whitespace,
       [P("columns", "Columns (empty = all text columns)", "columns", kinds=TXT, required=False)]),
    Op("normalize_categories", "Category normalization", "Merge spellings like 'north', 'North ' into one", normalize_categories,
       [P("column", "Column", "column", kinds=TXT)]),
    Op("fix_invalid", "Invalid-value correction", "Fix values that make no sense (negatives, out of range)", fix_invalid,
       [P("column", "Column", "column", kinds=NUM), P("rule", "Invalid means", "select", "Negative values", ["Negative values", "Outside a range"]),
        P("minimum", "Minimum allowed", "number", 0.0, required=False), P("maximum", "Maximum allowed", "number", 100.0, required=False),
        P("replacement", "Replace with", "select", "missing", ["missing", "absolute value", "median of valid values"])]),
    Op("fill_forward", "Forward fill", "Copy the previous value into the gap", fill_forward, [P("column", "Column", "column")],
       "Good for ordered data such as time series.", _fill_insight),
    Op("fill_backward", "Backward fill", "Copy the next value into the gap", fill_backward, [P("column", "Column", "column")],
       "Good for ordered data; fills leading gaps.", _fill_insight),
    Op("interpolate", "Interpolation", "Estimate a gap from the values around it", interpolate,
       [P("column", "Column", "column", kinds=NUM), P("method", "Method", "select", "linear", ["linear", "nearest"])],
       "Best for smoothly changing numeric data in a meaningful order.", _fill_insight),
    Op("outliers_to_missing", "Outliers → missing", "Blank out outlier values but keep the rows", outliers_to_missing,
       [P("column", "Column", "column", kinds=NUM), P("method", "Method", "select", "IQR", list(METHODS)), P("threshold", "Threshold k", "number", 1.5)],
       "Use when outliers look like errors but the rest of the row is valuable. Impute afterwards if needed.", _out_insight),
    Op("outliers_winsorize", "Winsorizing", "Limit values to chosen percentiles", outliers_winsorize,
       [P("column", "Column", "column", kinds=NUM), P("lower_pct", "Lower percentile", "number", 1.0), P("upper_pct", "Upper percentile", "number", 99.0)],
       "Softer than removing rows: extreme values are pulled to the 1st/99th percentile (or your choice).", _wins_insight),
    Op("replace_with_missing", "Replace values with missing", "Turn a code like -200, negatives or infinity into 'missing' in several columns at once", replace_with_missing,
       [P("columns", "Columns", "columns", kinds=NUM), P("rule", "Replace", "select", "A specific value", ["A specific value", "Negative values", "Infinite values"]),
        P("value", "Value (for a specific value)", "number", -200.0, required=False)],
       "Many datasets use codes like -200 or -999 for 'no measurement'. Replace them, then impute or remove."),
]}

def _empty_rows_insight(df, **_): return {"Completely empty rows": int(df.isna().all(axis=1).sum())}
def _empty_cols_insight(df, **_): return {"Completely empty columns": ", ".join(map(str, [c for c in df.columns if df[c].isna().all()])) or "none"}
def _where_insight(df, column=None, new_value="", cond_column=None, cond_op=None, cond_value="", cond_value2="", **_):
    m = fe.condition_mask(df, _cond(df, cond_column, cond_op, cond_value, cond_value2)); return {"Records matching the condition": int(m.sum()), "note": "Only these records get the new value."}
def _limits_insight(df, column, lower, upper, action, **_):
    x = pd.to_numeric(df[column], errors="coerce"); lo = float(lower) if str(lower).strip() else None; hi = float(upper) if str(upper).strip() else None
    bad = ((x < lo) if lo is not None else False) | ((x > hi) if hi is not None else False); return {"Records outside the limits": int(bad.sum())}
def _rare_insight(df, column, threshold_pct, **_):
    sh = df[column].astype("string").value_counts(normalize=True) * 100; r = sh[sh < threshold_pct]; return {"Categories that will be grouped": len(r), "Records affected": int(df[column].astype("string").isin(r.index).sum())}
def _gimp_insight(df, column, group_by=None, stat="mean", **_):
    return {"Missing in this column": int(df[column].isna().sum()), "note": "Each missing value gets the statistic of its own group. Groups with no valid value stay missing."}

_HINT = {"impute_mean": ("Best for roughly symmetric numbers without extreme values.", _impute_insight),
         "impute_median": ("Best for skewed numbers or data with outliers.", _impute_insight),
         "impute_mode": ("Best for categories (most frequent value).", _impute_insight),
         "impute_constant": ("Use when a specific value has a meaning, e.g. 0 or 'Unknown'.", None),
         "drop_missing": ("'any' removes a row if any selected column is missing; 'all' only if every selected column is missing.", _dropmiss_insight),
         "drop_duplicates": ("Keep first/last keeps one copy. 'none' removes EVERY record that belongs to a duplicate group.", _dup_insight),
         "outliers_remove": ("Removes rows. Check the affected rows in Data Quality first.", _out_insight),
         "outliers_cap": ("Keeps rows but limits values to the detection boundaries.", _out_insight)}
for _k, (_h, _i) in _HINT.items():
    OPS[_k].hint = _h; OPS[_k].insight = _i
_NEW = [
    Op("drop_empty_rows", "Remove empty rows", "Delete rows where every value is missing", drop_empty_rows, [], "Exported spreadsheets often end with blank rows. They also count as duplicates of each other.", _empty_rows_insight),
    Op("drop_empty_columns", "Remove empty columns", "Delete columns where every value is missing", drop_empty_columns, [], "Typical for 'Unnamed: 15' columns created by trailing separators.", _empty_cols_insight),
    Op("group_impute", "Group-based imputation", "Fill gaps with the average (or median/mode) of the same group", group_impute,
       [P("column", "Column to fill", "column"), P("group_by", "Groups defined by", "columns"), P("stat", "Statistic", "select", "median", ["mean", "median", "mode"])],
       "Better than one global value when groups differ (e.g. by product or machine).", _gimp_insight),
    Op("replace_values", "Replace values", "Replace one text value with another", replace_values,
       [P("column", "Column", "column", kinds=TXT), P("find", "Find", "text", ""), P("replace_with", "Replace with", "text", ""), P("match", "Match", "select", "exact", ["exact", "contains"])]),
    Op("merge_categories", "Merge categories", "Combine several categories you choose into one", merge_categories,
       [P("column", "Column", "column", kinds=TXT), P("values", "Categories to merge", "values", options="column"), P("into", "Merged category name", "text", "")],
       "You decide which categories belong together. Suggestions in Data Quality are never merged automatically."),
    Op("rare_categories", "Group rare categories", "Combine infrequent categories into 'Other'", rare_categories,
       [P("column", "Column", "column", kinds=TXT), P("threshold_pct", "Rare if below (% of rows)", "number", 1.0), P("label", "Label", "text", "Other")],
       "Reduces noise before encoding. Loses detail about small categories.", _rare_insight),
    Op("replace_where", "Replace values where condition holds", "Set a column to a new value for records that meet a condition", replace_where,
       [P("column", "Column to change", "column"), P("new_value", "New value (empty = missing)", "text", ""), P("cond_column", "Condition column", "column"),
        P("cond_op", "Condition", "select", "equals", list(ALL_OPS)), P("cond_value", "Value (comma-separated for 'is one of')", "text", "", required=False), P("cond_value2", "Second value (for between/outside)", "text", "", required=False)],
       "Use for explicit rules, e.g. set Discount to 0 where Quantity is missing.", _where_insight),
    Op("apply_limits", "Apply user-defined limits", "Handle values outside limits you define", apply_limits,
       [P("column", "Column", "column", kinds=NUM), P("lower", "Lower limit (empty = none)", "text", "", required=False), P("upper", "Upper limit (empty = none)", "text", "", required=False),
        P("action", "Values outside the limits", "select", "cap to limits", ["cap to limits", "set to missing", "remove rows"])],
       "Use when YOU know the valid range, e.g. attendance 0–100.", _limits_insight),
]
for _o in _NEW: OPS[_o.key] = _o
OPS["convert_type"].params += [P("date_format", "Date format", "select", "auto", ["auto", "day first", "month first", "ISO"]),
                               P("number_format", "Number format", "select", "auto", ["auto", "standard (1234.5)", "decimal comma (1234,5)", "thousands dot + decimal comma (1.234,5)"])]
OPS["convert_type"].hint = "Text → number or date. Values that cannot be read become missing, so check the preview first."
