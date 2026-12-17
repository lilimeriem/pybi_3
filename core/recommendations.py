"""Cleaning recommendations derived from what Data Quality finds. They are NEVER executed automatically."""
import numpy as np, pandas as pd
from core import quality_engine as q
from core.data_profiler import kind_of, column_summary

def _sev(share): return "high" if share > 10 else "medium" if share > 1 else "low"
_ORD = {"high": 0, "medium": 1, "low": 2}

def build(df, include_outliers=True):
    R = []
    def add(sev, issue, col, n, op, params, tab, rec, why, side): R.append({"Severity": sev, "Issue": issue, "Column": col, "Affected": int(n), "Recommended": rec, "Reason": why, "Side effects": side, "op": op, "params": params, "tab": tab})
    st = q.empty_structure(df); n = max(len(df), 1)
    if st["empty_rows"]: add("high" if st["empty_rows"] / n > .01 else "medium", "Completely empty rows", "(all columns)", st["empty_rows"], "drop_empty_rows", {}, "clean", "Remove empty rows", "Rows with no values carry no information and count as duplicates of each other.", "None on real data; row count decreases.")
    for c in st["empty_columns"]: add("high", "Completely empty column", c, len(df), "drop_empty_columns", {}, "clean", "Remove empty columns", "A column without any value cannot be analysed.", "Column disappears from the dataset.")
    non_empty = df.dropna(how="all")
    for c in df.columns:
        if c in st["empty_columns"]: continue
        m = int(non_empty[c].isna().sum())
        if m:
            k = kind_of(df[c]); sh = m / max(len(non_empty), 1) * 100
            if k == "numeric" and non_empty[c].notna().sum() > 2:
                sk = non_empty[c].skew(); op = "impute_median" if abs(sk) >= .5 else "impute_mean"
                add(_sev(sh), "Missing values", c, m, op, {"column": c}, "clean", "Median imputation" if op == "impute_median" else "Mean imputation", f"Skewness {sk:.2f}: " + ("skewed, median is safer." if abs(sk) >= .5 else "symmetric, mean is reasonable."), "Reduces variance; hides that values were missing. Consider removing rows if missingness is not random.")
            else: add(_sev(sh), "Missing values", c, m, "impute_mode", {"column": c}, "clean", "Mode imputation (or leave as missing)", "Categories are usually filled with the most frequent value.", "Can overstate the most common category.")
    ds = q.duplicate_groups(non_empty if st["empty_rows"] else df)
    if ds["extra_rows"]: add(_sev(ds["extra_rows"] / n * 100), "Duplicate records", "(all columns)", ds["extra_rows"], "drop_duplicates", {}, "clean", "Remove duplicates (keep first)", f"{ds['groups']} groups of repeated records.", "Check that repeats are not legitimate repeated events.")
    v = q.validation_report(df)
    for r in v.itertuples():
        c = r.Column; I = r.Issue
        if "missing-value code" in I:
            val = float(I.split("(")[1].split(" ")[0]); add(r.Severity, I, c, r.Count, "replace_with_missing", {"columns": [c], "rule": "A specific value", "value": val}, "clean", f"Replace {val:g} with missing", "A repeated placeholder far from the other values usually means 'no measurement'.", "Only do this if the code really means 'missing' in your data.")
        elif "Negative" in I: add(r.Severity, I, c, r.Count, "fix_invalid", {"column": c, "rule": "Negative values"}, "clean", "Correct invalid values", "Negative values in an almost entirely non-negative column.", "Only valid if negatives are truly impossible for this variable.")
        elif "Infinite" in I: add(r.Severity, I, c, r.Count, "replace_with_missing", {"columns": [c], "rule": "Infinite values"}, "clean", "Replace infinity with missing", "Infinite values break statistics and models.", "Rows keep their other values.")
        elif "spaces" in I: add(r.Severity, I, c, r.Count, "strip_whitespace", {"columns": [c]}, "clean", "Remove leading/trailing spaces", "Spaces make identical labels look different.", "None.")
        elif "Inconsistent" in I: add(r.Severity, I, c, r.Count, "normalize_categories", {"column": c}, "clean", "Normalize categories", "Same label written in different case/spacing.", "Picks the most frequent spelling; review the preview.")
        elif "Invalid dates" in I or "not a number" in I or "unexpected format" in I:
            to = "datetime" if "dates" in I else "numeric"; add(r.Severity, I, c, r.Count, "convert_type", {"column": c, "to": to}, "clean", f"Convert to {to}", "The column mostly holds " + ("dates" if to == "datetime" else "numbers") + " stored as text.", "Unreadable values become missing.")
    for c in df.columns:
        s = column_summary(df[[c]]).iloc[0]
        if s["Suggested type"] and not ((v["Column"] == c) & v["Issue"].str.contains("not a number|Invalid dates|unexpected format")).any():
            add("medium", f"Stored as text but looks like {s['Suggested type']}", c, int(df[c].notna().sum()), "convert_type", {"column": c, "to": s["Suggested type"]}, "clean", f"Convert to {s['Suggested type']}", "More than 90% of values are readable as " + s["Suggested type"] + ".", "Unreadable values become missing.")
    if include_outliers:
        o = q.outlier_summary(df)
        for r in o[o["Outliers %"] > 1].itertuples():
            add("low", "Statistical outliers (may be genuine)", r.Column, r.Outliers, "outliers_winsorize", {"column": r.Column}, "clean", "Investigate first; winsorize only if they are errors", "More than 1% of values are beyond the IQR fences.", "Outliers can be legitimate rare events; changing them alters statistics.")
    out = pd.DataFrame(R, columns=["Severity", "Issue", "Column", "Affected", "Recommended", "Reason", "Side effects", "op", "params", "tab"])
    return out.sort_values(["Severity", "Affected"], key=lambda s: s.map(_ORD) if s.name == "Severity" else -s).reset_index(drop=True) if len(out) else out
