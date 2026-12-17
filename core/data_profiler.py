"""Column typing and profiling. Never hardcodes column names."""
import re
import numpy as np, pandas as pd

def kind_of(s: pd.Series) -> str:
    """numeric | categorical | datetime | text"""
    if pd.api.types.is_bool_dtype(s): return "categorical"
    if pd.api.types.is_numeric_dtype(s): return "numeric"
    if pd.api.types.is_datetime64_any_dtype(s): return "datetime"
    n, m = s.nunique(dropna=True), s.notna().sum()
    return "categorical" if (n <= 50 or n / max(m, 1) < 0.5) else "text"

def parse_dates(s: pd.Series, mode: str = "auto"):
    """Interpret text as dates WITHOUT modifying the data. Returns (datetimes, note).
    mode: auto | day first | month first | ISO"""
    v = s.astype("string").str.strip()
    if mode == "ISO": return pd.to_datetime(v, errors="coerce", format="ISO8601"), "ISO 8601"
    if mode in ("day first", "month first"): return pd.to_datetime(v, errors="coerce", dayfirst=(mode == "day first"), format="mixed"), mode
    iso = pd.to_datetime(v, errors="coerce", format="ISO8601")
    if iso.notna().sum() >= 0.9 * max(int(v.notna().sum()), 1): return iso, "ISO 8601"
    parts = v.dropna().str.extract(r"^(\d{1,2})[/\-.](\d{1,2})[/\-.]\d{2,4}")
    a, b = pd.to_numeric(parts[0], errors="coerce"), pd.to_numeric(parts[1], errors="coerce")
    if (a > 12).any() and not (b > 12).any(): df_, note = True, "day first (detected: some first numbers exceed 12)"
    elif (b > 12).any() and not (a > 12).any(): df_, note = False, "month first (detected: some second numbers exceed 12)"
    else: df_, note = False, "month first (ambiguous: assumed)"
    return pd.to_datetime(v, errors="coerce", dayfirst=df_, format="mixed"), note

def numeric_share(v: pd.Series) -> float:
    """Share of strings readable as numbers, allowing a decimal comma."""
    plain = pd.to_numeric(v, errors="coerce").notna()
    comma = pd.to_numeric(v.str.replace(",", ".", regex=False), errors="coerce").notna()
    return float((plain | comma).mean())

SAMPLE_FOR_DETECTION = 20000

def suggested_conversion(s: pd.Series):
    """If a text column is mostly numbers/dates, return 'numeric' or 'datetime' (decided on up to 20,000 values)."""
    if kind_of(s) not in ("categorical", "text"): return None
    v = s.dropna().astype(str).str.strip(); v = v[v != ""]
    if len(v) == 0: return None
    if len(v) > SAMPLE_FOR_DETECTION: v = v.sample(SAMPLE_FOR_DETECTION, random_state=0)
    if numeric_share(v) >= 0.9: return "numeric"
    if v.nunique() > 1 and parse_dates(v)[0].notna().mean() >= 0.9: return "datetime"
    return None

def columns_of_kind(df, kinds):
    return [c for c in df.columns if kind_of(df[c]) in kinds]

def column_summary(df: pd.DataFrame) -> pd.DataFrame:
    n = max(len(df), 1)
    rows = [{"Column": c, "Type": str(df[c].dtype), "Kind": kind_of(df[c]), "Missing": int(df[c].isna().sum()),
             "Missing %": round(df[c].isna().sum() / n * 100, 2), "Unique": int(df[c].nunique(dropna=True)),
             "Suggested type": suggested_conversion(df[c]) or ""} for c in df.columns]
    return pd.DataFrame(rows)

def column_profile(df: pd.DataFrame, col: str) -> dict:
    s, k = df[col], kind_of(df[col])
    out = {"kind": k, "dtype": str(s.dtype), "missing": int(s.isna().sum()),
           "missing_pct": round(s.isna().mean() * 100, 2) if len(s) else 0.0, "unique": int(s.nunique(dropna=True))}
    if k == "numeric":
        d = s.dropna()
        if len(d):
            out["stats"] = {"Mean": d.mean(), "Median": d.median(), "Std": d.std(), "Min": d.min(), "Q1": d.quantile(.25),
                            "Q3": d.quantile(.75), "Max": d.max()}
    elif k == "datetime":
        d = s.dropna()
        if len(d): out["stats"] = {"Minimum date": d.min(), "Maximum date": d.max(), "Range (days)": (d.max() - d.min()).days}
    else:
        out["top"] = s.value_counts(dropna=True).head(15)
    return out
