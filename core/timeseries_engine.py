"""Date/time diagnostics. Text dates are INTERPRETED, not converted: the dataset is never changed here."""
import numpy as np, pandas as pd
from core.data_profiler import kind_of, parse_dates, suggested_conversion

_FREQS = [("min", 60), ("5min", 300), ("10min", 600), ("15min", 900), ("30min", 1800), ("h", 3600), ("6h", 21600), ("D", 86400), ("W", 604800), ("MS", 2629800)]

def date_columns(df):
    return [c for c in df.columns if kind_of(df[c]) == "datetime" or suggested_conversion(df[c]) == "datetime"]

def as_datetime(s):
    if pd.api.types.is_datetime64_any_dtype(s): return s, "datetime column"
    return parse_dates(s)

def choose_freq(median_seconds):
    if not median_seconds or median_seconds <= 0: return "D"
    return min(_FREQS, key=lambda f: abs(np.log(f[1] / median_seconds)))[0]

def profile(s):
    d, note = as_datetime(s); valid = d.dropna()
    if valid.empty: raise ValueError("No valid dates in this column.")
    srt = valid.sort_values(); uniq = srt.drop_duplicates(); iv = uniq.diff().dropna().dt.total_seconds()
    med = float(iv.median()) if len(iv) else np.nan; regular = float(((iv - med).abs() <= 0.01 * med).mean() * 100) if len(iv) and med > 0 else np.nan
    return {"interpretation": note, "rows": len(s), "valid": len(valid), "missing": int(s.isna().sum()), "invalid": int(s.notna().sum() - len(valid)),
            "min": srt.iloc[0], "max": srt.iloc[-1], "span": srt.iloc[-1] - srt.iloc[0], "duplicate_timestamps": int(valid.duplicated().sum()),
            "median_interval_s": med, "regular_pct": regular, "freq": choose_freq(med), "unsorted_steps": int((d.dropna().diff().dt.total_seconds() < 0).sum()),
            "chronological": bool(valid.is_monotonic_increasing)}

def intervals(s):
    d = as_datetime(s)[0].dropna().sort_values().drop_duplicates(); return d.diff().dropna().dt.total_seconds()

def gaps(s, factor=1.5, top=20):
    d = as_datetime(s)[0].dropna().sort_values().drop_duplicates(); iv = d.diff().dt.total_seconds(); med = iv.median()
    if not (med > 0): return pd.DataFrame(columns=["Gap starts after", "Gap ends at", "Length", "× typical interval"])
    big = iv[iv > factor * med]
    out = pd.DataFrame({"Gap starts after": d.shift(1)[big.index].values, "Gap ends at": d[big.index].values, "Length": pd.to_timedelta(big.values, unit="s"), "× typical interval": (big / med).round(1).values})
    return out.sort_values("Length", ascending=False).head(top).reset_index(drop=True)

def counts_by_period(s, freq):
    d = as_datetime(s)[0].dropna()
    if d.empty: raise ValueError("No valid dates.")
    return d.groupby(d.dt.floor(freq) if freq not in ("W", "MS") else d.dt.to_period("W" if freq == "W" else "M").dt.start_time).size()

def missing_periods(s, freq, max_periods=200000):
    c = counts_by_period(s, freq); rng_len = len(pd.date_range(c.index.min(), c.index.max(), freq=freq))
    if rng_len > max_periods: raise ValueError("Too many periods to check; the date range is very long compared with the interval.")
    full = c.reindex(pd.date_range(c.index.min(), c.index.max(), freq=freq), fill_value=0); return full, full[full == 0]

def values_over_time(df, date_col, value_col, agg="mean", max_points=2000):
    d = as_datetime(df[date_col])[0]; v = pd.to_numeric(df[value_col], errors="coerce"); t = pd.DataFrame({"d": d, "v": v}).dropna().sort_values("d")
    if t.empty: raise ValueError("No rows with both a valid date and a numeric value.")
    if len(t) <= max_points: return t.rename(columns={"d": "Date", "v": value_col}), False
    span = (t["d"].max() - t["d"].min()).total_seconds(); freq = choose_freq(span / max_points)
    g = t.set_index("d")["v"].resample(freq if freq not in ("W", "MS") else freq).agg(agg).dropna().reset_index(); g.columns = ["Date", value_col]; return g, True

def calendar_matrix(s):
    """Records per day laid out as weekday x week (for a calendar heatmap)."""
    d = as_datetime(s)[0].dropna().dt.normalize(); c = d.value_counts().sort_index()
    if len(c) < 7: raise ValueError("Needs at least 7 distinct days.")
    full = c.reindex(pd.date_range(c.index.min(), c.index.max(), freq="D"), fill_value=0)
    if len(full) > 800: raise ValueError("Calendar view is limited to 800 days; use the period charts instead.")
    start = full.index[0] - pd.Timedelta(days=full.index[0].weekday()); wk = ((full.index - start).days // 7); wd = full.index.weekday
    m = pd.DataFrame({"week": wk, "weekday": wd, "n": full.values}).pivot(index="weekday", columns="week", values="n"); return m, full
