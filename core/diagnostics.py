"""Numerical diagnostics. Statistics use ALL finite values (never silently sampled); sampling only applies to density/Q-Q curves."""
import numpy as np, pandas as pd
from scipy import stats, signal
from core.data_profiler import kind_of

def _finite(s): return pd.to_numeric(s, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()

def numeric_table(df):
    rows = []
    for c in df.columns:
        if kind_of(df[c]) != "numeric": continue
        raw = pd.to_numeric(df[c], errors="coerce"); x = _finite(raw); n = len(x)
        if n == 0: rows.append({"Column": c, "Count": 0, "Missing": int(raw.isna().sum()), "Flags": "no finite values"}); continue
        q1, q3 = x.quantile(.25), x.quantile(.75); top = x.value_counts(normalize=True).iloc[0]; flags = []
        if x.nunique() == 1: flags.append("constant")
        elif top >= 0.95: flags.append("near-constant")
        if n > 2 and abs(x.skew()) > 1: flags.append("skewed")
        if (x == 0).mean() > 0.3: flags.append("many zeros")
        if np.isinf(raw.to_numpy(dtype=float, na_value=np.nan)).any(): flags.append("infinite values")
        rows.append({"Column": c, "Count": n, "Missing": int(raw.isna().sum()), "Min": x.min(), "Max": x.max(), "Mean": x.mean(), "Median": x.median(),
                     "Std": x.std() if n > 1 else np.nan, "Variance": x.var() if n > 1 else np.nan, "Q1": q1, "Q3": q3, "IQR": q3 - q1,
                     "Skewness": x.skew() if n > 2 else np.nan, "Kurtosis": x.kurt() if n > 3 else np.nan, "Zeros": int((x == 0).sum()),
                     "Negatives": int((x < 0).sum()), "Infinite": int(np.isinf(raw.to_numpy(dtype=float, na_value=np.nan)).sum()), "Unique": int(x.nunique()), "Flags": ", ".join(flags)})
    return pd.DataFrame(rows)

def ecdf(s):
    x = np.sort(_finite(s).to_numpy())
    if len(x) == 0: raise ValueError("No finite values.")
    return x, np.arange(1, len(x) + 1) / len(x)

def qq(s, max_points=5000):
    x = _finite(s)
    if len(x) < 3: raise ValueError("Need at least 3 values.")
    if x.nunique() < 2: raise ValueError("The column is constant.")
    if len(x) > max_points: x = x.sample(max_points, random_state=0)
    (th, ordd), (slope, icpt, r) = stats.probplot(x, dist="norm"); return th, ordd, slope, icpt, r

def density(s, points=200, max_points=10000):
    x = _finite(s)
    if len(x) < 5 or x.nunique() < 3 or x.std() == 0: raise ValueError("Not enough variation for a density curve.")
    if len(x) > max_points: x = x.sample(max_points, random_state=0)
    grid = np.linspace(x.min(), x.max(), points); return grid, stats.gaussian_kde(x)(grid)

def modality(s):
    """Number of clear peaks in the density curve (heuristic). Returns (n_peaks, peak_x list)."""
    x = _finite(s)
    if len(x) < 50: return None, []
    try: g, y = density(x)
    except ValueError: return None, []
    pk, _ = signal.find_peaks(y, prominence=0.1 * y.max()); return len(pk), list(g[pk])

def top_value_share(s):
    x = _finite(s); return float(x.value_counts(normalize=True).iloc[0]) if len(x) else 0.0
