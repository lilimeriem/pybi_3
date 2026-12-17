"""Quality diagnostics and statistics. Read-only: never modifies the dataframe."""
import numpy as np, pandas as pd
from scipy import stats
from core.data_profiler import kind_of, suggested_conversion, parse_dates, numeric_share

METHODS = {"IQR": ("iqr", 1.5), "Z-score": ("zscore", 3.0), "MAD": ("mad", 3.5)}
EXPLAIN = {"iqr": "Flags values further than k × IQR below Q1 or above Q3 (k=1.5 is the classic rule).",
           "zscore": "Flags values more than k standard deviations from the mean (k=3 is common).",
           "mad": "Like Z-score but uses the median, so extreme values do not distort it (k=3.5 is common)."}

def missing_table(df):
    m, n = df.isna().sum(), max(len(df), 1)
    return pd.DataFrame({"Column": df.columns, "Missing": m.values, "Missing %": (m.values / n * 100).round(2)})

def duplicate_info(df, subset=None):
    mask = df.duplicated(subset=subset or None, keep=False)
    return {"rows": int(df.duplicated(subset=subset or None).sum()),
            "pct": round(df.duplicated(subset=subset or None).mean() * 100, 2) if len(df) else 0.0,
            "preview": df[mask].sort_values(list(subset or df.columns)).head(100),
            "id_like": [c for c in df.columns if len(df) > 1 and df[c].nunique(dropna=False) == len(df)]}

def outlier_bounds(s, method="iqr", k=None):
    x = pd.to_numeric(s, errors="coerce").dropna()
    k = k if k is not None else dict(iqr=1.5, zscore=3.0, mad=3.5)[method]
    if len(x) < 4: return -np.inf, np.inf
    if method == "iqr":
        q1, q3 = x.quantile(.25), x.quantile(.75); return q1 - k * (q3 - q1), q3 + k * (q3 - q1)
    if method == "zscore":
        sd = x.std(); return (-np.inf, np.inf) if not sd else (x.mean() - k * sd, x.mean() + k * sd)
    if method == "mad":
        med = x.median(); mad = (x - med).abs().median()
        return (-np.inf, np.inf) if not mad else (med - k * mad / 0.6745, med + k * mad / 0.6745)
    raise ValueError(f"Unknown method '{method}'.")

def outlier_mask(s, method="iqr", k=None):
    lo, hi = outlier_bounds(s, method, k); x = pd.to_numeric(s, errors="coerce")
    return ((x < lo) | (x > hi)).fillna(False)

def outlier_summary(df, method="iqr", k=None):
    rows = []
    for c in df.columns:
        if kind_of(df[c]) == "numeric":
            m = outlier_mask(df[c], method, k); lo, hi = outlier_bounds(df[c], method, k)
            rows.append({"Column": c, "Outliers": int(m.sum()), "Outliers %": round(m.mean() * 100, 2) if len(df) else 0,
                         "Lower bound": lo, "Upper bound": hi})
    return pd.DataFrame(rows, columns=["Column", "Outliers", "Outliers %", "Lower bound", "Upper bound"])

SENTINELS = {-99999, -9999, -999, -99, -200, 99, 999, 9999, 99999}
FIX_WITH = {"Negative": "Replace values with missing / Invalid-value correction", "Infinite": "Replace values with missing",
            "Leading": "Whitespace removal", "Inconsistent": "Category normalization", "Invalid dates": "Data type correction",
            "not a number": "Data type correction", "unexpected format": "Data type correction", "missing-value code": "Replace values with missing"}

def _fix_for(issue):
    return next((v for k, v in FIX_WITH.items() if k in issue), "")

def sentinel_candidates(s):
    """Values that look like a 'missing' code: a known placeholder, repeated, and far outside the other values."""
    x = pd.to_numeric(s, errors="coerce").dropna()
    if len(x) < 20: return []
    out = []
    for val, n in x[x.isin(SENTINELS)].value_counts().items():
        rest = x[x != val]
        if n < max(3, 0.01 * len(x)) or len(rest) < 10: continue
        lo, hi = outlier_bounds(rest, "iqr", 3.0)
        if val < lo or val > hi: out.append((float(val), int(n)))
    return out

def validation_report(df):
    rows = []
    def add(c, issue, n, ex):
        if n:
            share = n / max(len(df), 1) * 100; dim = "Consistency" if any(k in issue for k in ("spaces", "Inconsistent", "unexpected format")) else "Validity"
            rows.append({"Column": c, "Issue": issue, "Count": int(n), "Share %": round(share, 2), "Dimension": dim, "Severity": "high" if share > 10 else "medium" if share > 1 else "low",
                         "Example": str(ex)[:40], "Fix with": _fix_for(issue)})
    for c in df.columns:
        s, k = df[c], kind_of(df[c])
        if k == "numeric":
            x = s.dropna()
            if len(x):
                neg = x[x < 0]
                if 0 < len(neg) / len(x) < 0.1 and not sentinel_candidates(s): add(c, "Negative values in a mostly non-negative column", len(neg), neg.iloc[0])
                if pd.api.types.is_float_dtype(s): add(c, "Infinite values", np.isinf(x).sum(), "inf")
                for val, n in sentinel_candidates(s): add(c, f"Possible missing-value code ({val:g} repeated, far from other values)", n, val)
        elif k in ("categorical", "text"):
            v = s.dropna().astype(str)
            ws = v[v != v.str.strip()]; add(c, "Leading/trailing spaces", len(ws), repr(ws.iloc[0]) if len(ws) else "")
            conv = suggested_conversion(s)
            if conv == "numeric":
                bad = v[pd.to_numeric(v.str.strip(), errors="coerce").isna()]
                fmt = bad[bad.str.fullmatch(r"-?[\d.,\s]+")]; txt = bad.drop(fmt.index)
                add(c, "Numbers in an unexpected format (decimal comma / separators)", len(fmt), fmt.iloc[0] if len(fmt) else "")
                add(c, "Text that is not a number", len(txt), txt.iloc[0] if len(txt) else "")
            elif conv == "datetime":
                bad = v[parse_dates(v)[0].isna().to_numpy()]; add(c, "Invalid dates", len(bad), bad.iloc[0] if len(bad) else "")
            elif s.nunique() <= 100:
                g = v.str.strip().str.lower().str.replace(r"\s+", " ", regex=True)
                groups = v.groupby(g).nunique(); bad = groups[groups > 1]
                cnt = v.groupby([g, v]).size(); affected = int(sum(cnt[k].sum() - cnt[k].max() for k in bad.index))   # rows not using the majority spelling
                add(c, "Inconsistent category spelling (case/spaces)", affected, bad.index[0] if len(bad) else "")
    return pd.DataFrame(rows, columns=["Column", "Issue", "Count", "Share %", "Dimension", "Severity", "Example", "Fix with"])

def quality_score(df):
    """Heuristic 0-100 score: 35% completeness + 20% uniqueness + 25% validity + 20% consistency. Not an objective standard.
    Accuracy and timeliness are NOT measured (they need reference data or explicit rules)."""
    cells = max(df.shape[0] * df.shape[1], 1); n = max(len(df), 1)
    if df.empty: return {"score": 0.0, "Completeness": 0, "Uniqueness": 0, "Validity": 0, "Consistency": 0, "Outlier-free": 0}
    comp = 1 - df.isna().sum().sum() / cells; uniq = 1 - df.duplicated().sum() / n
    v = validation_report(df); val = 1 - min(v.loc[v["Dimension"] == "Validity", "Count"].sum() / cells, 1); con = 1 - min(v.loc[v["Dimension"] == "Consistency", "Count"].sum() / cells, 1)
    summ = outlier_summary(df); outf = 1 - summ["Outliers"].sum() / max(n * len(summ), 1) if len(summ) else 1
    score = 100 * (0.35 * comp + 0.20 * uniq + 0.25 * val + 0.20 * con)
    return {"score": round(score, 1), "Completeness": round(comp * 100, 1), "Uniqueness": round(uniq * 100, 1), "Validity": round(val * 100, 1),
            "Consistency": round(con * 100, 1), "Outlier-free": round(outf * 100, 1)}

def column_scores(df):
    """Per-column heuristic: 100 minus missing %, minus % of cells flagged by validation."""
    v = validation_report(df); flagged = v.groupby("Column")["Share %"].sum() if len(v) else pd.Series(dtype=float)
    rows = [{"Column": c, "Missing %": round(df[c].isna().mean() * 100, 2) if len(df) else 0.0, "Flagged %": round(min(float(flagged.get(c, 0)), 100), 2)} for c in df.columns]
    out = pd.DataFrame(rows, columns=["Column", "Missing %", "Flagged %"]); out["Score"] = (100 - out["Missing %"] - out["Flagged %"]).clip(lower=0).round(1)
    return out

def empty_structure(df):
    """Completely empty rows and columns (very common in exported spreadsheets)."""
    ec = [c for c in df.columns if df[c].isna().all()] if len(df) else []
    return {"empty_rows": int(df.isna().all(axis=1).sum()) if df.shape[1] else 0, "empty_columns": ec,
            "unnamed_columns": [c for c in df.columns if str(c).startswith("Unnamed")]}

def duplicate_preview(df, subset=None, include_empty=False, limit=100):
    """Affected records, largest duplicate groups first. Completely empty rows are hidden unless requested."""
    sub = list(subset) if subset else list(df.columns)
    if df.empty or not sub: return df.head(0)
    mask = df.duplicated(subset=sub, keep=False)
    if not include_empty: mask &= ~df[sub].isna().all(axis=1)
    part = df[mask]
    if part.empty: return part
    gid = part.groupby(sub, dropna=False).ngroup(); size = gid.map(gid.value_counts())
    return part.assign(_g=gid, _n=size).sort_values(["_n", "_g"], ascending=[False, True]).drop(columns=["_g", "_n"]).head(limit)

# ---- extra outlier methods ----
def bounds_any(s, method, lo_pct=1.0, hi_pct=99.0, lo=None, hi=None, k=None):
    x = pd.to_numeric(s, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    if method == "percentile":
        if not (0 <= lo_pct < hi_pct <= 100): raise ValueError("Percentiles must satisfy 0 ≤ lower < upper ≤ 100.")
        return (-np.inf, np.inf) if len(x) < 4 else (x.quantile(lo_pct / 100), x.quantile(hi_pct / 100))
    if method == "custom":
        if lo is None and hi is None: raise ValueError("Enter at least one limit.")
        if lo is not None and hi is not None and lo > hi: raise ValueError("Lower limit must not exceed upper limit.")
        return (-np.inf if lo is None else lo), (np.inf if hi is None else hi)
    return outlier_bounds(x, method, k)

def mask_any(s, method, **kw):
    lo, hi = bounds_any(s, method, **kw); x = pd.to_numeric(s, errors="coerce")
    return ((x < lo) | (x > hi)).fillna(False)

def isolation_forest(df, cols, contamination=0.01, max_rows=50000, seed=0):
    """OPTIONAL multivariate anomaly score (only runs when the user asks). Returns a Series of scores (lower = more unusual)."""
    from sklearn.ensemble import IsolationForest
    if len(cols) < 2: raise ValueError("Select at least two numeric columns.")
    X = df[cols].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    if len(X) < 20: raise ValueError("At least 20 complete rows are needed.")
    if len(X) > max_rows: X = X.sample(max_rows, random_state=seed)
    if not 0 < contamination < 0.5: raise ValueError("Expected share of anomalies must be between 0 and 0.5.")
    m = IsolationForest(contamination=contamination, random_state=seed, n_estimators=100).fit(X)
    return pd.Series(m.score_samples(X), index=X.index, name="score"), pd.Series(m.predict(X) == -1, index=X.index, name="anomaly")

# ---------------- statistics ----------------
def descriptive(df):
    rows = []
    for c in df.columns:
        if kind_of(df[c]) == "numeric":
            x = df[c].dropna()
            if len(x) == 0: continue
            q1, q3 = x.quantile(.25), x.quantile(.75); mode = x.mode()
            rows.append({"Column": c, "Count": len(x), "Mean": x.mean(), "Median": x.median(), "Mode": mode.iloc[0] if len(mode) else np.nan,
                         "Std": x.std(), "Variance": x.var(), "Min": x.min(), "Q1": q1, "Q3": q3, "Max": x.max(), "IQR": q3 - q1,
                         "Skewness": x.skew(), "Kurtosis": x.kurt()})
    return pd.DataFrame(rows).round(4)

def correlation(df, method="pearson"):
    num = df[[c for c in df.columns if kind_of(df[c]) == "numeric"]]
    if num.shape[1] < 2: raise ValueError("At least two numeric columns are needed for correlation.")
    return num.corr(method=method)

def confidence_interval(s, conf=0.95):
    x = pd.to_numeric(s, errors="coerce").dropna()
    if len(x) < 2: raise ValueError("Need at least 2 values.")
    lo, hi = stats.t.interval(conf, len(x) - 1, loc=x.mean(), scale=stats.sem(x)); return x.mean(), lo, hi

def normality(s):
    x = pd.to_numeric(s, errors="coerce").dropna()
    if len(x) < 3: raise ValueError("Need at least 3 values.")
    if len(x) > 5000: x = x.sample(5000, random_state=0)
    st_, p = stats.shapiro(x); return st_, p

def verdict(p, alpha=0.05):
    return ("Significant: the result is unlikely to be due to chance alone (p < %.2f)." % alpha) if p < alpha else \
           ("Not significant: no clear evidence of an effect (p ≥ %.2f)." % alpha)

def compare_groups(df, num, cat):
    d = df[[num, cat]].dropna(); groups = [g[num].values for _, g in d.groupby(cat) if len(g) >= 2]
    if len(groups) < 2: raise ValueError("Need at least 2 groups with 2+ values each.")
    if len(groups) == 2:
        t, p = stats.ttest_ind(*groups, equal_var=False); name = "Welch t-test"
    else:
        t, p = stats.f_oneway(*groups); name = "One-way ANOVA"
    return {"test": name, "statistic": float(t), "p": float(p), "groups": len(groups)}

def chi_square(df, a, b):
    ct = pd.crosstab(df[a], df[b])
    if ct.shape[0] < 2 or ct.shape[1] < 2: raise ValueError("Each variable needs at least 2 categories.")
    chi, p, dof, _ = stats.chi2_contingency(ct); return {"test": "Chi-square independence", "statistic": float(chi), "p": float(p), "dof": int(dof)}

def regression(df, x, y):
    d = df[[x, y]].apply(pd.to_numeric, errors="coerce").dropna()
    if len(d) < 3: raise ValueError("Need at least 3 complete rows.")
    if d[x].nunique() < 2: raise ValueError(f"'{x}' has no variation.")
    r = stats.linregress(d[x], d[y])
    return {"slope": r.slope, "intercept": r.intercept, "r2": r.rvalue ** 2, "p": r.pvalue, "n": len(d), "data": d}


# ---------------- missingness ----------------
MAX_PLOT_ROWS = 5000

def sample_for_plot(df, max_rows=MAX_PLOT_ROWS, seed=0):
    """Return (frame, was_sampled). Charts never receive more than max_rows rows."""
    if len(df) <= max_rows: return df, False
    return df.sample(max_rows, random_state=seed).sort_index(), True

def row_missing_distribution(df):
    c = df.isna().sum(axis=1).clip(upper=3).value_counts().reindex([0, 1, 2, 3], fill_value=0)
    return pd.DataFrame({"Missing in row": ["0", "1", "2", "3 or more"], "Rows": c.values})

def missing_patterns(df, top=10):
    """Which combinations of columns are missing together (complete rows excluded)."""
    cols = [c for c in df.columns if df[c].isna().any()]
    if not cols: return pd.DataFrame(columns=["Columns missing together", "Rows", "Rows %"])
    rows = []
    for flags, n in df[cols].isna().value_counts().items():
        names = [c for c, f in zip(cols, flags) if f]
        if names: rows.append({"Columns missing together": ", ".join(names), "Rows": int(n), "Rows %": round(n / max(len(df), 1) * 100, 2)})
    return pd.DataFrame(rows).sort_values("Rows", ascending=False).head(top).reset_index(drop=True)

def missing_cooccurrence(df):
    cols = [c for c in df.columns if df[c].isna().any() and not df[c].isna().all()]
    if len(cols) < 2: raise ValueError("At least two columns with some (but not all) missing values are needed.")
    return df[cols].isna().astype(int).corr()

# ---------------- duplicates ----------------
def duplicate_groups(df, subset=None):
    """rows_in_groups counts every row of a repeated record; extra_rows counts only the removable copies."""
    sub = list(subset) if subset else list(df.columns)
    empty = {"groups": 0, "rows_in_groups": 0, "extra_rows": 0, "unique_rows": len(df), "sizes": pd.Series(dtype=int), "top": pd.Series(dtype=int)}
    if df.empty or not sub: return empty
    sizes = df.groupby(sub, dropna=False).size(); dup = sizes[sizes > 1]
    return {"groups": len(dup), "rows_in_groups": int(dup.sum()), "extra_rows": int((dup - 1).sum()), "unique_rows": int((sizes == 1).sum()),
            "sizes": dup.value_counts().sort_index(), "top": dup.sort_values(ascending=False).head(10)}

# ---------------- outliers / correlation ----------------
def compare_methods(s):
    rows = []
    for name, (m, k) in list(METHODS.items()) + [("Percentile 1-99", ("percentile", None))]:
        lo, hi = bounds_any(s, m, k=k); mask = mask_any(s, m, k=k)
        rows.append({"Method": name, "Threshold k": k, "Lower bound": lo, "Upper bound": hi, "Outliers": int(mask.sum()),
                     "Outliers %": round(mask.mean() * 100, 2) if len(s) else 0.0})
    return pd.DataFrame(rows)

def usable_numeric(df):
    """(usable, excluded): numeric columns with >=3 values and some variation."""
    num = [c for c in df.columns if kind_of(df[c]) == "numeric"]
    ok = [c for c in num if df[c].notna().sum() >= 3 and df[c].nunique() > 1]
    return ok, [c for c in num if c not in ok]

def strength(r):
    a = abs(r); return "very weak" if a < .2 else "weak" if a < .4 else "moderate" if a < .6 else "strong" if a < .8 else "very strong"

def correlation_pairs(df, cols, method="pearson"):
    rows = []
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            d = df[[a, b]].apply(pd.to_numeric, errors="coerce").dropna()
            if len(d) < 3 or d[a].nunique() < 2 or d[b].nunique() < 2: continue
            r = d[a].corr(d[b], method=method)
            if pd.notna(r): rows.append({"Variable A": a, "Variable B": b, "r": round(r, 4), "|r|": round(abs(r), 4), "Strength": strength(r),
                                         "Direction": "positive" if r > 0 else "negative", "Valid observations": len(d)})
    return pd.DataFrame(rows, columns=["Variable A", "Variable B", "r", "|r|", "Strength", "Direction", "Valid observations"]).sort_values("|r|", ascending=False).reset_index(drop=True)

def vif(df, cols):
    """Variance inflation factor via R² of each column regressed on the others (complete rows only)."""
    d = df[cols].apply(pd.to_numeric, errors="coerce").dropna()
    if len(cols) < 2 or len(d) <= len(cols) + 1: raise ValueError("Need at least 2 variables and more complete rows than variables.")
    X = (d - d.mean()) / d.std(ddof=0).replace(0, np.nan); X = X.dropna(axis=1)
    out = []
    for c in X.columns:
        y = X[c].values; A = np.c_[X.drop(columns=c).values, np.ones(len(X))]
        res = y - A @ np.linalg.lstsq(A, y, rcond=None)[0]; r2 = 1 - (res @ res) / (y @ y)
        v = np.inf if r2 > 1 - 1e-10 else 1 / (1 - r2)
        out.append({"Column": c, "VIF": round(v, 2) if np.isfinite(v) else np.inf, "Interpretation": "low" if v < 5 else "moderate" if v < 10 else "high"})
    return pd.DataFrame(out).sort_values("VIF", ascending=False).reset_index(drop=True)


def type_integrity(df):
    """Text columns that look numeric/date, with how many values do not fit; plus empty-string counts."""
    rows = []
    for c in df.columns:
        if kind_of(df[c]) not in ("categorical", "text"): continue
        conv = suggested_conversion(df[c]); v = df[c].dropna().astype(str); empty = int((v.str.strip() == "").sum()); bad, ex = 0, ""
        if conv == "numeric":
            t = v.str.strip(); ok = pd.to_numeric(t, errors="coerce").notna() | pd.to_numeric(t.str.replace(",", ".", regex=False), errors="coerce").notna(); b = t[~ok & (t != "")]; bad, ex = len(b), (b.iloc[0] if len(b) else "")
        elif conv == "datetime":
            t = v[v.str.strip() != ""]; b = t[parse_dates(t)[0].isna().to_numpy()]; bad, ex = len(b), (b.iloc[0] if len(b) else "")
        if conv or empty: rows.append({"Column": c, "Detected as": str(df[c].dtype), "Suggested type": conv or "", "Incompatible values": bad, "Example": str(ex)[:30], "Empty strings": empty})
    return pd.DataFrame(rows, columns=["Column", "Detected as", "Suggested type", "Incompatible values", "Example", "Empty strings"])

def uniqueness_by_column(df):
    n = max(len(df), 1)
    return pd.DataFrame({"Column": df.columns, "Distinct values": [int(df[c].nunique(dropna=True)) for c in df.columns],
                         "Distinct %": [round(df[c].nunique(dropna=True) / max(int(df[c].notna().sum()), 1) * 100, 2) for c in df.columns],
                         "Repeated copies": [int(df[c].notna().sum() - df[c].nunique(dropna=True)) for c in df.columns]})

def missingness_vs(df, col_missing, col_other):
    """Does missingness in one column go with different values of another? (descriptive, not causal)"""
    m = df[col_missing].isna()
    if m.sum() == 0 or (~m).sum() == 0: raise ValueError("The selected column needs both missing and present values.")
    if kind_of(df[col_other]) == "numeric":
        x = pd.to_numeric(df[col_other], errors="coerce").replace([np.inf, -np.inf], np.nan)
        return pd.DataFrame({"Group": [f"{col_missing} missing", f"{col_missing} present"], "Records": [int(m.sum()), int((~m).sum())],
                             "Mean": [x[m].mean(), x[~m].mean()], "Median": [x[m].median(), x[~m].median()]})
    t = pd.crosstab(df[col_other].astype("string").fillna("(missing)"), m.map({True: "missing", False: "present"}), normalize="columns").mul(100).round(1)
    return t.sort_values(t.columns[0], ascending=False).head(15).reset_index()
