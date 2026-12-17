"""Categorical diagnostics. Suggestions only: nothing is merged here."""
import difflib, re
import numpy as np, pandas as pd
from core.data_profiler import kind_of

def _norm(v: pd.Series): return v.str.strip().str.lower().str.replace(r"\s+", " ", regex=True)

def profile(s, rare_pct=1.0):
    v = s.dropna().astype(str); n = len(v); counts = v.value_counts(); k = len(counts)
    if n == 0: return {"n": 0, "unique": 0, "counts": counts}
    p = counts / n; ent = float(-(p * np.log2(p)).sum()); norm_ent = ent / np.log2(k) if k > 1 else 0.0
    nv = _norm(v); groups = v.groupby(nv).nunique(); rare = counts[(counts / n * 100 < rare_pct) | (counts == 1)]
    return {"n": n, "unique": k, "cardinality_pct": round(k / n * 100, 2), "counts": counts, "top": counts.index[0], "top_share": float(p.iloc[0]),
            "ratio_top_second": float(counts.iloc[0] / counts.iloc[1]) if k > 1 else np.inf, "entropy": ent, "norm_entropy": norm_ent,
            "empty_strings": int((v.str.strip() == "").sum()), "whitespace": int((v != v.str.strip()).sum()), "variant_groups": int((groups > 1).sum()),
            "rare": rare, "rare_share": float(rare.sum() / n)}

def overview(df, max_unique_for_category=None):
    rows = []
    for c in df.columns:
        if kind_of(df[c]) not in ("categorical", "text"): continue
        p = profile(df[c]); 
        if not p["n"]: rows.append({"Column": c, "Unique": 0, "Flag": "all missing"}); continue
        flags = []
        if p["unique"] == 1: flags.append("constant")
        if p["cardinality_pct"] > 90 and p["n"] > 20: flags.append("identifier-like")
        if p["top_share"] > 0.9 and p["unique"] > 1: flags.append("highly imbalanced")
        if p["variant_groups"]: flags.append("spelling variants")
        if p["whitespace"] or p["empty_strings"]: flags.append("spaces/empty strings")
        rows.append({"Column": c, "Unique": p["unique"], "Cardinality %": p["cardinality_pct"], "Top value": str(p["top"])[:30], "Top share %": round(p["top_share"] * 100, 1),
                     "Diversity (0-1)": round(p["norm_entropy"], 2), "Empty strings": p["empty_strings"], "Whitespace issues": p["whitespace"],
                     "Spelling variant groups": p["variant_groups"], "Rare categories": len(p["rare"]), "Flag": ", ".join(flags)})
    return pd.DataFrame(rows)

def pareto(s, top=20):
    c = s.dropna().astype(str).value_counts(); tot = c.sum()
    t = c.head(top).rename_axis("Category").reset_index(name="Count"); t["Cumulative %"] = (t["Count"].cumsum() / tot * 100).round(2); return t, int(len(c) - len(t))

def frequency_of_frequencies(s):
    """How many categories appear once, twice, ... (shows the rare tail)."""
    c = s.dropna().astype(str).value_counts(); return c.value_counts().sort_index().rename_axis("Times a category appears").reset_index(name="Categories")

def similar_values(s, cutoff=0.85, max_values=300):
    """Possible spelling matches (suggestions only). Pairs that differ only by case/spacing are marked as such."""
    c = s.dropna().astype(str).str.strip().value_counts().head(max_values); vals = list(c.index); out = []
    key = {v: re.sub(r"\s+", " ", v.lower()) for v in vals}
    for i, a in enumerate(vals):
        for b in vals[i + 1:]:
            if key[a] == key[b]: out.append((a, b, 1.0, "case/spacing only", int(c[a]), int(c[b]))); continue
            if abs(len(key[a]) - len(key[b])) > 3: continue
            r = difflib.SequenceMatcher(None, key[a], key[b]).ratio()
            if r >= cutoff: out.append((a, b, round(r, 3), "similar spelling", int(c[a]), int(c[b])))
    return pd.DataFrame(out, columns=["Value A", "Value B", "Similarity", "Type", "Count A", "Count B"]).sort_values("Similarity", ascending=False).reset_index(drop=True)
