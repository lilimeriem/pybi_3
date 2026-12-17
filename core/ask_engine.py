"""Deterministic, approved dataset analyses for Ask PyBI. No model-generated code runs."""
import json
import numpy as np
import pandas as pd
from core import quality_engine as quality
from core.data_profiler import kind_of


def _plain(value):
    if isinstance(value, (np.integer,)): return int(value)
    if isinstance(value, (np.floating,)): return None if not np.isfinite(value) else float(value)
    if pd.isna(value): return None
    if hasattr(value, "isoformat"): return value.isoformat()
    return str(value) if not isinstance(value, (str, int, float, bool, type(None))) else value


def _column(question, cols):
    q = question.casefold()
    matches = [c for c in cols if str(c).casefold() in q]
    matches.sort(key=lambda c: len(str(c)), reverse=True)
    if not matches: return None, False
    best = [c for c in matches if len(str(c)) == len(str(matches[0]))]
    return (best[0], False) if len(best) == 1 else (None, True)


def analyze(df: pd.DataFrame, question: str) -> dict:
    """Return compact factual evidence from a small set of safe, deterministic operations."""
    q = (question or "").strip().casefold()
    if not q: raise ValueError("Enter a question.")
    numeric = [c for c in df.columns if kind_of(df[c]) == "numeric"]
    categorical = [c for c in df.columns if kind_of(df[c]) in ("categorical", "text")]
    col, ambiguous = _column(q, list(df.columns))
    if ambiguous: return {"kind":"clarify", "message":"The question mentions more than one equally specific column. Ask about one column at a time.", "evidence":{}}
    if any(k in q for k in ("correlat", "related", "relationship between")):
        if len(numeric) < 2: return {"kind":"correlation", "message":"At least two numeric columns are needed for correlation.", "evidence":{}}
        corr = df[numeric].corr(method="pearson"); pairs=[]
        for i,a in enumerate(numeric):
            for b in numeric[i+1:]:
                vals=df[[a,b]].replace([np.inf,-np.inf],np.nan).dropna()
                if len(vals)>1 and pd.notna(corr.loc[a,b]): pairs.append({"Column A":a,"Column B":b,"Pearson r":float(corr.loc[a,b]),"Valid rows":len(vals)})
        pairs.sort(key=lambda x:abs(x["Pearson r"]),reverse=True)
        return {"kind":"correlation","message":"Pairwise Pearson correlation; this describes association and does not establish causation.","evidence":{"top_pairs":pairs[:10],"method":"Pearson"}}
    if "missing" in q or "null" in q or "incomplete" in q:
        m=quality.missing_table(df).sort_values("Missing",ascending=False)
        return {"kind":"missing","message":"Missing-value counts computed from the active working dataset.","evidence":{"total_missing":int(df.isna().sum().sum()),"columns":m.head(20).to_dict("records")}}
    if "duplicate" in q or "repeated row" in q:
        return {"kind":"duplicates","message":"Exact full-row duplicate counts from the active working dataset.","evidence":{"duplicate_rows":int(df.duplicated().sum()),"rows_in_duplicate_groups":int(df.duplicated(keep=False).sum()),"total_rows":len(df)}}
    if col and col in numeric and any(k in q for k in ("highest","maximum","largest","maximum value","lowest","minimum","smallest","average","mean","median","distribution","describe")):
        s=pd.to_numeric(df[col],errors="coerce").replace([np.inf,-np.inf],np.nan).dropna()
        if not len(s): return {"kind":"numeric_summary","message":f"'{col}' has no finite numeric values.","evidence":{}}
        maximum=any(k in q for k in ("highest","maximum","largest")); minimum=any(k in q for k in ("lowest","minimum","smallest"))
        if maximum or minimum:
            value=s.max() if maximum else s.min()
            return {"kind":"extreme","message":f"Exact {'maximum' if maximum else 'minimum'} for '{col}'.","evidence":{"column":col,"value":_plain(value),"matching_rows":int((pd.to_numeric(df[col],errors='coerce')==value).sum())}}
        return {"kind":"numeric_summary","message":f"Descriptive statistics for '{col}' using all finite numeric values.","evidence":{"column":col,"count":len(s),"mean":float(s.mean()),"median":float(s.median()),"std":_plain(s.std()),"min":float(s.min()),"q1":float(s.quantile(.25)),"q3":float(s.quantile(.75)),"max":float(s.max()),"missing":int(df[col].isna().sum())}}
    if col and col in categorical and any(k in q for k in ("most common","most frequent","category","categories","count","popular","frequency")):
        counts=df[col].dropna().astype(str).value_counts().head(20)
        return {"kind":"category_frequency","message":f"Exact category frequencies for '{col}' (top 20).","evidence":{"column":col,"top_values":[{"value":str(k),"count":int(v)} for k,v in counts.items()],"non_missing":int(df[col].notna().sum())}}
    schema=[{"column":str(c),"type":kind_of(df[c]),"missing":int(df[c].isna().sum()),"unique":int(df[c].nunique(dropna=True))} for c in df.columns[:40]]
    if len(df.columns)>40: schema.append({"note":f"{len(df.columns)-40} additional columns omitted from the prompt."})
    return {"kind":"dataset_summary","message":"Dataset structure and compact descriptive summary computed from all rows.","evidence":{"rows":len(df),"columns":len(df.columns),"missing_cells":int(df.isna().sum().sum()),"duplicate_rows":int(df.duplicated().sum()),"columns":schema}}


def evidence_json(result: dict) -> str:
    return json.dumps(result, ensure_ascii=False, default=_plain, allow_nan=False)
