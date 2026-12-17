"""Data Quality: DIAGNOSIS only. Fixes live in Cleaning & Transforming (recommendations open it, never run anything)."""
import uuid
import numpy as np, pandas as pd, plotly.express as px, plotly.graph_objects as go, streamlit as st
from components import state, tables, cards, theme
from config import THEMES
from core import quality_engine as q, diagnostics as dg, category_engine as cat, timeseries_engine as ts, rules_engine as rl, filter_engine as fe, recommendations as rc
from core.data_profiler import column_summary, columns_of_kind, kind_of

def _pal(): return THEMES[theme.get_theme()]
def _inf(df): return df.replace([np.inf, -np.inf], np.nan)
def _show(df, nd=4): return _inf(df.round(nd)) if len(df) else df
def _samp(df, n=q.MAX_PLOT_ROWS, note=True):
    s, was = q.sample_for_plot(df, n)
    if was and note: st.caption(f"Chart shows a random sample of {n:,} of {len(df):,} rows. Tables and statistics use all rows.")
    return s
def _download(df, name, key): st.download_button("Download chart data (CSV)", df.to_csv(index=False).encode("utf-8"), f"{name}.csv", "text/csv", key=key, icon=":material/download:")
def _note(txt): st.caption("💡 " + txt)

LABELS = ["Quality Overview", "Missing Values", "Duplicates", "Numerical", "Outliers", "Categorical", "Validation", "Correlation", "Time Series", "Statistical Analysis"]

def render():
    ws = state.require()
    if not ws: return
    df, v = ws.df, ws.version
    fns = [_overview, _missing, _duplicates, _numerical, _outliers, _categorical, _validation, _correlation, _time, _stats]
    for t, f in zip(st.tabs(LABELS, key="q_tabs", on_change="rerun"), fns):
        with t:
            if getattr(t, "open", True): f(df, v)

# ================================================================= overview
def _open_cleaning(op, params, tab): st.session_state["clean_target"] = {"op": op, "params": params, "tab": tab}; st.session_state["page"] = "cleaning"

def _overview(df, v):
    s = state.memo("score", lambda: q.quality_score(df)); c = st.columns(5)
    with c[0]: cards.kpi_card("Quality score (heuristic)", f"{s['score']}/100", "verified")
    for col, k in zip(c[1:], ["Completeness", "Uniqueness", "Validity", "Consistency"]):
        with col: cards.kpi_card(k, f"{s[k]}%", "check_circle")
    st.caption("Score = 35% completeness + 20% uniqueness + 25% validity + 20% consistency. It is a heuristic, not a certified measurement. Accuracy and timeliness are not measured: they need reference data or rules you define (see Validation → Rules). Outliers are shown separately because they are not necessarily errors.")
    recs = state.memo("recs", lambda: rc.build(df)); st_ = q.empty_structure(df); incomplete = int(df.drop(columns=st_["empty_columns"]).isna().any(axis=1).sum()); extra = q.duplicate_groups(df)["extra_rows"]
    m = st.columns(5); m[0].metric("Findings", len(recs)); m[1].metric("High severity", int((recs["Severity"] == "high").sum()) if len(recs) else 0)
    m[2].metric("Rows with missing values", f"{incomplete:,}", help="Ignoring completely empty columns"); m[3].metric("Extra duplicate rows", f"{extra:,}"); m[4].metric("Empty rows / columns", f"{st_['empty_rows']:,} / {len(st_['empty_columns'])}")
    if st_["empty_rows"] or st_["empty_columns"]: st.warning("This file contains completely empty rows and/or columns (common in spreadsheet exports). They inflate missing-value and duplicate counts. See the recommendations below.", icon=":material/warning:")
    sc = state.memo("colscore", lambda: q.column_scores(df)).sort_values("Score")
    st.markdown("#### Which columns need attention?")
    state.plot(px.bar(sc.head(25), x="Score", y="Column", orientation="h", hover_data=["Missing %", "Flagged %"]).update_xaxes(range=[0, 100]), "Quality score by column (lowest 25)")
    tables.render_table(sc)
    st.markdown("#### Recommended treatments")
    st.caption("Nothing runs automatically. 'Open' takes you to the technique with the column already selected; you still preview and confirm.")
    if recs.empty: st.success("No issues detected."); return
    for i, r in recs.head(30).iterrows():
        with st.container(border=True):
            a, b = st.columns([6, 1], vertical_alignment="center")
            a.markdown(f"**{r['Severity'].upper()}** · {r['Issue']} · `{r['Column']}` · {r['Affected']:,} affected  \n→ **{r['Recommended']}**  \n<span class='pybi-muted'>Why: {r['Reason']} · Side effects: {r['Side effects']}</span>", unsafe_allow_html=True)
            b.button("Open", key=f"rec_{v}_{i}", on_click=_open_cleaning, args=(r["op"], r["params"], r["tab"]), icon=":material/arrow_forward:")

# ================================================================= missing
def _missing(df, v):
    st_ = q.empty_structure(df); m = q.missing_table(df); total = int(m["Missing"].sum()); n = len(df); inc = int(df.drop(columns=st_["empty_columns"]).isna().any(axis=1).sum())
    c = st.columns(5); c[0].metric("Missing cells", f"{total:,}"); c[1].metric("% of all cells", f"{total / max(df.size, 1) * 100:.2f}%"); c[2].metric("Columns affected", int((m["Missing"] > 0).sum()))
    c[3].metric("Incomplete rows", f"{inc:,} ({inc / max(n, 1) * 100:.1f}%)", help="Ignoring completely empty columns"); c[4].metric("Complete rows", f"{n - inc:,}")
    if total == 0: st.success("No missing values in any column."); return
    sev = m[m["Missing %"] >= 50]
    if len(sev): st.warning("Severe missingness (≥ 50%): " + ", ".join(sev["Column"]), icon=":material/warning:")
    if st_["empty_rows"] or st_["empty_columns"]: st.info(f"{st_['empty_rows']:,} rows and {len(st_['empty_columns'])} columns are completely empty ({', '.join(map(str, st_['empty_columns'][:5]))}). They dominate the counts below. Use the switch to exclude them from pattern analysis.", icon=":material/info:")
    st.caption("Complete columns: " + (", ".join(m.loc[m["Missing"] == 0, "Column"]) or "none"))
    st.markdown("##### Which columns are most affected?"); state.plot(px.bar(m[m["Missing"] > 0].sort_values("Missing %"), x="Missing %", y="Column", orientation="h", hover_data=["Missing"]), f"Missing % by column · {n:,} rows"); _note("Long bars are columns to investigate first.")
    l, r = st.columns(2)
    with l:
        st.markdown("##### How many values are missing per row?"); state.plot(px.bar(q.row_missing_distribution(df), x="Missing in row", y="Rows"), "Rows by number of missing values")
    with r:
        st.markdown("##### Complete vs incomplete rows"); state.plot(px.pie(pd.DataFrame({"Type": ["Complete", "Incomplete"], "Rows": [n - inc, inc]}), names="Type", values="Rows", hole=.55), "Complete vs incomplete records")
    st.markdown("##### How is missingness spread across columns?"); state.plot(px.histogram(m, x="Missing %", nbins=10).update_layout(yaxis_title="Number of columns"), "Distribution of missing % across columns")
    excl = st.toggle("Exclude completely empty rows and columns from patterns", True, key=f"q_ex_{v}")
    base = df.drop(columns=st_["empty_columns"]).dropna(how="all") if excl else df
    cols_missing = [c for c in base.columns if base[c].isna().any()]
    if not cols_missing: st.success("After excluding empty rows/columns there are no missing values left."); return
    sel = st.multiselect("Columns for the matrix and patterns (empty = all columns with missing values)", cols_missing, key=f"q_mm_{v}"); show = sel or cols_missing
    if len(show) > 40: st.caption("Showing the 40 columns with most missing values."); show = list(base[show].isna().sum().sort_values(ascending=False).index[:40])
    st.markdown("##### Where are the gaps? (missingness matrix)"); samp, was = q.sample_for_plot(base[show], 300)
    if was: st.caption(f"Random sample of 300 of {len(base):,} rows, kept in original order.")
    short = [str(x)[:16] + ("…" if len(str(x)) > 16 else "") for x in show]
    fig = go.Figure(go.Heatmap(z=samp.isna().astype(int).values, x=short, y=[str(i) for i in samp.index], showscale=False, customdata=np.tile(np.array(show, dtype=object), (len(samp), 1)),
                               colorscale=[[0, _pal()["grid"]], [1, _pal()["pink"]]], hovertemplate="%{customdata}, row %{y}<extra></extra>"))
    fig.update_yaxes(autorange="reversed", showticklabels=False); fig.update_xaxes(tickangle=-45); state.plot(fig, "Missingness matrix (pink = missing)")
    st.markdown("##### Which columns are missing together?"); pat = q.missing_patterns(base[show]); tables.render_table(pat); _download(pat, "missing_patterns", f"q_dl_pat_{v}")
    try:
        co = q.missing_cooccurrence(base[show]); state.plot(px.imshow(co, zmin=-1, zmax=1, color_continuous_scale="RdBu_r", text_auto=".2f" if len(co) <= 12 else False), "Co-occurrence of missing values")
        _note("Near +1: the columns tend to be missing in the same rows (often one cause, e.g. a failed sensor).")
    except ValueError as e: st.caption(str(e))
    with st.expander("Does missingness in one column go with another column? (optional comparison)"):
        a = st.selectbox("Column with missing values", cols_missing, key=f"q_cm_a_{v}"); b = st.selectbox("Compare against", [c for c in base.columns if c != a], key=f"q_cm_b_{v}")
        try: tables.render_table(_show(q.missingness_vs(base, a, b), 3)); st.caption("Descriptive only: differences hint at a pattern but do not prove why values are missing.")
        except ValueError as e: st.caption(str(e))

# ================================================================= duplicates
def _duplicates(df, v):
    st_ = q.empty_structure(df); cols = st.multiselect("Detect duplicates using these columns (empty = full rows)", list(df.columns), key=f"q_dup_{v}")
    g = q.duplicate_groups(df, cols or None); n = max(len(df), 1)
    c = st.columns(5); c[0].metric("Rows checked", f"{len(df):,}"); c[1].metric("Duplicate groups", f"{g['groups']:,}"); c[2].metric("Rows in duplicate groups", f"{g['rows_in_groups']:,}")
    c[3].metric("Extra copies (removable)", f"{g['extra_rows']:,}"); c[4].metric("Extra copies %", f"{g['extra_rows'] / n * 100:.2f}%")
    st.caption("Compared on: " + (", ".join(cols) if cols else "all columns") + ". *Rows in duplicate groups* counts every copy including the first; *extra copies* are the ones you could remove while keeping one of each. Duplicate groups = distinct repeated records.")
    if st_["empty_rows"] and not cols: st.info(f"{st_['empty_rows']:,} completely empty rows are counted as duplicates of each other. Removing empty rows first gives a clearer picture.", icon=":material/info:")
    ids = q.duplicate_info(df)["id_like"]
    if ids: st.caption("Possible identifier columns (all values distinct): " + ", ".join(map(str, ids)))
    if g["groups"] == 0: st.success("No duplicate records for this selection.")
    else:
        l, r = st.columns(2)
        with l: state.plot(px.pie(pd.DataFrame({"Type": ["Unique (appear once)", "First copy of repeated record", "Extra copies"], "Rows": [g["unique_rows"], g["groups"], g["extra_rows"]]}), names="Type", values="Rows", hole=.55), "Unique vs repeated records")
        with r:
            sz = g["sizes"].rename_axis("Copies of the record").reset_index(name="Groups"); few = len(sz) <= 15
            if len(sz) == 1: st.markdown("##### Duplicate group sizes"); st.info(f"All {int(sz['Groups'].iloc[0]):,} duplicate group(s) have {int(sz['Copies of the record'].iloc[0]):,} copies each.")
            fig = px.bar(sz, x="Copies of the record", y="Groups")
            if few: fig.update_xaxes(type="category")
            if sz["Groups"].max() / max(sz["Groups"].min(), 1) > 50: fig.update_yaxes(type="log", title="Groups (log scale)")
            if len(sz) > 1: state.plot(fig, "Duplicate group sizes"); _note("Each bar = how many groups have that many copies.")
        top = g["top"].reset_index(); top.columns = [*top.columns[:-1], "Copies"]; key_cols = list(top.columns[:-1])
        allna = top[key_cols].isna().all(axis=1); 
        if allna.any(): st.caption(f"The most repeated 'record' is completely empty ({int(top.loc[allna, 'Copies'].iloc[0]):,} copies); it is hidden from this chart.")
        top = top[~allna].head(10)
        if len(top):
            keys = top[key_cols].astype(object).where(top[key_cols].notna(), "∅").astype(str); top["Record"] = keys.iloc[:, :4].agg(" | ".join, axis=1).str.slice(0, 70)
            fig = px.bar(top.sort_values("Copies"), x="Copies", y="Record", orientation="h")
            if top["Copies"].max() / max(top["Copies"].min(), 1) > 20: fig.update_xaxes(type="log", title="Copies (log scale)")
            state.plot(fig, "Most repeated records (first 4 columns shown)")
        inc = st.checkbox("Include completely empty rows in the preview", False, key=f"q_dinc_{v}")
        st.markdown("##### Affected records (largest duplicate groups first, first 100)"); pv = q.duplicate_preview(df, cols or None, inc)
        tables.render_table(pv) if len(pv) else st.info("No duplicate records other than completely empty rows.")
    st.markdown("##### Uniqueness by column"); u = q.uniqueness_by_column(df); tables.render_table(u)
    state.plot(px.bar(u.sort_values("Distinct %"), x="Distinct %", y="Column", orientation="h").update_xaxes(range=[0, 100]), "Share of distinct values per column"); _note("Columns near 100% behave like identifiers; low % means many repeated values.")

# ================================================================= numerical
NUM_CHARTS = {"Histogram + density": "Shape of the distribution: peaks, spread, skew.", "Box plot": "Median, quartiles and points beyond the whiskers.",
              "Violin plot": "Distribution shape and density combined with a box plot.", "ECDF": "Share of values at or below each value; good for percentiles.",
              "Q-Q plot": "Points near the line ⇒ approximately normal; curves show skew or heavy tails.", "Density by category": "Compares the distribution across groups of a category.", "Compare columns (ECDF)": "Overlays several numeric columns."}

def _numerical(df, v):
    nt = state.memo("numtab", lambda: dg.numeric_table(df))
    if nt.empty: st.info("This dataset has no numeric columns."); return
    st.markdown("##### Numerical summary"); tables.render_table(_show(nt)); _note("Statistics use all finite values. Flags: constant, near-constant (≥95% one value), skewed (|skew| > 1), many zeros, infinite values.")
    sk = nt.dropna(subset=["Skewness"]) if "Skewness" in nt else nt.head(0)
    if len(sk) > 1: state.plot(px.bar(sk.sort_values("Skewness"), x="Skewness", y="Column", orientation="h"), "Skewness by column"); _note("|skew| above 1 suggests a long tail; consider a log transform or the median instead of the mean.")
    num = list(nt["Column"]); c = st.columns([2, 2]); col = c[0].selectbox("Column", num, key=f"q_nc_{v}"); chart = c[1].selectbox("Chart", list(NUM_CHARTS), key=f"q_nch_{v}"); st.caption(NUM_CHARTS[chart])
    x = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna(); st.caption(f"{len(x):,} finite values used")
    if len(x) < 3: st.info("Not enough values."); return
    k, _ = dg.modality(x); r = nt[nt["Column"] == col].iloc[0]
    if k and k > 1: st.info(f"The density curve shows {k} clear peaks: the data may mix several groups (possible multimodality).", icon=":material/info:")
    if r.get("Flags"): st.caption("Flags: " + str(r["Flags"]))
    try:
        if chart == "Histogram + density":
            h = _samp(pd.DataFrame({col: x}), 200000); fig = px.histogram(h, x=col, histnorm="probability density", nbins=40)
            try: g, y = dg.density(x); fig.add_trace(go.Scatter(x=g, y=y, mode="lines", name="Density", line=dict(color=_pal()["pink"]))); _download(pd.DataFrame({"x": g, "density": y}), f"density_{col}", f"q_dl_d_{v}")
            except ValueError: pass
            state.plot(fig, f"{col}: histogram with density")
        elif chart == "Box plot": state.plot(px.box(_samp(pd.DataFrame({col: x})), y=col, points="outliers"), f"{col}: box plot")
        elif chart == "Violin plot": state.plot(px.violin(_samp(pd.DataFrame({col: x})), y=col, box=True, points=False), f"{col}: violin plot")
        elif chart == "ECDF":
            ex, ey = dg.ecdf(x); idx = np.unique(np.linspace(0, len(ex) - 1, min(len(ex), 2000)).astype(int)); fig = go.Figure(go.Scatter(x=ex[idx], y=ey[idx], mode="lines", line_shape="hv"))
            fig.update_yaxes(title="Share of values ≤ x", tickformat=".0%"); state.plot(fig, f"{col}: ECDF"); _download(pd.DataFrame({"x": ex[idx], "ecdf": ey[idx]}), f"ecdf_{col}", f"q_dl_e_{v}")
        elif chart == "Q-Q plot":
            th, od, sl, ic, rr = dg.qq(x); fig = go.Figure(go.Scatter(x=th, y=od, mode="markers", name="Data")); xs = np.array([th.min(), th.max()])
            fig.add_trace(go.Scatter(x=xs, y=ic + sl * xs, mode="lines", name="Normal reference", line=dict(color=_pal()["pink"]))); fig.update_layout(xaxis_title="Theoretical quantiles", yaxis_title="Sample quantiles"); state.plot(fig, f"{col}: Q-Q plot (r = {rr:.3f})")
        elif chart == "Density by category":
            cats = [c2 for c2 in columns_of_kind(df, ("categorical",)) if 2 <= df[c2].nunique() <= 12]
            if not cats: st.info("Needs a categorical column with 2–12 categories."); return
            g = st.selectbox("Group by", cats, key=f"q_ng_{v}"); d = _samp(df[[col, g]].dropna()); state.plot(px.violin(d, x=g, y=col, box=True, points=False), f"{col} by {g}")
        else:
            others = st.multiselect("Columns to compare", num, default=num[:3], key=f"q_nm_{v}", max_selections=6); fig = go.Figure()
            for o in others:
                ex, ey = dg.ecdf(df[o]); idx = np.unique(np.linspace(0, len(ex) - 1, min(len(ex), 1000)).astype(int)); fig.add_trace(go.Scatter(x=ex[idx], y=ey[idx], mode="lines", name=str(o)))
            fig.update_yaxes(tickformat=".0%"); state.plot(fig, "ECDF comparison (different units share one axis)"); _note("Columns on very different scales are hard to compare this way; use standardization first.")
    except ValueError as e: st.info(str(e))

# ================================================================= outliers
def _outliers(df, v):
    num = columns_of_kind(df, ("numeric",))
    if not num: st.info("This dataset has no numeric columns."); return
    c = st.columns([2, 2, 2, 2]); name = c[0].selectbox("Method", ["IQR", "Z-score", "MAD", "Percentile", "User-defined limits"], key=f"q_om_{v}"); col = c[1].selectbox("Column", num, key=f"q_oc_{v}")
    kw = {}
    if name in ("IQR", "Z-score", "MAD"): m, k0 = q.METHODS[name]; kw = {"k": c[2].number_input("Threshold k", value=k0, min_value=0.1, key=f"q_ok_{v}_{m}")}; expl = q.EXPLAIN[m]
    elif name == "Percentile": m = "percentile"; kw = {"lo_pct": c[2].number_input("Lower %", value=1.0, key=f"q_pl_{v}"), "hi_pct": c[3].number_input("Upper %", value=99.0, key=f"q_ph_{v}")}; expl = "Flags values below the lower or above the upper percentile (e.g. the extreme 1% on each side)."
    else:
        m = "custom"; lo_t = c[2].text_input("Lower limit", key=f"q_ul_{v}", placeholder="none"); hi_t = c[3].text_input("Upper limit", key=f"q_uh_{v}", placeholder="none")
        try: kw = {"lo": float(lo_t) if lo_t.strip() else None, "hi": float(hi_t) if hi_t.strip() else None}
        except ValueError: st.error("Limits must be numbers."); return
        expl = "Flags values outside limits you define from your knowledge of the data."
    st.info(f"**{name}:** {expl}", icon=":material/info:"); x = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
    try: lo, hi = q.bounds_any(x, m, **kw); mask = q.mask_any(x, m, **kw)
    except ValueError as e: st.warning(str(e)); return
    d = st.columns(5); d[0].metric("Outliers", f"{int(mask.sum()):,}"); d[1].metric("% of values", f"{mask.mean() * 100:.2f}%" if len(x) else "0%"); d[2].metric("Lower boundary", "none" if np.isinf(lo) else f"{lo:.4g}"); d[3].metric("Upper boundary", "none" if np.isinf(hi) else f"{hi:.4g}"); d[4].metric("Values used", f"{int(x.notna().sum()):,}")
    if x.notna().sum() < 4 or (np.isinf(lo) and np.isinf(hi)): st.warning("Not enough variation or values to detect outliers with this method.")
    st.caption("A statistical outlier is an unusual value, not necessarily a mistake: it may be a genuine rare event. Nothing is changed here.")
    flag = np.where(mask, "Outlier", "Normal"); pdf = _samp(pd.DataFrame({col: x, "Flag": flag}).dropna(subset=[col])); cmap = {"Normal": _pal()["primary"], "Outlier": _pal()["pink"]}
    t = st.tabs(["Box & violin", "Histogram", "Scatter", "Compare methods", "Outliers by column", "Multivariate (optional)"], key="q_otabs", on_change="rerun")
    with t[0]:
        if getattr(t[0], "open", True):
            a, b = st.columns(2)
            with a: state.plot(px.box(pdf, y=col, points="outliers"), "Quartiles and extremes")
            with b: state.plot(px.violin(pdf, y=col, box=True, points=False), "Shape of the distribution")
    with t[1]:
        if getattr(t[1], "open", True): state.plot(px.histogram(pdf, x=col, color="Flag", color_discrete_map=cmap, barmode="overlay", opacity=.8), f"{col}: outliers highlighted")
    with t[2]:
        if getattr(t[2], "open", True):
            others = [c2 for c2 in num if c2 != col]
            if not others: st.info("A second numeric column is needed.")
            else:
                y = st.selectbox("Compare with", others, key=f"q_os_{v}"); sc = _samp(pd.DataFrame({col: x, y: pd.to_numeric(df[y], errors="coerce"), "Flag": flag}).dropna(subset=[col, y]))
                state.plot(px.scatter(sc, x=col, y=y, color="Flag", color_discrete_map=cmap, opacity=.7), f"{y} vs {col}")
    with t[3]:
        if getattr(t[3], "open", True): tables.render_table(_show(q.compare_methods(x)).fillna("none")); st.caption("Methods disagree when the data is skewed or has heavy tails; MAD and percentiles are the least affected by extreme values.")
    with t[4]:
        if getattr(t[4], "open", True):
            if m in ("custom",): st.info("Outlier counts per column need a method that adapts to each column. Choose IQR, Z-score, MAD or Percentile.")
            else:
                rows = [{"Column": cc, "Outliers": int(q.mask_any(df[cc], m, **kw).sum()), "Outliers %": round(q.mask_any(df[cc], m, **kw).mean() * 100, 2)} for cc in num]; o = pd.DataFrame(rows)
                state.plot(px.bar(o.sort_values("Outliers %"), x="Outliers %", y="Column", orientation="h", hover_data=["Outliers"]), f"Outliers by column ({name})"); tables.render_table(o)
    with t[5]:
        if getattr(t[5], "open", True):
            st.caption("Isolation Forest finds rows that are unusual across several columns together. It does not run unless you press the button, uses up to 50,000 complete rows, and is a screening tool, not proof of errors.")
            cols_ = st.multiselect("Numeric columns", num, default=num[:4], key=f"q_if_c_{v}"); cont = st.slider("Expected share of anomalies", 0.001, 0.2, 0.01, key=f"q_if_k_{v}")
            if st.button("Run Isolation Forest", key=f"q_if_b_{v}"):
                try:
                    with st.spinner("Scoring rows…"): sc, an = q.isolation_forest(df, cols_, cont)
                    st.session_state[f"q_if_res_{v}"] = (sc, an)
                except ValueError as e: st.warning(str(e))
            res = st.session_state.get(f"q_if_res_{v}")
            if res:
                sc, an = res; st.write(f"Scored {len(sc):,} rows; {int(an.sum()):,} flagged as unusual."); tables.render_table(df.loc[an[an].index].assign(score=sc[an]).sort_values("score").head(50))
    if mask.any(): st.markdown("##### Example affected records (first 50)"); tables.render_table(df[mask].head(50))

# ================================================================= categorical
def _categorical(df, v):
    ov = state.memo("catov", lambda: cat.overview(df))
    if ov.empty: st.info("This dataset has no categorical or text columns."); return
    st.markdown("##### Categorical columns at a glance"); tables.render_table(ov); _note("Diversity 0 = one dominant category, 1 = perfectly even. 'Identifier-like' columns (almost all values different) are not useful as categories.")
    col = st.selectbox("Column", list(ov["Column"]), key=f"q_cc_{v}"); p = cat.profile(df[col])
    if not p["n"]: st.info("This column has no values."); return
    m = st.columns(5); m[0].metric("Distinct categories", f"{p['unique']:,}"); m[1].metric("Most frequent", str(p["top"])[:18]); m[2].metric("Top share", f"{p['top_share'] * 100:.1f}%"); m[3].metric("Diversity (0–1)", f"{p['norm_entropy']:.2f}"); m[4].metric("Rare categories", f"{len(p['rare']):,}")
    w = st.columns(3); w[0].metric("Empty strings", p["empty_strings"]); w[1].metric("Values with extra spaces", p["whitespace"]); w[2].metric("Spelling-variant groups", p["variant_groups"])
    t = st.tabs(["Frequency", "Pareto", "Treemap", "Rare tail", "Compare", "Spelling suggestions"], key="q_ctabs", on_change="rerun")
    top_n = 20
    with t[0]:
        if getattr(t[0], "open", True):
            top_n = st.slider("Categories to show", 5, 50, 15, key=f"q_cn_{v}"); mode = st.radio("Show", ["Count", "% of records"], horizontal=True, key=f"q_cmode_{v}")
            c_ = p["counts"].head(top_n).rename_axis("Category").reset_index(name="Count"); c_["Category"] = c_["Category"].astype(str).str.slice(0, 40); c_["% of records"] = (c_["Count"] / p["n"] * 100).round(2)
            state.plot(px.bar(c_.sort_values(mode if mode == "Count" else "% of records"), x=mode, y="Category", orientation="h"), f"{col}: top {len(c_)} of {p['unique']:,} categories ({p['n']:,} records)"); _download(c_, f"freq_{col}", f"q_dl_f_{v}")
            if p["unique"] > top_n: st.caption(f"{p['unique'] - top_n:,} further categories not shown.")
    with t[1]:
        if getattr(t[1], "open", True):
            pt, rest = cat.pareto(df[col], 20); pt["Category"] = pt["Category"].astype(str).str.slice(0, 30); fig = go.Figure(go.Bar(x=pt["Category"], y=pt["Count"], name="Count"))
            fig.add_trace(go.Scatter(x=pt["Category"], y=pt["Cumulative %"], name="Cumulative %", yaxis="y2", mode="lines+markers", line=dict(color=_pal()["pink"])))
            fig.update_layout(yaxis2=dict(overlaying="y", side="right", range=[0, 100], title="Cumulative %"), xaxis_tickangle=-45); state.plot(fig, f"Pareto chart: {col}"); _note("Shows how few categories account for most records.")
    with t[2]:
        if getattr(t[2], "open", True):
            if not 3 <= p["unique"] <= 2000: st.info("A treemap needs between 3 and 2,000 categories. It shows the top 100.")
            else:
                tm = p["counts"].head(100).rename_axis("Category").reset_index(name="Count"); tm["Category"] = tm["Category"].astype(str); state.plot(px.treemap(tm, path=["Category"], values="Count"), f"{col}: share of records (top {len(tm)})")
    with t[3]:
        if getattr(t[3], "open", True):
            ff = cat.frequency_of_frequencies(df[col]); state.plot(px.bar(ff.head(40), x="Times a category appears", y="Categories"), "How many categories are rare?")
            st.write(f"{len(p['rare']):,} rare categories (under 1% of records, or appearing once) cover {p['rare_share'] * 100:.1f}% of records."); tables.render_table(p["rare"].head(30).rename_axis("Category").reset_index(name="Count"))
            st.caption("Use *Group rare categories* in Cleaning & Transforming if you want to combine them.")
    with t[4]:
        if getattr(t[4], "open", True):
            others = [c2 for c2 in ov["Column"] if c2 != col and df[c2].nunique() <= 12]
            if p["unique"] > 15 or not others: st.info("Needs a column with at most 15 categories and a second categorical column with at most 12.")
            else:
                o = st.selectbox("Compare with", others, key=f"q_cx_{v}"); ct = pd.crosstab(df[col].astype(str), df[o].astype(str), normalize="index").mul(100).round(1).reset_index().melt(id_vars=col, var_name=o, value_name="% within category")
                state.plot(px.bar(ct, x=col, y="% within category", color=o, barmode="stack"), f"{o} within each {col} (100% stacked)")
    with t[5]:
        if getattr(t[5], "open", True):
            if p["unique"] > 2000: st.info("Too many distinct values for spelling comparison.")
            else:
                sim = cat.similar_values(df[col]); st.caption("Suggestions only. Nothing is merged automatically: review each pair, then use *Merge categories* or *Category normalization* in Cleaning & Transforming.")
                tables.render_table(sim.head(100)) if len(sim) else st.success("No similar spellings found among the 300 most frequent values.")

# ================================================================= validation
def _validation(df, v):
    t = st.tabs(["Types & formats", "Rules you define"], key="q_vtabs", on_change="rerun")
    with t[0]:
        if getattr(t[0], "open", True):
            ti = q.type_integrity(df); st.markdown("##### Type integrity"); tables.render_table(ti) if len(ti) else st.success("No columns store numbers or dates as text.")
            val = state.memo("val", lambda: q.validation_report(df))
            if val.empty: st.success("No invalid values or unexpected formats found.")
            else:
                c = st.columns(4); c[0].metric("Issues", len(val)); c[1].metric("Columns affected", val["Column"].nunique()); c[2].metric("Affected values", f"{int(val['Count'].sum()):,}"); c[3].metric("High severity", int((val["Severity"] == "high").sum()))
                st.caption("Findings come from evidence in your data: types, spelling groups, repeated placeholder codes. Negative values are only flagged when the column is almost entirely non-negative. 'Fix with' points to the technique in Cleaning & Transforming.")
                tables.render_table(val.sort_values("Count", ascending=False))
    with t[1]:
        if getattr(t[1], "open", True): _rules(df, v)

def _simple_cond(df, label, key):
    cols = list(df.columns); a, b, c = st.columns(3); col = a.selectbox(f"{label}: column", cols, key=key + "c"); kind = fe.filter_kind(df, col)
    ops = fe.ops_for(kind); op = b.selectbox("operator", [k for k, _ in ops], format_func=dict(ops).get, key=key + "o"); cond = {"col": col, "op": op, "value": None, "value2": None, "values": []}
    if op not in fe.NO_VALUE:
        raw = c.text_input("value (comma-separated for 'is one of')", key=key + "v")
        if op in ("in", "notin"): cond["values"] = [x.strip() for x in raw.split(",") if x.strip()]
        else: cond["value"] = raw
        if op in fe.TWO_VALUE or (op == "between"): cond["value2"] = c.text_input("second value", key=key + "v2")
    return cond

def _rules(df, v):
    ws = state.get_ws(); rules = st.session_state.setdefault("rules", {"load": ws.load_id, "list": []})
    if rules["load"] != ws.load_id: rules.update({"load": ws.load_id, "list": []})
    st.caption("Define the rules YOU know to be true for this data (for example 'age must be between 0 and 120'). PyBI never invents business rules.")
    rtype = st.selectbox("Rule type", list(rl.RULE_TYPES), format_func=rl.RULE_TYPES.get, key=f"rl_t_{v}"); cols = list(df.columns); nums = columns_of_kind(df, ("numeric",)); p = {}; name = ""
    try:
        if rtype == "range": p["column"] = st.selectbox("Column", nums, key=f"rl_a_{v}"); lo = st.text_input("Minimum (empty = none)", key=f"rl_lo_{v}"); hi = st.text_input("Maximum (empty = none)", key=f"rl_hi_{v}"); p["min"] = float(lo) if lo.strip() else None; p["max"] = float(hi) if hi.strip() else None
        elif rtype == "nonneg": p["column"] = st.selectbox("Column", nums, key=f"rl_a_{v}")
        elif rtype == "notnull": p["column"] = st.selectbox("Column", cols, key=f"rl_a_{v}")
        elif rtype == "unique": p["columns"] = st.multiselect("Column(s) that must be unique together", cols, key=f"rl_a_{v}")
        elif rtype == "allowed": p["column"] = st.selectbox("Column", cols, key=f"rl_a_{v}"); p["values"] = [x.strip() for x in st.text_input("Allowed values (comma-separated)", key=f"rl_av_{v}").split(",") if x.strip()]
        elif rtype == "format": p["column"] = st.selectbox("Column", cols, key=f"rl_a_{v}"); p["pattern"] = st.text_input("Pattern (regular expression, whole value must match)", key=f"rl_p_{v}")
        elif rtype == "date_order": p["start"] = st.selectbox("Start date column", cols, key=f"rl_s_{v}"); p["end"] = st.selectbox("End date column", cols, key=f"rl_e_{v}")
        elif rtype == "compare": a, o, b = st.columns(3); p["a"] = a.selectbox("A", nums, key=f"rl_a_{v}"); p["op"] = o.selectbox("must be", list(rl.CMP), index=1, key=f"rl_o_{v}"); p["b"] = b.selectbox("B", nums, key=f"rl_b_{v}")
        elif rtype == "formula": a, b, o, c = st.columns(4); p["a"] = a.selectbox("A =", nums, key=f"rl_a_{v}"); p["b"] = b.selectbox("B", nums, key=f"rl_b_{v}"); p["op"] = o.selectbox("op", list(rl.OPS), key=f"rl_o_{v}"); p["c"] = c.selectbox("C", nums, key=f"rl_c_{v}"); p["tol"] = st.number_input("Tolerance", 0.0, 1.0, 0.01, key=f"rl_tol_{v}")
        elif rtype == "conditional": p["if"] = _simple_cond(df, "IF", f"rl_if_{v}"); p["then"] = _simple_cond(df, "THEN it must hold that", f"rl_th_{v}")
    except ValueError: st.error("Enter valid numbers."); return
    except Exception as e: st.info(f"This rule type needs suitable columns ({e})."); return
    name = st.text_input("Rule name", key=f"rl_n_{v}_{rtype}", placeholder="e.g. Age in range")
    if st.button("Add rule", type="primary", key=f"rl_add_{v}", disabled=not name.strip()): rules["list"].append({"id": uuid.uuid4().hex[:8], "name": name.strip(), "type": rtype, "params": p}); st.rerun()
    if not rules["list"]: st.caption("No rules defined yet."); return
    res, masks = rl.run(df, rules["list"]); st.markdown("##### Rule results"); tables.render_table(res)
    for r in rules["list"]:
        c = st.columns([5, 1], vertical_alignment="center"); m = masks.get(r["id"])
        with c[0].expander(f"{r['name']} — " + ("cannot run" if m is None else f"{int(m.sum()):,} violation(s)")):
            if m is not None and m.any(): tables.render_table(df[m].head(100)); st.download_button("Download violating rows", df[m].to_csv(index=False).encode("utf-8"), f"violations_{r['name']}.csv", key=f"rl_dl_{r['id']}"); st.caption("To correct them use *Replace values where condition holds* or *Apply user-defined limits* in Cleaning & Transforming.")
            elif m is not None: st.success("No violations.")
        c[1].button("Remove", key=f"rl_rm_{r['id']}", on_click=lambda i=r["id"]: rules.update(list=[x for x in rules["list"] if x["id"] != i]))

# ================================================================= correlation
def _correlation(df, v):
    ok, excluded = q.usable_numeric(df)
    if excluded: st.caption("Not usable (constant or too few values): " + ", ".join(map(str, excluded)))
    if len(ok) < 2: st.info("At least two numeric columns with variation are needed."); return
    c = st.columns([3, 1, 1]); sel = c[0].multiselect("Variables to compare", ok, default=ok[:8], key=f"q_cv_{v}"); meth = c[1].selectbox("Method", ["pearson", "spearman", "kendall"], key=f"q_cm_{v}"); thr = c[2].slider("High |r|", .5, .99, .8, key=f"q_ct_{v}")
    if len(sel) < 2: st.info("Select at least two variables."); return
    if meth == "kendall" and len(df) > 20000: st.caption("Kendall is slow on large data; Pearson or Spearman is recommended.")
    cm = df[sel].corr(method=meth); state.plot(px.imshow(cm, zmin=-1, zmax=1, color_continuous_scale="RdBu_r", text_auto=".2f" if len(sel) <= 12 else False), f"{meth.title()} correlation ({len(sel)} variables)")
    pairs = q.correlation_pairs(df, sel, meth); st.markdown("##### Strongest relationships"); a, b = st.columns(2)
    with a: st.markdown("**Positive**"); tables.render_table(pairs[pairs["r"] > 0].head(5))
    with b: st.markdown("**Negative**"); tables.render_table(pairs[pairs["r"] < 0].head(5))
    high = pairs[pairs["|r|"] >= thr]
    if len(high): st.warning(f"{len(high)} pair(s) with |r| ≥ {thr:.2f}: possible redundant features. Highly related variables carry overlapping information (multicollinearity). Nothing is removed automatically.", icon=":material/warning:"); tables.render_table(high.head(15)); _download(high, "high_correlations", f"q_dl_hc_{v}")
    else: st.success(f"No pair reaches |r| ≥ {thr:.2f}.")
    st.markdown("##### Look at one relationship"); d1, d2 = st.columns(2); x = d1.selectbox("X", sel, key=f"q_sx_{v}"); y = d2.selectbox("Y", [s for s in sel if s != x], key=f"q_sy_{v}")
    dd = df[[x, y]].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    if len(dd) < 3 or dd[x].nunique() < 2: st.info("Not enough valid pairs for this combination.")
    else:
        sp = _samp(dd); fig = px.scatter(sp, x=x, y=y, opacity=.6); sl, ic = np.polyfit(dd[x], dd[y], 1); xs = np.array([dd[x].min(), dd[x].max()])
        fig.add_trace(go.Scatter(x=xs, y=ic + sl * xs, mode="lines", name="Trend line", line=dict(color=_pal()["pink"]))); state.plot(fig, f"{y} vs {x}"); r = dd[x].corr(dd[y], method=meth)
        st.write(f"**r = {r:.3f}** ({q.strength(r)}, {'positive' if r > 0 else 'negative'}) · method {meth} · {len(dd):,} valid observations. The trend line is a straight-line (least-squares) fit.")
    with st.expander("Relationship comparison: Pearson vs Spearman (detects non-linear links)"):
        if len(pairs) == 0: st.caption("No pairs.")
        else:
            pp = q.correlation_pairs(df, sel, "pearson").head(10)[["Variable A", "Variable B", "r"]].rename(columns={"r": "Pearson"}); pp["Spearman"] = [round(df[a][df[a].notna() & df[b].notna()].corr(df[b][df[a].notna() & df[b].notna()], method="spearman"), 4) for a, b in zip(pp["Variable A"], pp["Variable B"])]
            pp["Difference"] = (pp["Spearman"] - pp["Pearson"]).round(4); tables.render_table(pp); st.caption("A large difference suggests the relationship is monotonic but not a straight line, or driven by outliers.")
    if st.checkbox("Show scatter matrix", key=f"q_sm_{v}"):
        if len(sel) > 6: st.info("Choose at most 6 variables for a readable scatter matrix.")
        else: state.plot(px.scatter_matrix(q.sample_for_plot(df[sel].dropna(), 2000)[0], dimensions=sel, opacity=.5), "Scatter matrix (up to 2,000 rows)")
    with st.expander("Multicollinearity check (VIF)"):
        try: tables.render_table(_inf(q.vif(df, sel)).fillna("∞")); st.caption("VIF < 5 low · 5–10 moderate · > 10 high. High VIF means a column is largely predictable from the others: a warning for modelling, not an error in the data.")
        except ValueError as e: st.caption(str(e))
    st.caption("Correlation shows association, not cause. A high correlation does not mean a column is wrong or should be deleted; that is your decision (see Delete columns in Cleaning & Transforming).")

# ================================================================= time series
def _time(df, v):
    dcols = ts.date_columns(df)
    if not dcols: st.info("No date or time column was detected. If dates are stored as text in an unusual format, convert them in Cleaning & Transforming (Data type correction)."); return
    col = st.selectbox("Date column", dcols, key=f"q_tc_{v}")
    try: p = ts.profile(df[col])
    except ValueError as e: st.warning(str(e)); return
    st.caption(f"Interpreted as: {p['interpretation']}. The data itself is not changed.")
    m = st.columns(5); m[0].metric("Earliest", str(p["min"])[:19]); m[1].metric("Latest", str(p["max"])[:19]); m[2].metric("Span", str(p["span"]).split(".")[0]); m[3].metric("Missing / invalid dates", f"{p['missing']:,} / {p['invalid']:,}"); m[4].metric("Duplicate timestamps", f"{p['duplicate_timestamps']:,}")
    if not p["chronological"]: st.warning(f"Rows are not in chronological order ({p['unsorted_steps']:,} backward steps).", icon=":material/warning:")
    st.caption(f"Typical interval: {pd.to_timedelta(p['median_interval_s'], unit='s') if pd.notna(p['median_interval_s']) else 'n/a'} · {p['regular_pct']:.0f}% of steps are regular" if pd.notna(p["regular_pct"]) else "Not enough distinct timestamps to judge regularity.")
    t = st.tabs(["Records & values over time", "Gaps & missing periods", "Intervals & frequency", "Calendar", "Duplicate timestamps"], key="q_ttabs", on_change="rerun")
    with t[0]:
        if getattr(t[0], "open", True):
            try:
                cnt = ts.counts_by_period(df[col], p["freq"]); state.plot(px.line(cnt.rename("Records").reset_index().rename(columns={cnt.index.name or "index": "Period"}), x="Period", y="Records"), f"Records per {p['freq']} period"); _note("Dips to zero are missing periods.")
            except ValueError as e: st.info(str(e))
            nums = columns_of_kind(df, ("numeric",))
            if nums:
                y = st.selectbox("Plot a value over time", nums, key=f"q_tv_{v}")
                try: d, agg = ts.values_over_time(df, col, y); state.plot(px.line(d, x="Date", y=y), f"{y} over time" + (" (averaged to keep the chart readable)" if agg else "")); _download(d, f"{y}_over_time", f"q_dl_t_{v}")
                except ValueError as e: st.info(str(e))
    with t[1]:
        if getattr(t[1], "open", True):
            g = ts.gaps(df[col]); st.markdown("##### Largest gaps (longer than 1.5× the typical interval)"); tables.render_table(g.astype({"Length": str})) if len(g) else st.success("No unusual gaps.")
            try:
                full, miss = ts.missing_periods(df[col], p["freq"]); st.write(f"{len(miss):,} of {len(full):,} {p['freq']} periods contain no records.")
                if len(miss): fig = px.scatter(miss.rename("n").reset_index().rename(columns={"index": "Empty period"}), x="Empty period", y=[0] * len(miss)); fig.update_yaxes(visible=False); state.plot(fig, "Periods with no records")
            except ValueError as e: st.info(str(e))
    with t[2]:
        if getattr(t[2], "open", True):
            iv = ts.intervals(df[col])
            if len(iv) < 2: st.info("Not enough distinct timestamps.")
            else:
                fig = px.histogram(iv.rename("seconds").to_frame(), x="seconds", nbins=40)
                if iv.max() / max(iv.median(), 1e-9) > 20: fig.update_yaxes(type="log", title="Count (log scale)")
                state.plot(fig, "Seconds between consecutive timestamps")
            d = ts.as_datetime(df[col])[0].dropna(); a, b = st.columns(2)
            with a: state.plot(px.bar(d.dt.day_name().value_counts().reindex(["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]).fillna(0).rename_axis("Weekday").reset_index(name="Records"), x="Weekday", y="Records"), "Records by weekday")
            with b: state.plot(px.bar(d.dt.month.value_counts().sort_index().rename_axis("Month").reset_index(name="Records"), x="Month", y="Records"), "Records by month")
    with t[3]:
        if getattr(t[3], "open", True):
            try: mat, _ = ts.calendar_matrix(df[col]); state.plot(go.Figure(go.Heatmap(z=mat.values, y=["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"][: len(mat)], x=list(mat.columns), colorscale="Purples")).update_xaxes(title="Week"), "Records per day (calendar view)")
            except ValueError as e: st.info(str(e))
    with t[4]:
        if getattr(t[4], "open", True):
            d = ts.as_datetime(df[col])[0]; dup = d[d.duplicated(keep=False) & d.notna()]
            if dup.empty: st.success("No duplicate timestamps.")
            else:
                vc = dup.value_counts().head(20).rename_axis("Timestamp").reset_index(name="Records"); st.write(f"{int(d.duplicated().sum()):,} extra rows share a timestamp with another row."); tables.render_table(vc.astype({"Timestamp": str}))

# ================================================================= statistics
def _stats(df, v):
    from core.quality_engine import descriptive
    num = columns_of_kind(df, ("numeric",)); catc = columns_of_kind(df, ("categorical",))
    t = st.tabs(["Descriptive", "Distribution tests", "Hypothesis tests", "Regression"], key="q_stabs", on_change="rerun")
    with t[0]:
        if getattr(t[0], "open", True):
            d = descriptive(df)
            if d.empty: st.info("No numeric columns.")
            else: tables.render_table(d); st.caption("Std and variance use n−1. Kurtosis is excess kurtosis (normal = 0). |Skewness| above 1 means strong asymmetry.")
    with t[1]:
        if getattr(t[1], "open", True):
            if not num: st.info("No numeric columns."); return
            col = st.selectbox("Column", num, key=f"q_dc_{v}"); x = df[col].replace([np.inf, -np.inf], np.nan).dropna()
            if len(x) < 3 or x.nunique() < 2: st.info("Not enough variation for tests."); return
            sk = x.skew(); st.write(f"Skewness {sk:.2f}: " + ("roughly symmetric." if abs(sk) < .5 else "leans " + ("right (a few very high values)." if sk > 0 else "left (a few very low values).")))
            _, p = q.normality(x); st.write(f"Shapiro-Wilk normality test: p = {p:.4f}. " + ("Looks approximately normal." if p >= .05 else "Unlikely to be perfectly normal.") + (" (computed on a 5,000-value random sample)" if len(x) > 5000 else ""))
            conf = st.select_slider("Confidence level", [0.90, 0.95, 0.99], 0.95, key=f"q_cl_{v}"); mu, lo, hi = q.confidence_interval(x, conf); st.write(f"{int(conf * 100)}% confidence interval for the mean: **{lo:.4g} to {hi:.4g}** (sample mean {mu:.4g}, n = {len(x):,}).")
    with t[2]:
        if getattr(t[2], "open", True):
            kind = st.radio("Test", ["Compare group averages", "Link between two categories"], horizontal=True, key=f"q_tk_{v}")
            try:
                if kind.startswith("Compare"):
                    if not num or not catc: st.info("Needs one numeric and one categorical column."); return
                    a, b = st.columns(2); n = a.selectbox("Numeric", num, key=f"q_tn_{v}"); g = b.selectbox("Groups", catc, key=f"q_tg_{v}"); r = q.compare_groups(df, n, g)
                    st.write(f"**{r['test']}** across {r['groups']} groups: statistic {r['statistic']:.3f}, p = {r['p']:.4g}"); st.info(q.verdict(r["p"]))
                else:
                    if len(catc) < 2: st.info("Needs two categorical columns."); return
                    a, b = st.columns(2); c1 = a.selectbox("First", catc, key=f"q_c1_{v}"); c2 = b.selectbox("Second", [c for c in catc if c != c1], key=f"q_c2_{v}"); r = q.chi_square(df, c1, c2)
                    st.write(f"**{r['test']}**: chi² {r['statistic']:.3f}, df {r['dof']}, p = {r['p']:.4g}"); st.info(q.verdict(r["p"]))
            except ValueError as e: st.warning(str(e))
    with t[3]:
        if getattr(t[3], "open", True):
            if len(num) < 2: st.info("Needs two numeric columns."); return
            a, b = st.columns(2); x = a.selectbox("Predictor (X)", num, key=f"q_rx_{v}"); y = b.selectbox("Target (Y)", [c for c in num if c != x], key=f"q_ry_{v}")
            try: r = q.regression(df.replace([np.inf, -np.inf], np.nan), x, y)
            except ValueError as e: st.warning(str(e)); return
            d = _samp(r["data"]); xs = np.array([r["data"][x].min(), r["data"][x].max()]); fig = px.scatter(d, x=x, y=y, opacity=.6); fig.add_trace(go.Scatter(x=xs, y=r["intercept"] + r["slope"] * xs, mode="lines", name="Fitted line")); state.plot(fig, f"{y} vs {x}")
            st.write(f"**{y} = {r['slope']:.4g} × {x} + {r['intercept']:.4g}**   ·   R² = {r['r2']:.3f}   ·   p = {r['p']:.4g}   ·   n = {r['n']:,}")
            st.info(f"Each 1-unit increase in {x} goes with a {abs(r['slope']):.4g} {'increase' if r['slope'] > 0 else 'decrease'} in {y}; {x} explains {r['r2'] * 100:.1f}% of the variation. This shows association, not proof of cause.")
