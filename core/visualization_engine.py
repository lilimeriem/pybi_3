"""Validated chart recommendations and Plotly construction for user data."""
from __future__ import annotations

import html
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from core import filter_engine
from core.data_profiler import kind_of, suggested_conversion, parse_dates

NUMERIC = {"numeric"}
CATEGORICAL = {"categorical", "text"}


def column_groups(df: pd.DataFrame) -> dict[str, list[str]]:
    groups = {"numeric": [], "categorical": [], "datetime": []}
    for col in df.columns:
        kind = kind_of(df[col])
        if kind in NUMERIC: groups["numeric"].append(col)
        elif kind in CATEGORICAL: groups["categorical"].append(col)
        elif kind == "datetime" or suggested_conversion(df[col]) == "datetime": groups["datetime"].append(col)
    return groups


def recommend(df: pd.DataFrame) -> list[dict]:
    g = column_groups(df); out = []
    for col in g["numeric"][:3]:
        vals=pd.to_numeric(df[col],errors="coerce").replace([np.inf,-np.inf],np.nan).dropna()
        skew=float(vals.skew()) if len(vals)>2 and vals.nunique()>2 else 0.0
        kind="box" if abs(skew)>1.5 else "histogram"
        out.append({"kind": kind, "x": col, "y": None, "title": f"{'Spread' if kind=='box' else 'Distribution'} of {col}", "score": .82,
                    "why": f"This numeric column has {len(vals):,} valid values, {df[col].isna().mean():.1%} missing, and skewness {skew:.2f}. {'A box plot makes the skewed spread and extremes easier to inspect.' if kind=='box' else 'A histogram shows its shape, concentration, and possible outliers.'}",
                    "learn": "Inspect the observed range and distribution; flagged extremes still need domain review."})
    for cat in g["categorical"][:2]:
        if df[cat].nunique(dropna=True) <= 30:
            unique=int(df[cat].nunique(dropna=True)); kind="donut" if unique<=6 else "bar"
            out.append({"kind": kind, "x": cat, "y": None, "title": f"Counts by {cat}", "score": .78,
                        "why": f"This categorical column has {unique} non-missing categories, suitable for a {'small composition' if kind=='donut' else 'ranked comparison'}.", "learn": "Compare category counts and check whether a small number dominate."})
    missing=df.isna().mean().sort_values(ascending=False)
    if len(missing) and missing.max()>0:
        out.append({"kind":"missingness","title":"Missing values by column","top_n":min(30,len(missing)),"score":.95,
                    "why":"At least one column contains missing values; this view ranks their share without changing the data.","learn":"Identify which variables may need data collection or an explicit missing-data strategy."})
    if g["numeric"]:
        for dt in g["datetime"][:1]:
            out.append({"kind": "line", "x": dt, "y": g["numeric"][0], "title": f"{g['numeric'][0]} over {dt}", "aggregation":"mean","frequency":"MS","score":.9,
                        "why": "A date column and numeric measure are available; monthly averages reduce dense timestamp clutter.", "learn": "Inspect trend and variation over time. The aggregation is descriptive, not causal."})
        if len(g["numeric"]) > 1:
            a,b=g["numeric"][:2]; r=df[[a,b]].corr(method="spearman").iloc[0,1]
            out.append({"kind": "scatter", "x": a, "y": b, "title": "Relationship between numeric variables", "score":.7,
                        "why": f"Two numeric variables can be compared as paired observations; Spearman correlation is {r:.2f} using available pairs.", "learn": "Look for association, clusters, and unusual records; association does not prove causation."})
    return sorted(out,key=lambda item:item.get("score",0),reverse=True)


def apply_filters(df: pd.DataFrame, filters: list[dict] | None = None) -> pd.DataFrame:
    if not filters: return df
    mask = pd.Series(True, index=df.index)
    for spec in filters:
        mask &= filter_engine.condition_mask(df, spec)
    return df.loc[mask]


def _require(df, col):
    if col not in df.columns: raise ValueError(f"Column '{col}' is not present in this dataset.")


def _configure_figure(fig, spec):
    """Apply safe presentation options shared by all chart builders."""
    updates={}
    if spec.get("title"): updates["title"]=str(spec["title"])
    if spec.get("x_label"): updates["xaxis_title"]=str(spec["x_label"])
    if spec.get("y_label"): updates["yaxis_title"]=str(spec["y_label"])
    if spec.get("height"): updates["height"]=int(spec["height"])
    if spec.get("width"): updates["width"]=int(spec["width"])
    if spec.get("legend_position")=="bottom": updates["legend"]={"orientation":"h","y":-.25,"x":0}
    if updates: fig.update_layout(**updates)
    return fig


def build_chart(df: pd.DataFrame, spec: dict, *, max_points: int = 50000) -> tuple[go.Figure, pd.DataFrame, bool]:
    """Return (figure, source rows/aggregates, sampled) after validating a chart spec."""
    kind, x, y = spec.get("kind"), spec.get("x"), spec.get("y")
    allowed = {"histogram", "density", "ecdf", "box", "violin", "strip", "bar", "pareto", "pie", "donut", "treemap", "sunburst", "waterfall", "lollipop", "scatter", "bubble", "hexbin", "joint", "scatter_matrix", "qq", "lag", "autocorrelation", "missingness", "calendar_heatmap", "time_box", "line", "area", "correlation", "correlation_pairs"}
    if kind == "missingness":
        data=df.isna().mean().mul(100).rename("Missing %").sort_values(ascending=False).head(int(spec.get("top_n",30))).rename_axis("Column").reset_index()
        fig=px.bar(data.sort_values("Missing %"),x="Missing %",y="Column",orientation="h",title=spec.get("title","Missing values by column"),labels={"Missing %":"Missing (%)"})
        return _configure_figure(fig,spec),data,False
    if kind in {"calendar_heatmap","time_box"}:
        _require(df,x);dates=df[x] if pd.api.types.is_datetime64_any_dtype(df[x]) else parse_dates(df[x])[0]
        if dates.notna().sum()==0: raise ValueError("No valid dates are available for this time chart.")
        if kind=="calendar_heatmap":
            work=pd.DataFrame({"date":dates}).dropna();work["Weekday"]=work["date"].dt.day_name();work["Week"]=work["date"].dt.to_period("W").dt.start_time
            data=work.groupby(["Week","Weekday"]).size().rename("Rows").reset_index()
            grid=data.pivot(index="Weekday",columns="Week",values="Rows").reindex(["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]).fillna(0)
            fig=px.imshow(grid,aspect="auto",color_continuous_scale="Purples",labels={"x":"Week","y":"Day of week","color":"Rows"},title=spec.get("title","Calendar activity"))
            return _configure_figure(fig,spec),data,False
        _require(df,y)
        if not pd.api.types.is_numeric_dtype(df[y]): raise ValueError("The time-box measure must be numeric.")
        freq=spec.get("frequency","MS");work=pd.DataFrame({"Date":dates,"Measure":pd.to_numeric(df[y],errors="coerce")}).dropna()
        work["Period"]=work["Date"].dt.to_period({"D":"D","W":"W","MS":"M","QS":"Q","YS":"Y"}.get(freq,"M")).astype(str)
        data=work[["Period","Measure"]]
        return _configure_figure(px.box(data,x="Period",y="Measure",title=spec.get("title","Distribution by time period")),spec),data,False
    if kind == "scatter_matrix":
        cols=spec.get("columns") or []
        if not 2<=len(cols)<=6: raise ValueError("Choose two to six numeric columns for a scatter matrix.")
        for col in cols:
            _require(df,col)
            if not pd.api.types.is_numeric_dtype(df[col]): raise ValueError("Scatter matrix columns must all be numeric.")
        work=df[cols].replace([np.inf,-np.inf],np.nan).dropna().copy(); sampled=len(work)>max_points
        if sampled: work=work.sample(max_points,random_state=0)
        return _configure_figure(px.scatter_matrix(work,dimensions=cols,title=spec.get("title","Scatter matrix")),spec),work,sampled
    if kind == "correlation_pairs":
        cols=spec.get("columns") or [];method=spec.get("method","pearson")
        if len(cols)<2: raise ValueError("Choose at least two numeric columns to rank correlations.")
        if any(c not in df.columns or not pd.api.types.is_numeric_dtype(df[c]) for c in cols): raise ValueError("Correlation columns must be numeric and present.")
        rows=[]
        for i,a in enumerate(cols):
            for b in cols[i+1:]:
                pair=df[[a,b]].replace([np.inf,-np.inf],np.nan).dropna();r=pair[a].corr(pair[b],method=method)
                if pd.notna(r): rows.append({"Variable 1":a,"Variable 2":b,"Correlation":float(r),"Valid pairs":len(pair)})
        if not rows: raise ValueError("No complete numeric pairs are available for correlation ranking.")
        data=pd.DataFrame(rows).sort_values("Correlation",key=lambda s:s.abs(),ascending=False)
        fig=px.bar(data.sort_values("Correlation"),x="Correlation",y=data.apply(lambda r:f"{r['Variable 1']} / {r['Variable 2']}",axis=1),orientation="h",title=spec.get("title",f"{method.title()} correlation pairs"),color="Correlation",color_continuous_scale="RdBu_r",range_color=[-1,1])
        return _configure_figure(fig,spec),data,False
    if kind == "sunburst":
        path=spec.get("columns") or []
        if not 2<=len(path)<=4: raise ValueError("Choose two to four categorical levels for a sunburst.")
        for col in path:
            _require(df,col)
            if pd.api.types.is_numeric_dtype(df[col]) or kind_of(df[col])=="datetime": raise ValueError("Sunburst levels must be categorical.")
        data=df[path].copy()
        if spec.get("y"):
            _require(df,spec["y"]);measure=spec["y"]
            data[measure]=pd.to_numeric(df[measure],errors="coerce").replace([np.inf,-np.inf],np.nan)
            data=data.dropna(subset=[measure]).groupby(path,dropna=False)[measure].agg(spec.get("aggregation","sum")).reset_index()
        else:
            data=data.groupby(path,dropna=False).size().rename("Rows").reset_index();measure="Rows"
        fig=px.sunburst(data,path=path,values=measure,title=spec.get("title","Hierarchical composition"))
        return _configure_figure(fig,spec),data,False
    if kind == "qq":
        from scipy import stats
        _require(df,x); vals=pd.to_numeric(df[x],errors="coerce").replace([np.inf,-np.inf],np.nan).dropna()
        if len(vals)<4: raise ValueError("A Q-Q plot needs at least four finite observations.")
        theoretical,ordered=stats.probplot(vals,dist="norm",fit=False); data=pd.DataFrame({"Theoretical quantile":theoretical,"Observed quantile":ordered})
        fig=px.scatter(data,x="Theoretical quantile",y="Observed quantile",title=spec.get("title",f"Normal Q-Q: {x}"))
        slope,intercept=np.polyfit(data["Theoretical quantile"],data["Observed quantile"],1); xx=np.array([min(theoretical),max(theoretical)])
        fig.add_scatter(x=xx,y=slope*xx+intercept,mode="lines",name="Reference trend")
        return _configure_figure(fig,spec),data,False
    if kind in {"lag","autocorrelation"}:
        _require(df,x); values=pd.to_numeric(df[x],errors="coerce").replace([np.inf,-np.inf],np.nan).dropna()
        lag=max(1,int(spec.get("lag",1)))
        if len(values)<=lag+3: raise ValueError("The selected series is too short for this lag analysis.")
        if kind=="lag":
            data=pd.DataFrame({f"Lag {lag}":values.iloc[:-lag].to_numpy(),"Current":values.iloc[lag:].to_numpy()})
            return _configure_figure(px.scatter(data,x=f"Lag {lag}",y="Current",title=spec.get("title",f"Lag plot: {x}")),spec),data,False
        max_lag=min(int(spec.get("max_lag",30)),len(values)-2); data=pd.DataFrame({"Lag":range(1,max_lag+1),"Autocorrelation":[values.autocorr(lag=k) for k in range(1,max_lag+1)]})
        return _configure_figure(px.bar(data,x="Lag",y="Autocorrelation",title=spec.get("title",f"Autocorrelation: {x}")),spec),data,False
    if kind not in allowed: raise ValueError("Choose a supported chart type.")
    if kind == "correlation":
        cols = spec.get("columns") or []
        if len(cols) < 2: raise ValueError("Select at least two numeric columns for correlation.")
        for c in cols: _require(df, c)
        numeric = df[cols].apply(pd.to_numeric, errors="coerce")
        corr = numeric.corr(method=spec.get("method", "pearson"))
        fig = px.imshow(corr, zmin=-1, zmax=1, color_continuous_scale="RdBu_r", text_auto=".2f")
        return _configure_figure(fig,spec), corr.rename_axis("Column").reset_index(), False
    _require(df, x)
    if kind in {"scatter", "bubble", "hexbin", "joint", "line", "area"}:
        _require(df, y)
        if not pd.api.types.is_numeric_dtype(df[y]): raise ValueError("The Y variable must be numeric for this chart.")
        if kind in {"scatter", "bubble", "hexbin", "joint"} and not pd.api.types.is_numeric_dtype(df[x]): raise ValueError("The X variable must be numeric for this chart.")
        if kind in {"line", "area"} and kind_of(df[x]) != "datetime" and suggested_conversion(df[x]) != "datetime":
            raise ValueError("The X variable must contain dates for a time-series chart.")
        if kind == "bubble":
            size = spec.get("size")
            if not size: raise ValueError("Choose a numeric size variable for a bubble chart.")
            _require(df, size)
            if not pd.api.types.is_numeric_dtype(df[size]): raise ValueError("The bubble size variable must be numeric.")
    work = df[[c for c in (x, y, spec.get("color"), spec.get("size")) if c and c in df.columns]].copy()
    if kind in {"histogram", "density", "ecdf", "box", "violin", "strip", "qq", "lag", "autocorrelation"} and not pd.api.types.is_numeric_dtype(work[x]):
        raise ValueError(f"'{x}' must be numeric for a {kind} chart.")
    sampleable={"histogram","density","ecdf","box","violin","strip","scatter","bubble","hexbin","joint","line","area"}
    sampled = kind in sampleable and len(work) > max_points
    if sampled: work = work.sample(max_points, random_state=0)
    title = spec.get("title") or kind.title()
    color = spec.get("color") if spec.get("color") in work.columns else None
    if kind == "histogram": fig = px.histogram(work, x=x, color=color, histnorm=spec.get("normalization") or None, nbins=spec.get("bins", 30), title=title)
    elif kind == "density":
        from scipy.stats import gaussian_kde
        fig = go.Figure()
        groups = work.groupby(color, dropna=False) if color else [(None, work)]
        for label, part in groups:
            vals = pd.to_numeric(part[x], errors="coerce").dropna().to_numpy(dtype=float)
            if len(vals) < 2 or np.ptp(vals) == 0: continue
            grid = np.linspace(vals.min(), vals.max(), 256)
            fig.add_scatter(x=grid, y=gaussian_kde(vals)(grid), mode="lines", name=str(label) if color else x)
        if not fig.data: raise ValueError("Density estimation needs at least two distinct numeric values.")
        fig.update_layout(title=title, xaxis_title=x, yaxis_title="Density")
    elif kind == "ecdf": fig = px.ecdf(work, x=x, color=color, title=title)
    elif kind == "box": fig = px.box(work, y=x, color=color, points="outliers", title=title)
    elif kind == "violin": fig = px.violin(work, y=x, color=color, box=True, points="outliers", title=title)
    elif kind == "strip": fig = px.strip(work, y=x, color=color, title=title)
    elif kind in {"scatter", "bubble"}:
        fig = px.scatter(work, x=x, y=y, color=color, size=spec.get("size") if kind == "bubble" else None, title=title)
        if spec.get("trendline"):
            valid = work[[x, y]].apply(pd.to_numeric, errors="coerce").dropna()
            if len(valid) >= 2 and valid[x].nunique() > 1:
                slope, intercept = np.polyfit(valid[x].to_numpy(), valid[y].to_numpy(), 1)
                xx = np.linspace(valid[x].min(), valid[x].max(), 100)
                fig.add_scatter(x=xx, y=slope * xx + intercept, mode="lines", name="Linear trend", line={"dash": "dash"})
    elif kind=="joint": fig=px.scatter(work,x=x,y=y,color=color,marginal_x="histogram",marginal_y="histogram",title=title)
    elif kind == "hexbin":
        fig=go.Figure(go.Histogram2d(x=work[x],y=work[y],nbinsx=int(spec.get("bins",40)),nbinsy=int(spec.get("bins",40)),colorscale=spec.get("colorscale","Purples"),colorbar={"title":"Rows"}))
        fig.update_layout(title=title,xaxis_title=spec.get("x_label",x),yaxis_title=spec.get("y_label",y))
    elif kind in {"line", "area"}:
        work[x] = parse_dates(work[x])[0] if not pd.api.types.is_datetime64_any_dtype(work[x]) else work[x]
        if work[x].notna().sum() == 0: raise ValueError(f"No valid dates were found in '{x}'.")
        work = work.dropna(subset=[x, y]).sort_values(x)
        if spec.get("aggregation"):
            freq = spec.get("frequency", "D")
            grouped = work.set_index(x).groupby(color)[y].resample(freq).agg(spec["aggregation"]).reset_index() if color else work.set_index(x)[y].resample(freq).agg(spec["aggregation"]).reset_index()
            work = grouped
        if spec.get("rolling_window"):
            window=max(2,int(spec["rolling_window"]))
            if color: work[f"{y} {window}-period moving average"]=work.groupby(color)[y].transform(lambda s:s.rolling(window,min_periods=1).mean())
            else: work[f"{y} {window}-period moving average"]=work[y].rolling(window,min_periods=1).mean()
        fig = (px.area if kind == "area" else px.line)(work, x=x, y=y, color=color, title=title)
        ma_col=next((col for col in work.columns if "period moving average" in str(col)),None)
        if ma_col: fig.add_scatter(x=work[x],y=work[ma_col],mode="lines",name=ma_col,line={"dash":"dash"})
    else:
        if y:
            if not pd.api.types.is_numeric_dtype(work[y]): raise ValueError("The value variable must be numeric for an aggregated bar chart.")
            agg = spec.get("aggregation", "mean")
            if agg not in {"sum", "mean", "median", "min", "max", "count", "std", "nunique"}: raise ValueError("Unsupported aggregation.")
            grouped = work.groupby([x] + ([color] if color else []), dropna=False)[y].agg(agg).reset_index(name=f"{agg} {y}")
            if spec.get("sort_order")=="value_desc": grouped=grouped.sort_values(f"{agg} {y}",ascending=False,kind="stable")
            elif spec.get("sort_order")=="value_asc": grouped=grouped.sort_values(f"{agg} {y}",ascending=True,kind="stable")
            value_col=f"{agg} {y}"
            if spec.get("barmode")=="percent":
                if not color: raise ValueError("A 100% stacked bar needs a category grouping variable.")
                if (grouped[value_col]<0).any(): raise ValueError("A 100% stacked bar requires non-negative aggregated values.")
                totals=grouped.groupby(x,dropna=False)[value_col].transform("sum")
                grouped[value_col]=np.where(totals>0,grouped[value_col]/totals*100,0)
                grouped[value_col+" (% of group)"]=grouped[value_col]
            if kind == "treemap":
                path = [x] + ([color] if color else [])
                fig = px.treemap(grouped, path=path, values=f"{agg} {y}", title=title)
            elif kind in {"pie", "donut"}:
                if color: raise ValueError("Pie and donut charts show one categorical breakdown at a time.")
                fig = px.pie(grouped, names=x, values=f"{agg} {y}", hole=.55 if kind == "donut" else 0, title=title)
            elif kind == "waterfall":
                grouped=grouped.sort_values(f"{agg} {y}",ascending=False).head(int(spec.get("top_n",30)))
                fig=go.Figure(go.Waterfall(x=grouped[x],y=grouped[f"{agg} {y}"],measure=["relative"]*len(grouped),name=f"{agg} {y}"))
                fig.update_layout(title=title,yaxis_title=f"{agg} {y}")
            elif kind=="lollipop":
                yy=grouped[x].astype(str).tolist();xx=grouped[value_col].tolist();lines_x=[];lines_y=[]
                for label,value in zip(yy,xx): lines_x.extend([0,value,None]);lines_y.extend([label,label,None])
                fig=go.Figure([go.Scatter(x=lines_x,y=lines_y,mode="lines",line={"color":"#B9A4D2","width":2},hoverinfo="skip",showlegend=False),go.Scatter(x=xx,y=yy,mode="markers",marker={"size":10,"color":"#8650C8"},name=value_col)])
                fig.update_layout(title=title,xaxis_title=value_col)
            else:
                mode="relative" if spec.get("barmode")=="percent" else spec.get("barmode","group")
                fig = px.bar(grouped, x=x, y=value_col, color=color, title=title, barmode=mode)
                if spec.get("barmode")=="percent": fig.update_layout(yaxis_title="Share (%)",yaxis_range=[0,100])
            return _configure_figure(fig,spec), grouped, sampled
        counts = work.groupby(x, dropna=False).size().rename("Count").reset_index()
        counts = counts.sort_values("Count", ascending=not spec.get("descending", True),kind="stable").head(int(spec.get("top_n", 50)))
        if kind == "treemap": fig = px.treemap(counts, path=[x], values="Count", title=title)
        elif kind in {"pie", "donut"}:
            if len(counts) > 12: raise ValueError("Pie and donut charts are limited to 12 categories; use a bar chart for more.")
            fig = px.pie(counts, names=x, values="Count", hole=.55 if kind == "donut" else 0, title=title)
        elif kind == "pareto":
            counts = counts.sort_values("Count", ascending=False).reset_index(drop=True)
            counts["Cumulative %"] = counts["Count"].cumsum() / max(counts["Count"].sum(), 1) * 100
            fig = go.Figure([go.Bar(x=counts[x], y=counts["Count"], name="Count"), go.Scatter(x=counts[x], y=counts["Cumulative %"], name="Cumulative %", yaxis="y2", mode="lines+markers")])
            fig.update_layout(title=title, yaxis2={"overlaying":"y", "side":"right", "range":[0,100], "title":"Cumulative %"})
        elif kind=="lollipop":
            yy=counts[x].astype(str).tolist();xx=counts["Count"].tolist();lines_x=[];lines_y=[]
            for label,value in zip(yy,xx): lines_x.extend([0,value,None]);lines_y.extend([label,label,None])
            fig=go.Figure([go.Scatter(x=lines_x,y=lines_y,mode="lines",line={"color":"#B9A4D2","width":2},hoverinfo="skip",showlegend=False),go.Scatter(x=xx,y=yy,mode="markers",marker={"size":10,"color":"#8650C8"},name="Count")])
            fig.update_layout(title=title,xaxis_title="Count")
        elif kind == "waterfall":
            fig=go.Figure(go.Waterfall(x=counts[x],y=counts["Count"],measure=["relative"]*len(counts),name="Record count"))
            fig.update_layout(title=title,yaxis_title="Record count")
        else: fig = px.bar(counts, x="Count", y=x, title=title, orientation="h") if spec.get("horizontal") else px.bar(counts, x=x, y="Count", title=title)
        return _configure_figure(fig,spec), counts, sampled
    return _configure_figure(fig,spec), work, sampled


def dashboard_to_html(df: pd.DataFrame, dashboard: dict, *, max_points=50000) -> str:
    """Export current dashboard content and data as responsive HTML without changing df."""
    title=html.escape(str(dashboard.get("name","PyBI dashboard")))
    grid=min(3,max(1,int(dashboard.get("layout",2))))
    pieces=[]
    for index,component in enumerate(dashboard.get("components",[])):
        typ=component.get("type","chart"); heading=html.escape(str(component.get("title",component.get("kind",f"Component {index+1}"))))
        body=""
        try:
            if typ=="chart":
                fig,_,sampled=build_chart(df,component,max_points=max_points)
                body=fig.to_html(full_html=False,include_plotlyjs="cdn",config={"responsive":True,"displayModeBar":True})
                if sampled: body+="<p class='note'>Chart uses a reproducible sample of the filtered rows.</p>"
            elif typ=="kpi":
                col=component.get("column");
                if col not in df: raise ValueError(f"Column {col} is missing")
                vals=pd.to_numeric(df[col],errors="coerce").replace([np.inf,-np.inf],np.nan).dropna();agg=component.get("aggregation","sum")
                if not len(vals): raise ValueError("No numeric values")
                value=vals.count() if agg=="count" else vals.agg(agg)
                body=f"<div class='kpi'>{html.escape(f'{value:,.4g}')}<small>{html.escape(agg.title())}</small></div>"
            elif typ=="table":
                cols=[c for c in component.get("columns",[]) if c in df]
                if not cols: raise ValueError("No selected table columns are available")
                table=df[cols].head(int(component.get("row_limit",200))).copy()
                for col in table.select_dtypes(include="number"): table[col]=table[col].round(int(component.get("precision",3)))
                body=table.rename(columns=component.get("labels",{})).to_html(index=False,escape=True,border=0,classes="data-table")
            elif typ=="text": body=f"<p>{html.escape(str(component.get('text',''))).replace(chr(10),'<br>')}</p>"
        except (ValueError,KeyError,TypeError) as exc: body=f"<p class='note'>Component unavailable: {html.escape(str(exc))}</p>"
        span=min(grid,max(1,int(component.get("width",1))))
        pieces.append(f"<section class='component' style='grid-column:span {span}'><h2>{heading}</h2>{body}</section>")
    return "<!doctype html><html><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><title>"+title+"</title><style>body{font:15px system-ui,sans-serif;margin:2rem;background:#f7f5fb;color:#292534}h1{color:#513079}.grid{display:grid;grid-template-columns:repeat("+str(grid)+",minmax(0,1fr));gap:1rem}.component{background:white;border:1px solid #e4ddef;border-radius:12px;padding:1rem;min-width:0;overflow:auto}.component h2{font-size:1.1rem}.data-table{border-collapse:collapse;width:100%}.data-table th,.data-table td{border-bottom:1px solid #eee;padding:.45rem;text-align:left}.kpi{font-size:2rem;color:#513079;font-weight:650}.kpi small{display:block;font-size:.8rem;color:#666;font-weight:400}.note{color:#725c8c}@media(max-width:800px){.grid{grid-template-columns:1fr}.component{grid-column:span 1!important}}</style></head><body><h1>"+title+"</h1><div class='grid'>"+"".join(pieces)+"</div></body></html>"
