"""One Plotly look for the whole app, driven by the same tokens as the CSS."""
from config import THEMES

import re
_PX = ["#636efa", "#ef553b", "#00cc96", "#ab63fa", "#ffa15a", "#19d3f3", "#ff6692", "#b6e880", "#ff97ff", "#fecb52"]  # plotly-express defaults
_PLACEHOLDER = re.compile(r"^#0000(0[1-9]|10)$")   # Streamlit's own category placeholders (#000001..#000010)
_COLORBLIND = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442"]

def style(fig, theme: str, title: str | None = None, palette: str = "PyBI"):
    t = THEMES[theme]
    pybi = [t["primary"], t["pink"], t["secondary"], t["success"], t["warning"], t["error"], t["muted"]]
    way = _COLORBLIND if palette == "Colorblind-safe" else (_PX if palette == "Plotly" else pybi)
    def remap(c):
        if not isinstance(c, str): return c
        if c.lower() in _PX: return way[_PX.index(c.lower()) % len(way)]
        if _PLACEHOLDER.match(c): return way[(int(c[-2:]) - 1) % len(way)]
        return c
    fig.update_layout(
        title=title or fig.layout.title.text, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=t["text"], size=13), colorway=way, margin=dict(l=20, r=20, t=50, b=20), legend=dict(orientation="h", y=-0.2),
        height=fig.layout.height or 380)
    for tr in fig.data:  # px writes explicit default colours; swap them for the app palette
        m = getattr(tr, "marker", None)
        if m is not None:
            c = getattr(m, "color", None)
            if c is None and tr.type in ("bar", "histogram", "box", "scatter", "violin"): tr.marker.color = t["primary"]
            elif isinstance(c, str): tr.marker.color = remap(c)
            cs = getattr(m, "colors", None)
            if cs is not None and tr.type == "pie": tr.marker.colors = [remap(x) for x in cs]
        ln = getattr(tr, "line", None)
        if ln is not None and isinstance(getattr(ln, "color", None), str): tr.line.color = remap(ln.color)
        if tr.type == "pie" and (getattr(tr.marker, "colors", None) is None): tr.marker.colors = way[: max(len(tr.labels) if tr.labels is not None else 3, 3)]
    fig.update_xaxes(gridcolor=t["grid"], zerolinecolor=t["grid"], linecolor=t["border"], automargin=True)
    fig.update_yaxes(gridcolor=t["grid"], zerolinecolor=t["grid"], linecolor=t["border"], automargin=True)
    return fig
