from dataclasses import dataclass, field
from typing import Callable
import pandas as pd
from core.data_profiler import columns_of_kind

@dataclass
class P:
    name: str; label: str; type: str = "text"   # column | columns | select | number | text | bool
    default: object = None; options: list | None = None; kinds: tuple | None = None; required: bool = True

@dataclass
class Op:
    key: str; label: str; desc: str; fn: Callable; params: list = field(default_factory=list)
    hint: str = ""                     # when to use it (shown under the technique)
    insight: Callable | None = None     # insight(df, **params) -> dict of facts shown BEFORE applying
    def available(self, df) -> bool:
        return all(columns_of_kind(df, p.kinds) for p in self.params if p.type in ("column", "columns") and p.kinds and p.required)

def need_numeric(df, col):
    if col not in df.columns: raise ValueError("Select a column.")
    if not pd.api.types.is_numeric_dtype(df[col]): raise ValueError(f"'{col}' is not numeric. Convert its type first.")

def compare_frames(b: pd.DataFrame, a: pd.DataFrame) -> dict:
    changed = []
    for c in a.columns:
        if c not in b.columns: changed.append(c)
        elif len(a) == len(b) and not a[c].reset_index(drop=True).equals(b[c].reset_index(drop=True)): changed.append(c)
    added = [c for c in a.columns if c not in b.columns]; cells = None
    if len(a) == len(b):
        try:
            cells = 0
            for c in a.columns:
                if c in b.columns:
                    x, y = a[c].reset_index(drop=True), b[c].reset_index(drop=True)
                    cells += int((~((x == y) | (x.isna() & y.isna()))).sum())
        except Exception: cells = None
    return {"added": added, "cells_changed": cells, "rows": (len(b), len(a)), "cols": (b.shape[1], a.shape[1]),
            "missing": (int(b.isna().sum().sum()), int(a.isna().sum().sum())),
            "duplicates": (int(b.duplicated().sum()), int(a.duplicated().sum())),
            "changed": changed, "removed": [c for c in b.columns if c not in a.columns]}
