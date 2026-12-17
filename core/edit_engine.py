"""Record editing. Every function returns a NEW dataframe and a summary; nothing is modified in place."""
import numpy as np, pandas as pd

def coerce_value(series: pd.Series, raw):
    """Convert user input to the column's type or raise ValueError with a clear message."""
    if raw is None or (isinstance(raw, float) and np.isnan(raw)) or (isinstance(raw, str) and raw.strip() == ""): return np.nan
    if pd.api.types.is_bool_dtype(series):
        if str(raw).strip().lower() in ("true", "1", "yes"): return True
        if str(raw).strip().lower() in ("false", "0", "no"): return False
        raise ValueError(f"'{raw}' is not true/false.")
    if pd.api.types.is_numeric_dtype(series):
        try: x = float(raw)
        except (TypeError, ValueError): raise ValueError(f"'{raw}' is not a number (column '{series.name}' is numeric).")
        if pd.api.types.is_integer_dtype(series) and not float(x).is_integer(): raise ValueError(f"Column '{series.name}' holds whole numbers; '{raw}' is not.")
        return int(x) if pd.api.types.is_integer_dtype(series) else x
    if pd.api.types.is_datetime64_any_dtype(series):
        try: return pd.Timestamp(raw)
        except Exception: raise ValueError(f"'{raw}' is not a valid date (column '{series.name}').")
    return str(raw)

def _same(a, b): return (pd.isna(a) and pd.isna(b)) or a == b

def diff_cells(old: pd.DataFrame, new: pd.DataFrame) -> list:
    """Cell edits between two frames with the same index/columns: [(index, column, old, new)]."""
    out = []
    for c in old.columns:
        if c not in new.columns: continue
        a, b = old[c], new[c].reindex(old.index)
        ne = ~((a == b) | (a.isna() & b.isna()))
        for i in a.index[ne.to_numpy()]: out.append((i, c, a.at[i], b.at[i]))
    return out

def apply_cell_edits(df, edits):
    """edits: [(index, column, new_value)] -> (new_df, summary DataFrame of old/new)."""
    if not edits: raise ValueError("No changes to apply.")
    new = df.copy(); rows = []
    for i, c, v in edits:
        if i not in new.index: raise ValueError(f"Row {i} no longer exists.")
        if c not in new.columns: raise ValueError(f"Column '{c}' no longer exists.")
        val = coerce_value(new[c], v); old = new.at[i, c]
        if pd.api.types.is_integer_dtype(new[c]) and pd.isna(val): new[c] = new[c].astype("Float64")
        new.at[i, c] = val; rows.append({"Row": i, "Column": c, "Old": old, "New": val})
    return new, pd.DataFrame(rows)

def add_record(df, values: dict):
    new_row = {}
    for c in df.columns: new_row[c] = coerce_value(df[c], values.get(c))
    nxt = (df.index.max() + 1) if len(df) else 0
    new = pd.concat([df, pd.DataFrame([new_row], index=[nxt])]); new.index = new.index.astype(df.index.dtype) if len(df) else new.index
    for c in df.columns:
        if pd.api.types.is_integer_dtype(df[c]) and not pd.isna(new_row[c]): new[c] = new[c].astype(df[c].dtype)
    return new, pd.DataFrame([{"Row": nxt, **{c: new_row[c] for c in df.columns}}])

def delete_rows(df, labels):
    labels = list(labels)
    if not labels: raise ValueError("No records selected.")
    missing = [l for l in labels if l not in df.index]
    if missing: raise ValueError("Some selected records no longer exist.")
    return df.drop(index=labels), df.loc[labels]

def bulk_update(df, mask, column, value):
    """Set `column` to `value` on rows where mask is True. Returns (new_df, summary dict)."""
    if column not in df.columns: raise ValueError("Select a column.")
    if len(mask) != len(df) or not mask.index.equals(df.index): raise ValueError("The filter no longer matches the dataset. Re-apply it.")
    n = int(mask.sum())
    if n == 0: raise ValueError("No records match the current filter, so nothing would change.")
    val = coerce_value(df[column], value); new = df.copy()
    if pd.api.types.is_integer_dtype(new[column]) and pd.isna(val): new[column] = new[column].astype("Float64")
    old = new.loc[mask, column].copy(); new.loc[mask, column] = val
    changed = int((~((old == val) | (old.isna() & pd.isna(val)))).sum())
    return new, {"matched": n, "changed": changed, "old_values": old.value_counts(dropna=False).head(10), "new_value": val}
