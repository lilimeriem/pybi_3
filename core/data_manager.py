"""Central dataset state: original (protected), active df, undo/redo history. Framework-agnostic."""
import csv, io, hashlib, pickle, uuid, sqlite3
from copy import deepcopy
from datetime import datetime
import pandas as pd
from core.ops_base import compare_frames
from core import storage


DEFAULT_MAX_HISTORY_STEPS = 20
DEFAULT_MAX_HISTORY_BYTES = 256 * 1024 * 1024


def dataframe_fingerprint(df: pd.DataFrame) -> str:
    """Stable-for-this-dataframe fingerprint used to check saved-object compatibility."""
    h = hashlib.sha256()
    h.update(repr((tuple(map(str, df.columns)), tuple(map(str, df.dtypes)), df.shape)).encode("utf-8"))
    try:
        hashed = pd.util.hash_pandas_object(df, index=True, categorize=True)
        h.update(hashed.to_numpy(dtype="uint64", copy=False).tobytes())
    except (TypeError, ValueError):
        # CSV/XLSX cells are scalar, but keep Workspace usable with arbitrary pandas objects too.
        h.update(pickle.dumps(df, protocol=pickle.HIGHEST_PROTOCOL))
    return h.hexdigest()


def source_fingerprint(data: bytes, filename: str, sheet: str | None = None, decimal: str = "auto") -> str:
    """Fingerprint uploaded bytes plus parsing choices; raw uploads are not persisted."""
    h = hashlib.sha256()
    h.update(data)
    h.update(repr((filename.rsplit(".", 1)[-1].lower(), sheet, decimal)).encode("utf-8"))
    return h.hexdigest()

class Workspace:
    """Protected upload + working dataframe + bounded snapshot history and audit trail."""
    def __init__(self, max_history_steps=DEFAULT_MAX_HISTORY_STEPS, max_history_bytes=DEFAULT_MAX_HISTORY_BYTES):
        self.load_id = 0
        self.max_history_steps = max(0, int(max_history_steps))
        self.max_history_bytes = max(0, int(max_history_bytes))
        self.clear()
    def clear(self):
        self._original = self.df = self.name = None
        self.meta, self.history, self.audit, self._undo, self._redo = {}, [], [], [], []
        self.version = 0
        self.dataset_id = None
        self.content_fingerprint = None
        self._history_bytes = 0
        self.history_truncated = False
        self.last_history_notice = None
        self.archived_audit = []
        self.audit_persistence_error = None
    @property
    def loaded(self): return self.df is not None
    @property
    def original(self):
        """Return a defensive copy so callers cannot mutate the protected upload."""
        return None if self._original is None else self._original.copy(deep=True)
    @staticmethod
    def _snapshot_size(df):
        return int(df.memory_usage(index=True, deep=True).sum())
    def _clear_redo(self):
        self._history_bytes -= sum(item[3] for item in self._redo)
        self._redo.clear()
    def _trim_history(self):
        dropped = False
        while (len(self._undo) + len(self._redo) > self.max_history_steps or
               self._history_bytes > self.max_history_bytes):
            if self._undo:
                _, size = self._undo.pop(0)
            elif self._redo:
                _, _, _, size = self._redo.pop(0)
            else:
                break
            self._history_bytes -= size; dropped = True
        if dropped:
            self.history_truncated = True
            self.last_history_notice = "The oldest undo or redo steps were removed to stay within the history memory limit."
    def load(self, df: pd.DataFrame, name: str, meta: dict | None = None, fingerprint: str | None = None):
        if df is None or df.shape[0] == 0 or df.shape[1] == 0:
            raise ValueError("The file contains no data (0 rows or 0 columns).")
        v, lid = self.version + 1, self.load_id + 1
        self.clear(); self.version, self.load_id = v, lid
        df = df.reset_index(drop=True).copy(deep=True)
        self._original, self.df, self.name = df.copy(deep=True), df.copy(deep=True), name
        self.meta = deepcopy(meta or {})
        self.content_fingerprint = fingerprint or self.meta.get("fingerprint") or dataframe_fingerprint(df)
        self.dataset_id = uuid.uuid4().hex
        try: self.archived_audit = storage.get_operation_log(self.content_fingerprint)
        except (OSError, ValueError, sqlite3.Error): self.archived_audit = []
    def apply(self, new_df: pd.DataFrame, label: str, meta: dict | None = None):
        if not self.loaded: raise ValueError("Load a dataset before applying a change.")
        if not isinstance(new_df, pd.DataFrame): raise TypeError("A workspace change must produce a pandas dataframe.")
        meta = meta or {}
        if not new_df.index.is_unique: new_df = new_df.reset_index(drop=True)
        c = compare_frames(self.df, new_df)
        rec = {"time": datetime.now().strftime("%H:%M:%S"), "operation": meta.get("operation", label), "label": label,
               "columns": ", ".join(map(str, meta.get("columns", []))), "params": deepcopy(meta.get("params", {})),
               "rows_before": c["rows"][0], "rows_after": c["rows"][1], "cells_changed": c["cells_changed"],
               "columns_added": c["added"], "columns_removed": c["removed"], "missing_before": c["missing"][0], "missing_after": c["missing"][1]}
        # The Workspace owns this working frame; operations are copy-on-write and
        # apply takes a defensive copy of the incoming result below.
        before = self.df
        size = self._snapshot_size(before)
        self._clear_redo()
        if self.max_history_steps == 0 or size > self.max_history_bytes:
            # Commit the requested operation but never exceed the history budget.
            self._history_bytes = 0; self._undo.clear(); self._redo.clear()
            self.last_history_notice = "Change applied. Undo history was cleared because this dataset snapshot exceeds the memory limit."
            self.history_truncated = True
        else:
            self.last_history_notice = None
            self._undo.append((before, size)); self._history_bytes += size
            self._trim_history()
        self.history.append(label); self.audit.append(rec)
        self.df = new_df.copy(deep=True); self.version += 1
        try: storage.append_operation_log(self.content_fingerprint, rec); self.audit_persistence_error = None
        except (OSError, ValueError, sqlite3.Error): self.audit_persistence_error = "Could not save the operation audit to local storage."
    def can_undo(self): return bool(self._undo)
    def can_redo(self): return bool(self._redo)
    def undo(self):
        if not self._undo: return False
        previous, size = self._undo.pop()
        current_size = self._snapshot_size(self.df)
        self._history_bytes -= size
        label=self.history.pop(); rec=self.audit.pop()
        self._redo.append((self.df, label, rec, current_size))
        self._history_bytes += current_size
        self.last_history_notice = None
        self._trim_history()
        self.df = previous; self.version += 1
        try: storage.append_operation_log(self.content_fingerprint,{"time":datetime.now().isoformat(timespec="seconds"),"operation":"Undo","label":self.history[-1] if self.history else ""})
        except (OSError, ValueError, sqlite3.Error): self.audit_persistence_error = "Could not save the undo event to local storage."
        return True
    def redo(self):
        if not self._redo: return False
        df, label, rec, redo_size = self._redo.pop()
        self._history_bytes -= redo_size
        size = self._snapshot_size(self.df)
        if self.max_history_steps == 0 or size > self.max_history_bytes:
            self._history_bytes = 0; self._undo.clear(); self._redo.clear()
            self.last_history_notice = "Change restored. Undo history was cleared because this dataset snapshot exceeds the memory limit."
        else:
            self._undo.append((self.df, size)); self._history_bytes += size
            self._trim_history()
        self.history.append(label); self.audit.append(rec); self.df = df; self.version += 1
        try: storage.append_operation_log(self.content_fingerprint,{"time":datetime.now().isoformat(timespec="seconds"),"operation":"Redo","label":label})
        except (OSError, ValueError, sqlite3.Error): self.audit_persistence_error = "Could not save the redo event to local storage."
        return True
    def reset_to_original(self):
        try: storage.append_operation_log(self.content_fingerprint,{"time":datetime.now().isoformat(timespec="seconds"),"operation":"Reset to original","rows_before":len(self.df),"rows_after":len(self._original)})
        except (OSError, ValueError, sqlite3.Error): self.audit_persistence_error = "Could not save the reset event to local storage."
        self.df = self._original.copy(deep=True); self.history, self.audit, self._undo, self._redo = [], [], [], []
        self._history_bytes = 0; self.history_truncated = False; self.last_history_notice = None; self.version += 1
    def audit_table(self) -> pd.DataFrame:
        rows = [{"#": i, "Time": r["time"], "Operation": r["operation"], "Columns": r["columns"], "Rows": f"{r['rows_before']:,} → {r['rows_after']:,}",
                 "Cells changed": "–" if r["cells_changed"] is None else f"{r['cells_changed']:,}", "Missing": f"{r['missing_before']:,} → {r['missing_after']:,}",
                 "New columns": ", ".join(r["columns_added"]), "Removed columns": ", ".join(r["columns_removed"])} for i, r in enumerate(self.audit, 1)]
        return pd.DataFrame(rows)

ENCODINGS = ["utf-8-sig", "utf-8", "cp1252", "latin-1"]

def excel_sheets(data: bytes) -> list[str]:
    try: return pd.ExcelFile(io.BytesIO(data)).sheet_names
    except Exception as e: raise ValueError(f"Cannot read this Excel file: {e}")

def _looks_decimal_comma(df: pd.DataFrame) -> bool:
    """True when text columns are mostly numbers written with a decimal comma (e.g. '2,6')."""
    for c in df.columns:
        if df[c].dtype == object or pd.api.types.is_string_dtype(df[c]):
            v = df[c].dropna().astype(str).str.strip(); v = v[v != ""]
            if len(v) >= 5 and v.str.fullmatch(r"-?\d+,\d+").mean() >= 0.5: return True
    return False

def read_table(data: bytes, filename: str, sheet: str | None = None, decimal: str = "auto") -> tuple[pd.DataFrame, dict]:
    """Read CSV/XLSX bytes without touching the original file. decimal: auto | . | ,"""
    if not data: raise ValueError("The file is empty.")
    low = filename.lower()
    if low.endswith(".xlsx"):
        sheets = excel_sheets(data); sheet = sheet or sheets[0]
        return pd.read_excel(io.BytesIO(data), sheet_name=sheet), {"sheet": sheet, "sheets": sheets, "size": len(data),
            "fingerprint": source_fingerprint(data, filename, sheet, decimal)}
    if not low.endswith(".csv"): raise ValueError("Unsupported file type. Please upload a .csv or .xlsx file.")
    for enc in ENCODINGS:
        try: text = data.decode(enc); break
        except UnicodeDecodeError: continue
    try: sep = csv.Sniffer().sniff(text[:5000], delimiters=",;\t|").delimiter
    except csv.Error: sep = ","
    try:
        df = pd.read_csv(io.StringIO(text), sep=sep, decimal="," if decimal == "," else ".")
        used = "," if decimal == "," else "."
        if decimal == "auto" and sep != "," and _looks_decimal_comma(df):
            df = pd.read_csv(io.StringIO(text), sep=sep, decimal=","); used = ", (detected)"
    except Exception as e: raise ValueError(f"Cannot parse this CSV file: {e}")
    return df, {"encoding": enc, "separator": repr(sep), "decimal": used, "size": len(data),
                "fingerprint": source_fingerprint(data, filename, None, decimal)}
