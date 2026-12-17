"""Small local SQLite store for preferences and user-created JSON projects.

Uploaded datasets are deliberately never written here. Stored projects carry a
content fingerprint so callers can check compatibility before applying them.
"""
from __future__ import annotations

import json
import sqlite3
import os
import sqlite3
from pathlib import Path
import math


def database_path() -> Path:
    override = os.environ.get("PYBI_STORAGE_PATH")
    return Path(override).expanduser() if override else Path(__file__).resolve().parent.parent / "storage" / "pybi.sqlite3"


def _connect():
    path = database_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=10)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("CREATE TABLE IF NOT EXISTS preferences (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    db.execute("""CREATE TABLE IF NOT EXISTS saved_objects (
        id TEXT PRIMARY KEY, kind TEXT NOT NULL, name TEXT NOT NULL, fingerprint TEXT,
        payload TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
        updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, UNIQUE(kind, name))""")
    db.execute("CREATE TABLE IF NOT EXISTS operation_logs (fingerprint TEXT PRIMARY KEY, payload TEXT NOT NULL, updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)")
    return db

def _safe_json(value):
    if isinstance(value, dict): return {str(k):_safe_json(v) for k,v in value.items()}
    if isinstance(value, (list,tuple)): return [_safe_json(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value): return None
    if isinstance(value, (str,int,float,bool)) or value is None: return value
    if hasattr(value,"item"):
        try: return _safe_json(value.item())
        except (ValueError,TypeError): pass
    if hasattr(value,"isoformat"): return value.isoformat()
    return str(value)

def append_operation_log(fingerprint: str, record: dict, limit: int = 1000):
    if not fingerprint: return
    with _connect() as db:
        row=db.execute("SELECT payload FROM operation_logs WHERE fingerprint=?",(fingerprint,)).fetchone()
        items=json.loads(row[0]) if row else []
        items.append(_safe_json(record)); items=items[-limit:]
        raw=json.dumps(items,ensure_ascii=False,allow_nan=False,separators=(",",":"))
        db.execute("INSERT INTO operation_logs(fingerprint,payload) VALUES(?,?) ON CONFLICT(fingerprint) DO UPDATE SET payload=excluded.payload,updated_at=CURRENT_TIMESTAMP",(fingerprint,raw))

def get_operation_log(fingerprint: str) -> list[dict]:
    if not fingerprint:return []
    with _connect() as db: row=db.execute("SELECT payload FROM operation_logs WHERE fingerprint=?",(fingerprint,)).fetchone()
    return json.loads(row[0]) if row else []


def get_preferences(defaults: dict | None = None) -> dict:
    values = dict(defaults or {})
    with _connect() as db:
        values.update({k: json.loads(v) for k, v in db.execute("SELECT key,value FROM preferences")})
    return values


def set_preference(key: str, value):
    raw = json.dumps(value, ensure_ascii=False, allow_nan=False)
    with _connect() as db:
        db.execute("INSERT INTO preferences(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value", (key, raw))


def list_objects(kind: str) -> list[dict]:
    with _connect() as db:
        rows = db.execute("SELECT id,name,fingerprint,payload,created_at,updated_at FROM saved_objects WHERE kind=? ORDER BY name COLLATE NOCASE", (kind,)).fetchall()
    return [{"id": r[0], "name": r[1], "fingerprint": r[2], "payload": json.loads(r[3]), "created_at": r[4], "updated_at": r[5]} for r in rows]


def get_object(kind: str, name: str) -> dict | None:
    with _connect() as db:
        row = db.execute("SELECT id,name,fingerprint,payload,created_at,updated_at FROM saved_objects WHERE kind=? AND name=?", (kind, name)).fetchone()
    return None if row is None else {"id": row[0], "name": row[1], "fingerprint": row[2], "payload": json.loads(row[3]), "created_at": row[4], "updated_at": row[5]}


def save_object(kind: str, name: str, payload: dict, fingerprint: str | None = None, *, update: bool = False, object_id: str | None = None) -> str:
    name = name.strip()
    if not kind.strip() or not name: raise ValueError("Choose a name before saving.")
    raw = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    found = get_object(kind, name)
    if found and not update: raise FileExistsError(f"A {kind} named '{name}' already exists. Choose another name or explicitly update it.")
    if found and update:
        oid = object_id or found["id"]
        with _connect() as db:
            db.execute("UPDATE saved_objects SET payload=?,fingerprint=?,updated_at=CURRENT_TIMESTAMP WHERE id=? AND kind=?", (raw, fingerprint, oid, kind))
        return oid
    import uuid
    oid = uuid.uuid4().hex
    with _connect() as db:
        db.execute("INSERT INTO saved_objects(id,kind,name,fingerprint,payload) VALUES(?,?,?,?,?)", (oid, kind, name, fingerprint, raw))
    return oid


def rename_object(kind: str, old_name: str, new_name: str):
    new_name = new_name.strip()
    if not new_name: raise ValueError("Choose a name before renaming.")
    try:
        with _connect() as db:
            cur = db.execute("UPDATE saved_objects SET name=?,updated_at=CURRENT_TIMESTAMP WHERE kind=? AND name=?", (new_name, kind, old_name))
            if not cur.rowcount: raise KeyError(f"No saved {kind} named '{old_name}'.")
    except sqlite3.IntegrityError as exc: raise ValueError(f"A {kind} named '{new_name}' already exists.") from exc


def delete_object(kind: str, name: str):
    with _connect() as db: db.execute("DELETE FROM saved_objects WHERE kind=? AND name=?", (kind, name))
