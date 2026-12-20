"""SQLite storage for sessions, per-frame track records and analytics events."""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Iterator, Optional

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    created_at REAL NOT NULL,
    source_type TEXT NOT NULL,
    source_name TEXT,
    status TEXT NOT NULL,
    progress REAL DEFAULT 0,
    config_json TEXT,
    summary_json TEXT,
    perf_json TEXT,
    error TEXT,
    video_path TEXT,
    width INTEGER, height INTEGER, fps REAL,
    frames_processed INTEGER DEFAULT 0,
    duration_s REAL DEFAULT 0,
    model TEXT
);
CREATE TABLE IF NOT EXISTS track_records (
    session_id TEXT NOT NULL,
    frame_idx INTEGER, t REAL, track_id INTEGER, class_name TEXT, confidence REAL,
    x1 REAL, y1 REAL, x2 REAL, y2 REAL
);
CREATE INDEX IF NOT EXISTS ix_tr_session ON track_records(session_id, frame_idx);
CREATE TABLE IF NOT EXISTS events (
    session_id TEXT NOT NULL,
    t REAL, frame_idx INTEGER, type TEXT, track_id INTEGER, class_name TEXT,
    ref_id TEXT, direction TEXT, value REAL
);
CREATE INDEX IF NOT EXISTS ix_ev_session ON events(session_id, t);
CREATE TABLE IF NOT EXISTS plates (
    session_id TEXT NOT NULL,
    track_id INTEGER, class_name TEXT,
    text TEXT, confidence REAL, reads INTEGER, agreeing INTEGER, lines INTEGER,
    first_t REAL, last_t REAL, best_t REAL, best_frame INTEGER,
    candidates_json TEXT, image TEXT, image_enhanced TEXT,
    PRIMARY KEY (session_id, track_id)
);
CREATE INDEX IF NOT EXISTS ix_pl_text ON plates(text);
"""

PLATE_COLUMNS = ("session_id", "track_id", "class_name", "text", "confidence", "reads", "agreeing", "lines",
                 "first_t", "last_t", "best_t", "best_frame", "candidates_json", "image", "image_enhanced")

JSON_FIELDS = ("config_json", "summary_json", "perf_json")


class Storage:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.executescript(SCHEMA)

    # ------------------------------------------------------------------ sessions
    def create_session(self, session_id: str, source_type: str, source_name: str, config: dict,
                       status: str = "queued", model: str = "") -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO sessions (id, created_at, source_type, source_name, status, config_json, model) "
                "VALUES (?,?,?,?,?,?,?)",
                (session_id, time.time(), source_type, source_name, status, json.dumps(config), model))

    def update_session(self, session_id: str, **fields: Any) -> None:
        if not fields:
            return
        for k in list(fields):
            if k in JSON_FIELDS and not isinstance(fields[k], str) and fields[k] is not None:
                fields[k] = json.dumps(fields[k])
        cols = ", ".join(f"{k}=?" for k in fields)
        with self._lock:
            self._conn.execute(f"UPDATE sessions SET {cols} WHERE id=?", (*fields.values(), session_id))

    def get_session(self, session_id: str) -> Optional[dict]:
        with self._lock:
            row = self._conn.execute("SELECT * FROM sessions WHERE id=?", (session_id,)).fetchone()
        return self._row(row) if row else None

    def list_sessions(self, limit: int = 100) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM sessions ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
        out = []
        for r in rows:
            d = self._row(r)
            s = d.pop("summary") or {}
            s.pop("timeseries", None)
            d["summary"] = s
            out.append(d)
        return out

    def delete_session(self, session_id: str) -> None:
        with self._lock:
            for table in ("track_records", "events", "plates"):
                self._conn.execute(f"DELETE FROM {table} WHERE session_id=?", (session_id,))
            self._conn.execute("DELETE FROM sessions WHERE id=?", (session_id,))

    def mark_interrupted(self) -> None:
        """Sessions left running by a previous process (crash/restart) cannot resume."""
        with self._lock:
            self._conn.execute(
                "UPDATE sessions SET status='failed', error='Server restarted during processing' "
                "WHERE status IN ('queued','processing','live')")

    @staticmethod
    def _row(row: sqlite3.Row) -> dict:
        d = dict(row)
        for k in JSON_FIELDS:
            d[k.removesuffix("_json")] = json.loads(d.pop(k)) if d.get(k) else None
        return d

    # ------------------------------------------------------------------ records
    def add_records(self, rows: list[tuple]) -> None:
        if rows:
            with self._lock:
                self._conn.executemany("INSERT INTO track_records VALUES (?,?,?,?,?,?,?,?,?,?)", rows)

    def add_events(self, rows: list[tuple]) -> None:
        if rows:
            with self._lock:
                self._conn.executemany("INSERT INTO events VALUES (?,?,?,?,?,?,?,?,?)", rows)

    # ------------------------------------------------------------------ plates
    def add_plates(self, rows: list[tuple]) -> None:
        if rows:
            with self._lock:
                self._conn.executemany(
                    f"INSERT OR REPLACE INTO plates ({', '.join(PLATE_COLUMNS)}) "
                    f"VALUES ({', '.join('?' * len(PLATE_COLUMNS))})", rows)

    @staticmethod
    def _plate(row: sqlite3.Row) -> dict:
        d = dict(row)
        d["candidates"] = json.loads(d.pop("candidates_json") or "{}")
        return d

    def list_plates(self, session_id: str) -> list[dict]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM plates WHERE session_id=? ORDER BY best_t", (session_id,)).fetchall()
        return [self._plate(r) for r in rows]

    def get_plate(self, session_id: str, track_id: int) -> Optional[dict]:
        with self._lock:
            row = self._conn.execute("SELECT * FROM plates WHERE session_id=? AND track_id=?",
                                     (session_id, track_id)).fetchone()
        return self._plate(row) if row else None

    def search_plates(self, query: str, limit: int = 200) -> list[dict]:
        """Plates containing ``query`` (letters and digits only, case-insensitive), newest first."""
        q = "".join(c for c in query.upper() if c.isascii() and c.isalnum())  # so no LIKE wildcards remain
        with self._lock:
            rows = self._conn.execute(
                "SELECT p.*, s.source_name, s.created_at FROM plates p JOIN sessions s ON s.id = p.session_id "
                "WHERE p.text != '' AND p.text LIKE ? ORDER BY s.created_at DESC, p.best_t LIMIT ?",
                (f"%{q}%", limit)).fetchall()
        return [self._plate(r) for r in rows]

    def iter_query(self, sql: str, params: tuple = (), batch: int = 2000) -> Iterator[sqlite3.Row]:
        # A separate read-only connection so long exports don't block writers.
        conn = sqlite3.connect(str(self.path))
        try:
            cur = conn.execute(sql, params)
            while True:
                rows = cur.fetchmany(batch)
                if not rows:
                    break
                yield from rows
        finally:
            conn.close()

    def count(self, table: str, session_id: str) -> int:
        with self._lock:
            return self._conn.execute(f"SELECT COUNT(*) FROM {table} WHERE session_id=?", (session_id,)).fetchone()[0]
