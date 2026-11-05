"""SQLite event store: frame predictions, incidents, reviews. Stdlib only."""
import json
import sqlite3
import time
import uuid

SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    frame_time REAL NOT NULL,
    source TEXT NOT NULL,
    predicted TEXT NOT NULL,
    fire_p REAL, smoke_p REAL, normal_p REAL,
    confidence REAL,
    latency_ms REAL,
    model_mode TEXT
);
CREATE TABLE IF NOT EXISTS incidents (
    id TEXT PRIMARY KEY,
    created REAL NOT NULL,
    event_type TEXT NOT NULL,
    source TEXT NOT NULL,
    frame_time REAL,
    confidence REAL,
    verification TEXT DEFAULT 'pending',
    summary TEXT DEFAULT '',
    evidence TEXT DEFAULT '[]',
    review TEXT DEFAULT 'unreviewed',
    alert_sent INTEGER DEFAULT 0
);
"""


class Store:
    def __init__(self, path):
        self.path = path
        conn = sqlite3.connect(path)
        try:
            conn.executescript(SCHEMA)
            conn.commit()
        finally:
            conn.close()

    def _conn(self):
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        return conn

    # ---- predictions ----
    def add_prediction(self, rec):
        conn = self._conn()
        try:
            conn.execute(
                "INSERT INTO predictions (ts, frame_time, source, predicted,"
                " fire_p, smoke_p, normal_p, confidence, latency_ms, model_mode)"
                " VALUES (?,?,?,?,?,?,?,?,?,?)",
                (time.time(), rec.get("frame_time", 0.0), rec.get("source", "?"),
                 rec.get("predicted", "normal"),
                 rec.get("fire_p", 0.0), rec.get("smoke_p", 0.0),
                 rec.get("normal_p", 0.0), rec.get("confidence", 0.0),
                 rec.get("latency_ms", 0.0), rec.get("model_mode", "?")))
            conn.commit()
        finally:
            conn.close()

    def counts(self):
        conn = self._conn()
        try:
            rows = conn.execute(
                "SELECT predicted, COUNT(*) c FROM predictions GROUP BY predicted"
            ).fetchall()
            return {r["predicted"]: r["c"] for r in rows}
        finally:
            conn.close()

    def recent_predictions(self, limit=50):
        conn = self._conn()
        try:
            return [dict(r) for r in conn.execute(
                "SELECT * FROM predictions ORDER BY id DESC LIMIT ?", (limit,))]
        finally:
            conn.close()

    # ---- incidents ----
    def create_incident(self, event_type, source, frame_time, confidence,
                        summary="", evidence=()):
        iid = "INC-" + uuid.uuid4().hex[:8].upper()
        conn = self._conn()
        try:
            conn.execute(
                "INSERT INTO incidents (id, created, event_type, source,"
                " frame_time, confidence, summary, evidence)"
                " VALUES (?,?,?,?,?,?,?,?)",
                (iid, time.time(), event_type, source, frame_time,
                 confidence, summary, json.dumps(list(evidence))))
            conn.commit()
        finally:
            conn.close()
        return iid

    def update_incident(self, iid, **fields):
        allowed = {"verification", "summary", "evidence", "review", "alert_sent"}
        sets = {k: (json.dumps(v) if k == "evidence" else v)
                for k, v in fields.items() if k in allowed}
        if not sets:
            return
        conn = self._conn()
        try:
            conn.execute(
                "UPDATE incidents SET %s WHERE id = ?" %
                ", ".join("%s = ?" % k for k in sets),
                list(sets.values()) + [iid])
            conn.commit()
        finally:
            conn.close()

    def get_incident(self, iid):
        conn = self._conn()
        try:
            row = conn.execute(
                "SELECT * FROM incidents WHERE id = ?", (iid,)).fetchone()
            return dict(row) if row else None
        finally:
            conn.close()

    def list_incidents(self, limit=100):
        conn = self._conn()
        try:
            return [dict(r) for r in conn.execute(
                "SELECT * FROM incidents ORDER BY created DESC LIMIT ?", (limit,))]
        finally:
            conn.close()
