"""SQLite persistence for analyses and human reviews."""

import json
import sqlite3
from pathlib import Path
from typing import Optional


DB_PATH = Path(__file__).resolve().parents[1] / "data" / "maintenance.db"


def connect():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS analyses (
            analysis_id TEXT PRIMARY KEY,
            sample_id TEXT NOT NULL,
            created_at TEXT NOT NULL,
            payload TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS reviews (
            analysis_id TEXT PRIMARY KEY REFERENCES analyses(analysis_id),
            decision TEXT NOT NULL CHECK(decision IN ('confirmed','rejected')),
            note TEXT,
            reviewed_at TEXT NOT NULL
        );
    """)
    return conn


def save_analysis(record: dict):
    with connect() as conn:
        conn.execute(
            "INSERT INTO analyses VALUES (?, ?, ?, ?)",
            (record["analysis_id"], record["sample_id"], record["created_at"], json.dumps(record, ensure_ascii=False)),
        )


def read_analysis(analysis_id: str):
    with connect() as conn:
        row = conn.execute("SELECT payload FROM analyses WHERE analysis_id=?", (analysis_id,)).fetchone()
        review = conn.execute("SELECT * FROM reviews WHERE analysis_id=?", (analysis_id,)).fetchone()
    if row is None:
        return None
    result = json.loads(row["payload"])
    result["review"] = dict(review) if review else None
    return result


def save_review(analysis_id: str, decision: str, note: Optional[str], reviewed_at: str):
    with connect() as conn:
        conn.execute("INSERT INTO reviews VALUES (?, ?, ?, ?)", (analysis_id, decision, note, reviewed_at))
    return {"analysis_id": analysis_id, "decision": decision, "note": note, "reviewed_at": reviewed_at}
