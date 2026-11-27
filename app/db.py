"""SQLite storage for summary history and dashboard analytics."""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager

from app.config import DB_PATH

SCHEMA = """
CREATE TABLE IF NOT EXISTS summaries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at REAL NOT NULL,
    source_type TEXT NOT NULL,
    filename TEXT,
    detected_lang TEXT,
    target_lang TEXT,
    output_format TEXT,
    input_words INTEGER,
    summary_words INTEGER,
    chunks INTEGER,
    tokens_saved INTEGER,
    seconds REAL,
    summary TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_summaries_created ON summaries(created_at);
"""


@contextmanager
def connect():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        with conn:  # commits on success, rolls back on error
            yield conn
    finally:
        conn.close()


def init_db() -> None:
    with connect() as conn:
        conn.executescript(SCHEMA)


def save_summary(**fields) -> int:
    cols = ", ".join(fields)  # column names come from code, never from users
    marks = ", ".join("?" for _ in fields)
    with connect() as conn:
        cur = conn.execute(f"INSERT INTO summaries ({cols}) VALUES ({marks})", tuple(fields.values()))
        return cur.lastrowid


def get_summary(sid: int) -> dict | None:
    with connect() as conn:
        row = conn.execute("SELECT * FROM summaries WHERE id = ?", (sid,)).fetchone()
    return dict(row) if row else None


def history(limit: int = 20) -> list[dict]:
    with connect() as conn:
        rows = conn.execute("""
            SELECT id, created_at, source_type, filename, detected_lang, target_lang,
                   output_format, input_words, summary_words, summary,
                   CASE WHEN input_words > 0
                        THEN ROUND(100.0 * (1 - summary_words * 1.0 / input_words), 1)
                        ELSE 0 END AS compression
            FROM summaries ORDER BY id DESC LIMIT ?""", (limit,)).fetchall()
    return [dict(r) for r in rows]


def analytics() -> dict:
    with connect() as conn:
        totals = dict(conn.execute("""
            SELECT COUNT(*) AS total,
                   COALESCE(SUM(input_words), 0) AS words_in,
                   COALESCE(SUM(summary_words), 0) AS words_out,
                   COALESCE(SUM(tokens_saved), 0) AS tokens_saved,
                   COALESCE(ROUND(AVG(seconds), 2), 0) AS avg_seconds
            FROM summaries""").fetchone())

        def grouped(column: str, limit: int = 10) -> list[dict]:
            rows = conn.execute(
                f"SELECT {column} AS name, COUNT(*) AS n FROM summaries "
                f"GROUP BY {column} ORDER BY n DESC LIMIT ?", (limit,))
            return [dict(r) for r in rows]

        by_lang = grouped("detected_lang")
        by_source = grouped("source_type")
        by_format = grouped("output_format")
        by_day = [dict(r) for r in conn.execute("""
            SELECT date(created_at, 'unixepoch') AS day, COUNT(*) AS n
            FROM summaries GROUP BY day ORDER BY day DESC LIMIT 14""")]

    totals["words_saved_pct"] = (
        round(100 * (1 - totals["words_out"] / totals["words_in"]), 1)
        if totals["words_in"] else 0.0
    )
    return {**totals, "by_language": by_lang, "by_source": by_source,
            "by_format": by_format, "by_day": list(reversed(by_day))}