import sqlite3
import json
from datetime import datetime
from pathlib import Path

DB_PATH = Path("data/geoinsight.db")


def _conn():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    return con


def init_db():
    with _conn() as con:
        con.executescript("""
        CREATE TABLE IF NOT EXISTS queries (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            ts              TEXT    NOT NULL,
            question        TEXT    NOT NULL,
            answer          TEXT    NOT NULL,
            sources         TEXT    NOT NULL,
            retrieval_lat   REAL,
            llm_lat         REAL,
            feedback        INTEGER DEFAULT NULL
        );
        """)


def log_query(
    question: str,
    answer: str,
    hits: list,
    retrieval_lat: float = None,
    llm_lat: float = None,
) -> int:
    """Insert a query row and return its id."""
    init_db()
    sources = json.dumps([
        {"rank": i + 1, "source": h["source_name"], "url": h["source_url"]}
        for i, h in enumerate(hits)
    ])
    with _conn() as con:
        cur = con.execute(
            """INSERT INTO queries
               (ts, question, answer, sources, retrieval_lat, llm_lat)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (datetime.utcnow().isoformat(), question, answer,
             sources, retrieval_lat, llm_lat),
        )
        return cur.lastrowid


def log_feedback(query_id: int, feedback: int):
    """Update feedback for a query. feedback: 1 = thumbs up, -1 = thumbs down."""
    init_db()
    with _conn() as con:
        con.execute(
            "UPDATE queries SET feedback = ? WHERE id = ?",
            (feedback, query_id),
        )


def recent_queries(limit: int = 50) -> list:
    """Return the most recent queries as a list of dicts."""
    init_db()
    with _conn() as con:
        rows = con.execute(
            "SELECT * FROM queries ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    return [dict(r) for r in rows]


def feedback_stats() -> dict:
    """Return thumbs up/down counts."""
    init_db()
    with _conn() as con:
        row = con.execute("""
            SELECT
                COUNT(*)                          AS total,
                SUM(CASE WHEN feedback = 1  THEN 1 ELSE 0 END) AS thumbs_up,
                SUM(CASE WHEN feedback = -1 THEN 1 ELSE 0 END) AS thumbs_down
            FROM queries
        """).fetchone()
    return dict(row)