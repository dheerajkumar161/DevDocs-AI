"""Conversations, feedback and usage metrics in SQLite."""

import json
import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS conversations (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS turns (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    question TEXT NOT NULL,
    answer TEXT NOT NULL,
    sources TEXT NOT NULL,
    answered INTEGER NOT NULL,
    retrieval_ms REAL NOT NULL,
    total_ms REAL NOT NULL,
    feedback INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS turns_by_conversation ON turns(conversation_id);
"""


class History:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._path = path
        with self._db() as db:
            db.executescript(SCHEMA)

    @contextmanager
    def _db(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self._path)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        try:
            with db:
                yield db
        finally:
            db.close()

    def save(
        self,
        conversation_id: str | None,
        question: str,
        answer: str,
        sources: list[dict],
        answered: bool,
        retrieval_ms: float,
        total_ms: float,
    ) -> tuple[str, int]:
        conversation_id = conversation_id or uuid.uuid4().hex
        with self._db() as db:
            db.execute(
                "INSERT OR IGNORE INTO conversations (id, title) VALUES (?, ?)",
                (conversation_id, question[:80]),
            )
            cursor = db.execute(
                "INSERT INTO turns (conversation_id, question, answer, sources, answered,"
                " retrieval_ms, total_ms) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (conversation_id, question, answer, json.dumps(sources), answered,
                 retrieval_ms, total_ms),
            )
            return conversation_id, cursor.lastrowid

    def conversations(self) -> list[dict]:
        with self._db() as db:
            rows = db.execute(
                "SELECT c.id, c.title, c.created_at, COUNT(t.id) AS turns FROM conversations c"
                " JOIN turns t ON t.conversation_id = c.id GROUP BY c.id ORDER BY MAX(t.id) DESC"
            )
            return [dict(r) for r in rows]

    def turns(self, conversation_id: str, last: int | None = None) -> list[dict]:
        with self._db() as db:
            rows = db.execute(
                "SELECT * FROM turns WHERE conversation_id = ? ORDER BY id DESC LIMIT ?",
                (conversation_id, -1 if last is None else last),
            ).fetchall()
        return [{**dict(r), "sources": json.loads(r["sources"])} for r in reversed(rows)]

    def delete(self, conversation_id: str) -> bool:
        with self._db() as db:
            sql = "DELETE FROM conversations WHERE id = ?"
            return db.execute(sql, (conversation_id,)).rowcount > 0

    def rate(self, turn_id: int, value: int) -> bool:
        with self._db() as db:
            sql = "UPDATE turns SET feedback = ? WHERE id = ?"
            return db.execute(sql, (value, turn_id)).rowcount > 0

    def stats(self) -> dict:
        with self._db() as db:
            row = db.execute(
                "SELECT COUNT(*) AS questions, COALESCE(SUM(answered), 0) AS answered,"
                " COALESCE(SUM(feedback = 1), 0) AS helpful,"
                " COALESCE(SUM(feedback = -1), 0) AS unhelpful,"
                " ROUND(AVG(retrieval_ms), 1) AS avg_retrieval_ms,"
                " ROUND(AVG(total_ms), 1) AS avg_total_ms FROM turns"
            ).fetchone()
            return dict(row)
