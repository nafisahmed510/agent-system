"""Long-term memory: facts that outlive a single run.

Storage is SQLite, which ships with Python - no server, one file on disk.
Search is SQLite's built-in full-text index (FTS5), which means keyword
matching: a query finds a memory when they share words.

The intended upgrade is semantic search, where "what language is this
project in" finds "the project is written in Python" with no shared words.
That needs an embedding model, and Anthropic's API does not provide one, so
it is deliberately left for later. search() is the only method that would
change - add an embedding column, embed on write, and compare vectors here.
"""

import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_DB = Path(__file__).resolve().parent / "memory.db"

# FTS5 reads punctuation as query syntax, so a raw question like
# "what's the status?" is a syntax error. Only word characters survive.
TOKEN = re.compile(r"[A-Za-z0-9_]+")


class MemoryStore:
    """A searchable pile of facts, shared by however many agents point at it."""

    def __init__(self, path=DEFAULT_DB):
        self.path = Path(path)
        self.conn = sqlite3.connect(self.path)
        self.conn.row_factory = sqlite3.Row
        # UNINDEXED keeps source and created_at out of the search index, so a
        # query for "librarian" matches a fact's text, not its author.
        self.conn.execute(
            """
            CREATE VIRTUAL TABLE IF NOT EXISTS memories USING fts5(
                content,
                source UNINDEXED,
                created_at UNINDEXED
            )
            """
        )
        self.conn.commit()

    def write(self, content, source="unknown"):
        """Store one fact. Returns its id, or the existing id if already known."""
        content = content.strip()
        if not content:
            raise ValueError("refusing to store an empty memory")

        existing = self.conn.execute(
            "SELECT rowid FROM memories WHERE content = ?", (content,)
        ).fetchone()
        if existing:
            return existing["rowid"]

        cursor = self.conn.execute(
            "INSERT INTO memories (content, source, created_at) VALUES (?, ?, ?)",
            (content, source, datetime.now(timezone.utc).isoformat(timespec="seconds")),
        )
        self.conn.commit()
        return cursor.lastrowid

    def search(self, query, limit=5):
        """Return the facts best matching a query, most relevant first.

        bm25 is SQLite's relevance score: lower is a better match, so the
        ordering is ascending.
        """
        tokens = TOKEN.findall(query)
        if not tokens:
            return []

        # OR rather than AND: a fact sharing some of the words still surfaces.
        match = " OR ".join(f'"{token}"' for token in tokens)
        rows = self.conn.execute(
            """
            SELECT rowid, content, source, created_at, bm25(memories) AS score
            FROM memories
            WHERE memories MATCH ?
            ORDER BY score
            LIMIT ?
            """,
            (match, limit),
        ).fetchall()
        return [dict(row) for row in rows]

    def all(self, limit=100):
        """Every fact, newest first. For inspection, not for the model."""
        rows = self.conn.execute(
            "SELECT rowid, content, source, created_at FROM memories "
            "ORDER BY created_at DESC, rowid DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(row) for row in rows]

    def count(self):
        return self.conn.execute("SELECT count(*) AS n FROM memories").fetchone()["n"]

    def forget_all(self):
        """Wipe the store. Used by tests, not exposed to any agent."""
        self.conn.execute("DELETE FROM memories")
        self.conn.commit()


if __name__ == "__main__":
    store = MemoryStore()
    print(f"{store.path}  ({store.count()} memories)")
    for row in store.all():
        print(f"  [{row['rowid']}] {row['created_at']}  ({row['source']})  {row['content']}")
