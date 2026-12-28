"""Bounded process-local session store with optional SQLite persistence."""
from collections import OrderedDict
from contextlib import contextmanager
from pathlib import Path
import sqlite3
import threading
import time
from gupt_ai.models import SessionState


class MemoryStore:
    def __init__(self, max_sessions: int = 256, ttl_seconds: int = 86400):
        if max_sessions < 1 or ttl_seconds < 1:
            raise ValueError("max_sessions and ttl_seconds must be positive")
        self.max_sessions, self.ttl_seconds = max_sessions, ttl_seconds
        self._records = OrderedDict()
        self._guard = threading.RLock()
        self._locks = [threading.RLock() for _ in range(64)]

    @contextmanager
    def session_lock(self, session_id: str):
        with self._locks[hash(session_id) % len(self._locks)]:
            yield

    def load(self, session_id: str) -> SessionState:
        with self._guard:
            record = self._records.get(session_id)
            if record is None:
                return SessionState()
            expires, state = record
            if expires <= time.monotonic():
                del self._records[session_id]
                return SessionState()
            self._records.move_to_end(session_id)
            return state.model_copy(deep=True)

    def save(self, session_id: str, state: SessionState):
        with self._guard:
            self._records[session_id] = (time.monotonic() + self.ttl_seconds, state.model_copy(deep=True))
            self._records.move_to_end(session_id)
            while len(self._records) > self.max_sessions:
                self._records.popitem(last=False)

    def delete(self, session_id: str):
        with self._guard:
            self._records.pop(session_id, None)


class SQLiteStore(MemoryStore):
    """Opt-in persistence. Use a protected local file; no encryption at rest."""
    def __init__(self, path: str | Path, max_sessions: int = 256, ttl_seconds: int = 86400):
        super().__init__(max_sessions, ttl_seconds)
        self.path = str(path)
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.path) as db:
            db.execute("PRAGMA busy_timeout=5000")
            db.execute("CREATE TABLE IF NOT EXISTS sessions (id TEXT PRIMARY KEY, body TEXT NOT NULL, expires REAL NOT NULL, touched REAL NOT NULL)")

    def load(self, session_id: str) -> SessionState:
        with self._guard:
            now = time.time()
            with sqlite3.connect(self.path, timeout=5) as db:
                db.execute("PRAGMA busy_timeout=5000")
                row = db.execute("SELECT body FROM sessions WHERE id=? AND expires>?", (session_id, now)).fetchone()
                db.execute("DELETE FROM sessions WHERE expires<=?", (now,))
                if row is None:
                    return SessionState()
                db.execute("UPDATE sessions SET touched=? WHERE id=?", (now, session_id))
                return SessionState.model_validate_json(row[0])

    def save(self, session_id: str, state: SessionState):
        now = time.time()
        with self._guard:
            with sqlite3.connect(self.path, timeout=5) as db:
                db.execute("PRAGMA busy_timeout=5000")
                db.execute("DELETE FROM sessions WHERE expires<=?", (now,))
                db.execute("INSERT OR REPLACE INTO sessions (id,body,expires,touched) VALUES (?,?,?,?)",
                           (session_id, state.model_dump_json(), now+self.ttl_seconds, now))
                db.execute("DELETE FROM sessions WHERE id IN (SELECT id FROM sessions ORDER BY touched DESC LIMIT -1 OFFSET ?)",
                           (self.max_sessions,))

    def delete(self, session_id: str):
        with self._guard:
            with sqlite3.connect(self.path, timeout=5) as db:
                db.execute("PRAGMA busy_timeout=5000")
                db.execute("DELETE FROM sessions WHERE id=?", (session_id,))
