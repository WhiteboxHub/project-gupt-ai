"""Bounded in-memory and SQLite session-store behavior."""
import time

import pytest
from gupt_ai.memory.context import ContextPolicy
from gupt_ai.memory.store import MemoryStore, SQLiteStore
from gupt_ai.models import SessionProfile, SessionState


def state_with_resume(value: str) -> SessionState:
    return SessionState(profile=SessionProfile(resume=value))


def test_memory_store_returns_isolated_copies():
    store = MemoryStore()
    store.save("session-a", state_with_resume("original"))
    loaded = store.load("session-a")
    loaded.profile.resume = "mutated by caller"
    assert store.load("session-a").profile.resume == "original"


def test_memory_store_evicts_least_recently_used_session():
    store = MemoryStore(max_sessions=2)
    store.save("a", state_with_resume("A"))
    store.save("b", state_with_resume("B"))
    assert store.load("a").profile.resume == "A"
    store.save("c", state_with_resume("C"))
    assert store.load("a").profile.resume == "A"
    assert store.load("b").profile.resume == ""
    assert store.load("c").profile.resume == "C"


def test_memory_store_expires_session(monkeypatch):
    now = [100.0]
    monkeypatch.setattr("gupt_ai.memory.store.time.monotonic", lambda: now[0])
    store = MemoryStore(ttl_seconds=10)
    store.save("session-a", state_with_resume("temporary"))
    now[0] = 111.0
    assert store.load("session-a").profile.resume == ""


def test_memory_store_delete_is_idempotent():
    store = MemoryStore()
    store.delete("missing")
    store.save("session-a", state_with_resume("private"))
    store.delete("session-a")
    store.delete("session-a")
    assert store.load("session-a").profile.resume == ""


def test_store_rejects_non_positive_limits():
    with pytest.raises(ValueError):
        MemoryStore(max_sessions=0)
    with pytest.raises(ValueError):
        MemoryStore(ttl_seconds=0)


def test_sqlite_store_persists_deletes_and_enforces_capacity(tmp_path):
    store = SQLiteStore(tmp_path / "sessions.sqlite3", max_sessions=2)
    store.save("a", state_with_resume("A"))
    store.save("b", state_with_resume("B"))
    store.load("a")
    store.save("c", state_with_resume("C"))
    assert store.load("a").profile.resume == "A"
    assert store.load("b").profile.resume == ""
    assert store.load("c").profile.resume == "C"
    store.delete("a")
    assert store.load("a").profile.resume == ""


def test_sqlite_store_creates_parent_directory_and_updates_lru(tmp_path):
    path = tmp_path / "nested" / "sessions.sqlite3"
    store = SQLiteStore(path, max_sessions=2)
    store.save("a", state_with_resume("A"))
    store.save("b", state_with_resume("B"))
    assert store.load("a").profile.resume == "A"
    store.save("c", state_with_resume("C"))
    assert store.load("a").profile.resume == "A"
    assert store.load("b").profile.resume == ""


def test_context_policy_rejects_non_positive_budgets():
    with pytest.raises(ValueError):
        ContextPolicy(recent_turns=0)
    with pytest.raises(ValueError):
        ContextPolicy(recent_chars=-1)
