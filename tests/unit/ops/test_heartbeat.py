from __future__ import annotations

from datetime import timedelta
from pathlib import Path

from tradingbot.data.storage import init_db
from tradingbot.ops.heartbeat import is_stale, read_heartbeat, write_heartbeat


def _db(tmp_path: Path) -> Path:
    db_path = tmp_path / "test.sqlite3"
    init_db(db_path, schema_path=Path("db/schema.sql"))
    return db_path


def test_read_heartbeat_returns_none_when_never_written(tmp_path: Path) -> None:
    db_path = _db(tmp_path)
    assert read_heartbeat(db_path) is None


def test_write_then_read_roundtrip(tmp_path: Path) -> None:
    db_path = _db(tmp_path)
    write_heartbeat(db_path, mode="paper", iteration=3)

    hb = read_heartbeat(db_path)
    assert hb is not None
    assert hb.mode == "paper"
    assert hb.iteration == 3


def test_write_heartbeat_upserts_single_row(tmp_path: Path) -> None:
    db_path = _db(tmp_path)
    write_heartbeat(db_path, mode="paper", iteration=1)
    write_heartbeat(db_path, mode="paper", iteration=2)

    hb = read_heartbeat(db_path)
    assert hb is not None
    assert hb.iteration == 2

    import sqlite3

    conn = sqlite3.connect(db_path)
    try:
        count = conn.execute("SELECT COUNT(*) FROM heartbeats").fetchone()[0]
    finally:
        conn.close()
    assert count == 1


def test_is_stale_missing_heartbeat_is_stale() -> None:
    assert is_stale(None, max_age_sec=60.0) is True


def test_is_stale_fresh_heartbeat_is_not_stale(tmp_path: Path) -> None:
    db_path = _db(tmp_path)
    write_heartbeat(db_path, mode="paper", iteration=1)
    hb = read_heartbeat(db_path)

    assert is_stale(hb, max_age_sec=60.0, now=hb.ts + timedelta(seconds=5)) is False


def test_is_stale_old_heartbeat_is_stale(tmp_path: Path) -> None:
    db_path = _db(tmp_path)
    write_heartbeat(db_path, mode="paper", iteration=1)
    hb = read_heartbeat(db_path)

    assert is_stale(hb, max_age_sec=60.0, now=hb.ts + timedelta(seconds=120)) is True
