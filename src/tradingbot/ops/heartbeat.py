from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path


@dataclass(frozen=True)
class Heartbeat:
    ts: datetime
    mode: str
    iteration: int


def write_heartbeat(db_path: Path, *, mode: str, iteration: int) -> None:
    """UPSERT в единственную строку (id=1) — вызывается на каждой итерации live-цикла,
    даже если новой закрытой свечи не было, поэтому отражает "процесс жив и опрашивает
    биржу", а не "было решение"."""
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
            """INSERT INTO heartbeats (id, ts, mode, iteration) VALUES (1, ?, ?, ?)
               ON CONFLICT(id) DO UPDATE SET
                 ts = excluded.ts, mode = excluded.mode, iteration = excluded.iteration""",
            (datetime.now(UTC).isoformat(), mode, iteration),
        )
        conn.commit()
    finally:
        conn.close()


def read_heartbeat(db_path: Path) -> Heartbeat | None:
    if not db_path.exists():
        return None
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        row = conn.execute("SELECT ts, mode, iteration FROM heartbeats WHERE id = 1").fetchone()
    finally:
        conn.close()
    if row is None:
        return None
    return Heartbeat(
        ts=datetime.fromisoformat(row["ts"]), mode=row["mode"], iteration=row["iteration"]
    )


def is_stale(
    heartbeat: Heartbeat | None, *, max_age_sec: float, now: datetime | None = None
) -> bool:
    if heartbeat is None:
        return True
    now = now or datetime.now(UTC)
    age = (now - heartbeat.ts).total_seconds()
    return age > max_age_sec
