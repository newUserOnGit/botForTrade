from __future__ import annotations

import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path

from tradingbot.data.storage import init_db
from tradingbot.ops.pnl import equity_change_since, realized_pnl_since


def _db(tmp_path: Path) -> Path:
    db_path = tmp_path / "test.sqlite3"
    init_db(db_path, schema_path=Path("db/schema.sql"))
    return db_path


def _insert_snapshot(db_path: Path, *, ts: datetime, equity: float, mode: str) -> None:
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
            "INSERT INTO equity_snapshots (ts, equity, mode) VALUES (?, ?, ?)",
            (ts.isoformat(), equity, mode),
        )
        conn.commit()
    finally:
        conn.close()


def _insert_closed_trade(
    db_path: Path, *, closed_at: datetime, pnl: float, symbol: str, mode: str
) -> None:
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
            """INSERT INTO trades
               (client_order_id, symbol, side, qty, entry_price, exit_price, opened_at,
                closed_at, pnl, fee, status, strategy, mode)
               VALUES (?, ?, 'buy', 1.0, 100.0, 105.0, ?, ?, ?, 0, 'closed', 'test', ?)""",
            (
                f"order-{symbol}-{mode}-{closed_at.timestamp()}",
                symbol,
                closed_at.isoformat(),
                closed_at.isoformat(),
                pnl,
                mode,
            ),
        )
        conn.commit()
    finally:
        conn.close()


def test_equity_change_since_no_snapshots_returns_none(tmp_path: Path) -> None:
    db_path = _db(tmp_path)
    change = equity_change_since(db_path, mode="paper", since=datetime.now(UTC))
    assert change.equity_start is None
    assert change.equity_now is None
    assert change.pnl is None


def test_equity_change_since_computes_difference(tmp_path: Path) -> None:
    db_path = _db(tmp_path)
    since = datetime(2026, 1, 1, tzinfo=UTC)
    _insert_snapshot(db_path, ts=since + timedelta(hours=1), equity=10_000.0, mode="paper")
    _insert_snapshot(db_path, ts=since + timedelta(hours=2), equity=10_050.0, mode="paper")
    _insert_snapshot(db_path, ts=since + timedelta(hours=3), equity=9_900.0, mode="paper")

    change = equity_change_since(db_path, mode="paper", since=since)

    assert change.equity_start == 10_000.0
    assert change.equity_now == 9_900.0
    assert change.pnl == -100.0


def test_equity_change_since_ignores_snapshots_before_cutoff(tmp_path: Path) -> None:
    db_path = _db(tmp_path)
    since = datetime(2026, 1, 2, tzinfo=UTC)
    _insert_snapshot(db_path, ts=since - timedelta(hours=1), equity=5_000.0, mode="paper")
    _insert_snapshot(db_path, ts=since + timedelta(minutes=1), equity=8_000.0, mode="paper")

    change = equity_change_since(db_path, mode="paper", since=since)

    assert change.equity_start == 8_000.0


def test_equity_change_since_separates_by_mode(tmp_path: Path) -> None:
    db_path = _db(tmp_path)
    since = datetime(2026, 1, 1, tzinfo=UTC)
    _insert_snapshot(db_path, ts=since + timedelta(hours=1), equity=10_000.0, mode="paper")
    _insert_snapshot(db_path, ts=since + timedelta(hours=1), equity=999.0, mode="live")

    change = equity_change_since(db_path, mode="live", since=since)

    assert change.equity_start == 999.0


def test_realized_pnl_since_sums_only_matching_symbol_and_mode(tmp_path: Path) -> None:
    db_path = _db(tmp_path)
    since = datetime(2026, 1, 1, tzinfo=UTC)
    _insert_closed_trade(
        db_path, closed_at=since + timedelta(hours=1), pnl=10.0, symbol="BTCUSDT", mode="paper"
    )
    _insert_closed_trade(
        db_path, closed_at=since + timedelta(hours=2), pnl=5.0, symbol="BTCUSDT", mode="paper"
    )
    _insert_closed_trade(
        db_path, closed_at=since + timedelta(hours=1), pnl=100.0, symbol="ETHUSDT", mode="paper"
    )
    _insert_closed_trade(
        db_path, closed_at=since + timedelta(hours=1), pnl=100.0, symbol="BTCUSDT", mode="live"
    )

    result = realized_pnl_since(db_path, symbol="BTCUSDT", mode="paper", since=since)

    assert result.pnl == 15.0
    assert result.num_trades == 2
