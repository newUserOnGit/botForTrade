from __future__ import annotations

import sqlite3
from pathlib import Path

from tradingbot.data.storage import init_db
from tradingbot.ops.trade_history import TradeRecord, recent_trades, session_summary


def _db(tmp_path: Path) -> Path:
    db_path = tmp_path / "test.sqlite3"
    init_db(db_path, schema_path=Path("db/schema.sql"))
    return db_path


def _insert_trade(
    db_path: Path,
    *,
    client_order_id: str,
    symbol: str = "BTCUSDT",
    side: str = "buy",
    mode: str = "paper",
    status: str = "closed",
    pnl: float | None = 10.0,
    closed_at: str | None = "2024-01-01T01:00:00+00:00",
) -> None:
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
            """INSERT INTO trades
               (client_order_id, symbol, side, qty, entry_price, exit_price, opened_at,
                closed_at, pnl, fee, status, strategy, mode)
               VALUES
               (?, ?, ?, 1.0, 100.0, 105.0, '2024-01-01T00:00:00+00:00', ?, ?, 0, ?, 'test', ?)""",
            (client_order_id, symbol, side, closed_at, pnl, status, mode),
        )
        conn.commit()
    finally:
        conn.close()


def test_recent_trades_returns_only_matching_symbol_and_mode(tmp_path: Path) -> None:
    db_path = _db(tmp_path)
    _insert_trade(db_path, client_order_id="a", symbol="BTCUSDT", mode="paper")
    _insert_trade(db_path, client_order_id="b", symbol="ETHUSDT", mode="paper")
    _insert_trade(db_path, client_order_id="c", symbol="BTCUSDT", mode="live")

    trades = recent_trades(db_path, symbol="BTCUSDT", mode="paper")

    assert len(trades) == 1


def test_recent_trades_excludes_open_trades(tmp_path: Path) -> None:
    db_path = _db(tmp_path)
    _insert_trade(db_path, client_order_id="a", status="open", closed_at=None, pnl=None)

    trades = recent_trades(db_path, symbol="BTCUSDT", mode="paper")

    assert trades == []


def test_recent_trades_maps_buy_sell_to_long_short(tmp_path: Path) -> None:
    db_path = _db(tmp_path)
    _insert_trade(db_path, client_order_id="a", side="buy")
    _insert_trade(db_path, client_order_id="b", side="sell", closed_at="2024-01-01T02:00:00+00:00")

    trades = recent_trades(db_path, symbol="BTCUSDT", mode="paper")

    directions = {t.direction for t in trades}
    assert directions == {"Long", "Short"}


def test_recent_trades_orders_newest_first_and_respects_limit(tmp_path: Path) -> None:
    db_path = _db(tmp_path)
    for i in range(5):
        _insert_trade(
            db_path,
            client_order_id=f"t{i}",
            closed_at=f"2024-01-01T0{i}:00:00+00:00",
        )

    trades = recent_trades(db_path, symbol="BTCUSDT", mode="paper", limit=3)

    assert len(trades) == 3
    assert trades[0].closed_at == "2024-01-01T04:00:00+00:00"


def test_session_summary_computes_win_rate_and_total_pnl() -> None:
    trades = [
        TradeRecord(
            direction="Long", qty=1.0, entry_price=100.0, exit_price=110.0, pnl=10.0,
            opened_at="t", closed_at="t",
        ),
        TradeRecord(
            direction="Short", qty=1.0, entry_price=100.0, exit_price=105.0, pnl=-5.0,
            opened_at="t", closed_at="t",
        ),
    ]

    summary = session_summary(trades)

    assert summary.num_trades == 2
    assert summary.num_wins == 1
    assert summary.total_pnl == 5.0
    assert summary.win_rate_pct == 50.0


def test_session_summary_empty_list_has_zero_win_rate() -> None:
    summary = session_summary([])

    assert summary.num_trades == 0
    assert summary.win_rate_pct == 0.0
