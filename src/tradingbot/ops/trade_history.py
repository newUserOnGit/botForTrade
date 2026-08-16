from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

Direction = Literal["Long", "Short"]

_SIDE_TO_DIRECTION: dict[str, Direction] = {"buy": "Long", "sell": "Short"}


@dataclass(frozen=True)
class TradeRecord:
    direction: Direction
    qty: float
    entry_price: float
    exit_price: float | None
    pnl: float | None
    opened_at: str
    closed_at: str | None


@dataclass(frozen=True)
class SessionSummary:
    num_trades: int
    num_wins: int
    total_pnl: float

    @property
    def win_rate_pct(self) -> float:
        if self.num_trades == 0:
            return 0.0
        return 100.0 * self.num_wins / self.num_trades


def recent_trades(db_path: Path, *, symbol: str, mode: str, limit: int = 10) -> list[TradeRecord]:
    """Последние закрытые сделки для экрана истории в Telegram, самая новая первая.

    Источник — trades (symbol, mode, status='closed'). Для paper это единственный
    источник истины; для live — best-effort лог, который пишет BybitBroker
    (execution/bybit_broker.py) только для отображения, не для расчёта equity/PnL."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            """SELECT side, qty, entry_price, exit_price, pnl, opened_at, closed_at
               FROM trades
               WHERE symbol = ? AND mode = ? AND status = 'closed'
               ORDER BY closed_at DESC LIMIT ?""",
            (symbol, mode, limit),
        ).fetchall()
    finally:
        conn.close()

    return [
        TradeRecord(
            direction=_SIDE_TO_DIRECTION.get(row["side"], "Long"),
            qty=row["qty"],
            entry_price=row["entry_price"],
            exit_price=row["exit_price"],
            pnl=row["pnl"],
            opened_at=row["opened_at"],
            closed_at=row["closed_at"],
        )
        for row in rows
    ]


def session_summary(trades: list[TradeRecord]) -> SessionSummary:
    """Чистая функция от уже загруженного списка — не ходит в БД, легко тестировать
    отдельно от recent_trades."""
    num_trades = len(trades)
    num_wins = sum(1 for t in trades if (t.pnl or 0.0) > 0)
    total_pnl = sum(t.pnl or 0.0 for t in trades)
    return SessionSummary(num_trades=num_trades, num_wins=num_wins, total_pnl=total_pnl)
