from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path


@dataclass(frozen=True)
class RealizedPnl:
    pnl: float
    num_trades: int


def realized_pnl_since(
    db_path: Path, *, symbol: str, mode: str, since: datetime
) -> RealizedPnl:
    """Реализованный PnL закрытых сделок с момента since (включительно) — источник
    и для /pnl в Telegram, и для дневного автоотчёта (Фаза 7)."""
    conn = sqlite3.connect(db_path)
    try:
        row = conn.execute(
            """SELECT COALESCE(SUM(pnl), 0) AS total, COUNT(*) AS n FROM trades
               WHERE symbol = ? AND mode = ? AND status = 'closed' AND closed_at >= ?""",
            (symbol, mode, since.isoformat()),
        ).fetchone()
    finally:
        conn.close()
    return RealizedPnl(pnl=float(row[0]), num_trades=int(row[1]))


def today_realized_pnl(db_path: Path, *, symbol: str, mode: str) -> RealizedPnl:
    return realized_pnl_since(db_path, symbol=symbol, mode=mode, since=_start_of_today())


@dataclass(frozen=True)
class EquityChange:
    equity_start: float | None
    equity_now: float | None

    @property
    def pnl(self) -> float | None:
        if self.equity_start is None or self.equity_now is None:
            return None
        return self.equity_now - self.equity_start


def equity_change_since(db_path: Path, *, mode: str, since: datetime) -> EquityChange:
    """Изменение эквити (mark-to-market, включает нереализованный PnL) с момента
    since — устойчивее к режиму live, чем realized_pnl_since: BybitBroker не пишет
    сделки в SQLite (биржа — источник истины, см. Фазу 6), но equity_snapshots
    заполняется для обоих режимов через on_equity_snapshot (execution/live_trader.py)."""
    conn = sqlite3.connect(db_path)
    try:
        start_row = conn.execute(
            "SELECT equity FROM equity_snapshots WHERE mode = ? AND ts >= ? "
            "ORDER BY ts ASC LIMIT 1",
            (mode, since.isoformat()),
        ).fetchone()
        latest_row = conn.execute(
            "SELECT equity FROM equity_snapshots WHERE mode = ? ORDER BY ts DESC LIMIT 1",
            (mode,),
        ).fetchone()
    finally:
        conn.close()
    return EquityChange(
        equity_start=float(start_row[0]) if start_row else None,
        equity_now=float(latest_row[0]) if latest_row else None,
    )


def today_equity_change(db_path: Path, *, mode: str) -> EquityChange:
    return equity_change_since(db_path, mode=mode, since=_start_of_today())


def _start_of_today() -> datetime:
    return datetime.now(UTC).replace(hour=0, minute=0, second=0, microsecond=0)
