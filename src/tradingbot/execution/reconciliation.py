from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path

from tradingbot.execution.broker import Broker, BrokerPosition


@dataclass(frozen=True)
class ReconciliationResult:
    matches: bool
    exchange_position: BrokerPosition
    local_position: BrokerPosition
    detail: str | None = None


def read_local_position(db_path: Path, symbol: str) -> BrokerPosition:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        row = conn.execute("SELECT * FROM positions WHERE symbol = ?", (symbol,)).fetchone()
    finally:
        conn.close()
    if row is None:
        return BrokerPosition(symbol=symbol, side="flat", qty=0.0, entry_price=None)
    return BrokerPosition(
        symbol=symbol, side=row["side"], qty=row["qty"], entry_price=row["entry_price"]
    )


def reconcile_positions(
    broker: Broker, symbol: str, db_path: Path, *, qty_tolerance: float = 1e-9
) -> ReconciliationResult:
    """Сверяет реальную позицию на бирже с локальной БД при старте.

    При расхождении вызывающий код (CLI live/dry-run) обязан остановиться и не
    открывать новых ордеров, пока расхождение не будет разобрано вручную — жёсткое
    правило проекта. Эта функция сама ничего не чинит и не торгует, только сравнивает.
    """
    exchange_position = broker.get_position(symbol)
    local_position = read_local_position(db_path, symbol)

    matches = exchange_position.side == local_position.side and (
        abs(exchange_position.qty - local_position.qty) <= qty_tolerance
    )
    detail = None
    if not matches:
        detail = (
            f"биржа: {exchange_position.side} qty={exchange_position.qty}; "
            f"локально: {local_position.side} qty={local_position.qty}"
        )
    return ReconciliationResult(
        matches=matches,
        exchange_position=exchange_position,
        local_position=local_position,
        detail=detail,
    )
