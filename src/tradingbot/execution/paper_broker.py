from __future__ import annotations

import sqlite3
from datetime import UTC, datetime
from pathlib import Path

from tradingbot.execution.broker import BrokerPosition, OrderRequest, OrderResult, OrderStatus


def _order_row_to_result(row: sqlite3.Row) -> OrderResult:
    return OrderResult(
        client_order_id=row["client_order_id"],
        exchange_order_id=row["exchange_order_id"],
        status=OrderStatus(row["status"]),
        filled_qty=row["filled_qty"],
        avg_fill_price=row["avg_fill_price"],
        reason=row["reason"],
    )


class PaperBroker:
    """Симулирует исполнение ордеров локально по переданной reference_price — не шлёт
    ничего на биржу, ключи не нужны, безопасен для dry-run.

    Идемпотентность и текущая позиция живут в SQLite (db/schema.sql: orders/trades/
    positions), а не в памяти процесса: рестарт процесса на том же баре не создаёт
    дублирующий ордер (UNIQUE client_order_id в orders) и не теряет позицию.
    Поддерживает только полное закрытие позиции за один ордер (без частичного
    закрытия) — этого достаточно для одного инструмента и одной позиции за раз.
    """

    def __init__(
        self,
        *,
        db_path: Path,
        symbol: str,
        strategy_name: str,
        initial_capital: float,
        taker_fee: float,
        slippage_pct: float,
    ) -> None:
        self._db_path = db_path
        self._symbol = symbol
        self._strategy_name = strategy_name
        self._initial_capital = initial_capital
        self._taker_fee = taker_fee
        self._slippage_pct = slippage_pct

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def place_order(
        self, request: OrderRequest, *, reference_price: float | None = None
    ) -> OrderResult:
        if reference_price is None:
            raise ValueError("PaperBroker требует reference_price для симуляции филла")

        conn = self._connect()
        try:
            existing = conn.execute(
                "SELECT * FROM orders WHERE client_order_id = ?", (request.client_order_id,)
            ).fetchone()
            if existing is not None:
                return _order_row_to_result(existing)

            if request.side == "buy":
                fill_price = reference_price * (1 + self._slippage_pct)
            else:
                fill_price = reference_price * (1 - self._slippage_pct)
            fee = request.qty * fill_price * self._taker_fee
            now = datetime.now(UTC).isoformat()
            purpose = "close" if request.reduce_only else "open"

            conn.execute(
                """INSERT INTO orders
                   (client_order_id, exchange_order_id, symbol, side, qty, purpose, status,
                    avg_fill_price, filled_qty, fee, reason, mode, created_at)
                   VALUES (?, NULL, ?, ?, ?, ?, ?, ?, ?, ?, NULL, 'paper', ?)""",
                (
                    request.client_order_id,
                    request.symbol,
                    request.side,
                    request.qty,
                    purpose,
                    OrderStatus.FILLED.value,
                    fill_price,
                    request.qty,
                    fee,
                    now,
                ),
            )

            if request.reduce_only:
                self._apply_close(conn, request, fill_price, fee, now)
            else:
                self._apply_open(conn, request, fill_price, fee, now)

            conn.commit()
            return OrderResult(
                client_order_id=request.client_order_id,
                exchange_order_id=None,
                status=OrderStatus.FILLED,
                filled_qty=request.qty,
                avg_fill_price=fill_price,
            )
        finally:
            conn.close()

    def _apply_open(
        self,
        conn: sqlite3.Connection,
        request: OrderRequest,
        fill_price: float,
        fee: float,
        now: str,
    ) -> None:
        position_side = "long" if request.side == "buy" else "short"
        conn.execute(
            """INSERT INTO positions (symbol, side, qty, entry_price, updated_at)
               VALUES (?, ?, ?, ?, ?)
               ON CONFLICT(symbol) DO UPDATE SET
                 side = excluded.side, qty = excluded.qty,
                 entry_price = excluded.entry_price, updated_at = excluded.updated_at""",
            (request.symbol, position_side, request.qty, fill_price, now),
        )
        conn.execute(
            """INSERT INTO trades
               (client_order_id, symbol, side, qty, entry_price, opened_at, fee, status,
                strategy, mode)
               VALUES (?, ?, ?, ?, ?, ?, ?, 'open', ?, 'paper')""",
            (
                request.client_order_id,
                request.symbol,
                request.side,
                request.qty,
                fill_price,
                now,
                fee,
                self._strategy_name,
            ),
        )

    def _apply_close(
        self,
        conn: sqlite3.Connection,
        request: OrderRequest,
        fill_price: float,
        fee: float,
        now: str,
    ) -> None:
        open_trade = conn.execute(
            "SELECT * FROM trades WHERE symbol = ? AND status = 'open' "
            "ORDER BY opened_at DESC LIMIT 1",
            (request.symbol,),
        ).fetchone()
        if open_trade is None:
            raise ValueError(f"нет открытой сделки для {request.symbol}, закрывать нечего")

        entry_price = open_trade["entry_price"]
        total_fee = open_trade["fee"] + fee
        if open_trade["side"] == "buy":
            pnl = request.qty * (fill_price - entry_price) - total_fee
        else:
            pnl = request.qty * (entry_price - fill_price) - total_fee

        conn.execute(
            """UPDATE trades SET exit_price = ?, closed_at = ?, pnl = ?, fee = ?, status = 'closed'
               WHERE client_order_id = ?""",
            (fill_price, now, pnl, total_fee, open_trade["client_order_id"]),
        )
        conn.execute(
            """INSERT INTO positions (symbol, side, qty, entry_price, updated_at)
               VALUES (?, 'flat', 0, NULL, ?)
               ON CONFLICT(symbol) DO UPDATE SET
                 side = 'flat', qty = 0, entry_price = NULL, updated_at = excluded.updated_at""",
            (request.symbol, now),
        )

    def get_position(self, symbol: str) -> BrokerPosition:
        conn = self._connect()
        try:
            row = conn.execute("SELECT * FROM positions WHERE symbol = ?", (symbol,)).fetchone()
        finally:
            conn.close()
        if row is None:
            return BrokerPosition(symbol=symbol, side="flat", qty=0.0, entry_price=None)
        return BrokerPosition(
            symbol=symbol, side=row["side"], qty=row["qty"], entry_price=row["entry_price"]
        )

    def get_equity(self, *, reference_price: float | None = None) -> float:
        conn = self._connect()
        try:
            realized = conn.execute(
                "SELECT COALESCE(SUM(pnl), 0) AS total FROM trades "
                "WHERE mode = 'paper' AND status = 'closed'"
            ).fetchone()["total"]
            open_fees = conn.execute(
                "SELECT COALESCE(SUM(fee), 0) AS total FROM trades "
                "WHERE mode = 'paper' AND status = 'open'"
            ).fetchone()["total"]
            position = conn.execute(
                "SELECT * FROM positions WHERE symbol = ?", (self._symbol,)
            ).fetchone()
        finally:
            conn.close()

        equity = self._initial_capital + realized - open_fees
        if position is not None and position["side"] != "flat" and reference_price is not None:
            qty = position["qty"]
            entry_price = position["entry_price"]
            if position["side"] == "long":
                equity += qty * (reference_price - entry_price)
            else:
                equity += qty * (entry_price - reference_price)
        return equity

    def snapshot_equity(self, *, reference_price: float | None = None) -> float:
        equity = self.get_equity(reference_price=reference_price)
        conn = self._connect()
        try:
            conn.execute(
                "INSERT INTO equity_snapshots (ts, equity, mode) VALUES (?, ?, 'paper')",
                (datetime.now(UTC).isoformat(), equity),
            )
            conn.commit()
        finally:
            conn.close()
        return equity
