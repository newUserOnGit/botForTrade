from __future__ import annotations

import sqlite3
from pathlib import Path

from tradingbot.data.storage import init_db
from tradingbot.execution.broker import BrokerPosition
from tradingbot.execution.reconciliation import reconcile_positions


class FakeBroker:
    def __init__(self, position: BrokerPosition) -> None:
        self._position = position

    def get_position(self, symbol: str) -> BrokerPosition:
        return self._position

    def get_equity(self, *, reference_price: float | None = None) -> float:
        return 10_000.0

    def place_order(self, request: object, *, reference_price: float | None = None) -> object:
        raise NotImplementedError


def _db(tmp_path: Path) -> Path:
    db_path = tmp_path / "test.sqlite3"
    init_db(db_path, schema_path=Path("db/schema.sql"))
    return db_path


def _write_local_position(db_path: Path, side: str, qty: float) -> None:
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
            "INSERT INTO positions (symbol, side, qty, entry_price, updated_at) "
            "VALUES (?, ?, ?, ?, ?)",
            ("BTCUSDT", side, qty, 100.0 if side != "flat" else None, "2024-01-01T00:00:00"),
        )
        conn.commit()
    finally:
        conn.close()


def test_matches_when_both_flat(tmp_path: Path) -> None:
    db_path = _db(tmp_path)
    broker = FakeBroker(BrokerPosition(symbol="BTCUSDT", side="flat", qty=0.0, entry_price=None))

    result = reconcile_positions(broker, "BTCUSDT", db_path)

    assert result.matches
    assert result.detail is None


def test_matches_when_both_have_same_long_position(tmp_path: Path) -> None:
    db_path = _db(tmp_path)
    _write_local_position(db_path, "long", 1.5)
    broker = FakeBroker(BrokerPosition(symbol="BTCUSDT", side="long", qty=1.5, entry_price=100.0))

    result = reconcile_positions(broker, "BTCUSDT", db_path)

    assert result.matches


def test_mismatch_on_different_side(tmp_path: Path) -> None:
    db_path = _db(tmp_path)
    _write_local_position(db_path, "long", 1.0)
    broker = FakeBroker(BrokerPosition(symbol="BTCUSDT", side="flat", qty=0.0, entry_price=None))

    result = reconcile_positions(broker, "BTCUSDT", db_path)

    assert not result.matches
    assert result.detail is not None
    assert "биржа" in result.detail


def test_mismatch_on_different_qty(tmp_path: Path) -> None:
    db_path = _db(tmp_path)
    _write_local_position(db_path, "long", 1.0)
    broker = FakeBroker(BrokerPosition(symbol="BTCUSDT", side="long", qty=2.0, entry_price=100.0))

    result = reconcile_positions(broker, "BTCUSDT", db_path)

    assert not result.matches


def test_exchange_has_position_but_local_db_is_empty(tmp_path: Path) -> None:
    db_path = _db(tmp_path)
    broker = FakeBroker(BrokerPosition(symbol="BTCUSDT", side="short", qty=0.5, entry_price=200.0))

    result = reconcile_positions(broker, "BTCUSDT", db_path)

    assert not result.matches
    assert result.local_position.side == "flat"
