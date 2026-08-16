from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from tradingbot.data.storage import init_db
from tradingbot.execution.broker import BrokerPosition
from tradingbot.ops.logging_setup import configure_json_logging
from tradingbot.ops.telegram import (
    TelegramCommandListener,
    TelegramNotifier,
    TradingState,
)
from tradingbot.risk.config import RiskConfig
from tradingbot.risk.manager import RiskManager


class FakeTelegramClient:
    def __init__(self, *, updates: list[list[dict[str, Any]]] | None = None) -> None:
        self.sent: list[tuple[str, str]] = []
        self.reply_markups: list[Any] = []
        self.answered_callbacks: list[tuple[str, str | None]] = []
        self._update_batches = updates or []
        self.send_should_fail = False

    def send_message(self, chat_id: str, text: str, *, reply_markup: Any = None) -> None:
        if self.send_should_fail:
            raise RuntimeError("network down")
        self.sent.append((chat_id, text))
        self.reply_markups.append(reply_markup)

    def answer_callback_query(self, callback_query_id: str, *, text: str | None = None) -> None:
        self.answered_callbacks.append((callback_query_id, text))

    def get_updates(self, *, offset: int | None, timeout_sec: float) -> list[dict[str, Any]]:
        if self._update_batches:
            return self._update_batches.pop(0)
        return []


class FakeBroker:
    def __init__(self, *, position: BrokerPosition, equity: float) -> None:
        self._position = position
        self._equity = equity

    def get_position(self, symbol: str) -> BrokerPosition:
        return self._position

    def get_equity(self, *, reference_price: float | None = None) -> float:
        return self._equity

    def place_order(self, request: Any, *, reference_price: float | None = None) -> Any:
        raise NotImplementedError


def _risk_manager() -> RiskManager:
    return RiskManager(
        RiskConfig(
            risk_per_trade_pct=0.005,
            stop_loss_pct=0.02,
            daily_loss_limit_pct=0.03,
            max_drawdown_kill_switch_pct=0.20,
            max_concurrent_positions=1,
            max_exposure_per_symbol_pct=1.0,
        ),
        initial_capital=10_000.0,
    )


def _db(tmp_path: Path) -> Path:
    db_path = tmp_path / "test.sqlite3"
    init_db(db_path, schema_path=Path("db/schema.sql"))
    return db_path


# --- TelegramNotifier ----------------------------------------------------------------


def test_notifier_sends_message() -> None:
    client = FakeTelegramClient()
    notifier = TelegramNotifier(client=client, chat_id="123")

    notifier.send("hello")

    assert client.sent == [("123", "hello")]


def test_notifier_swallows_send_errors(tmp_path: Path) -> None:
    client = FakeTelegramClient()
    client.send_should_fail = True
    logger = configure_json_logging(log_path=tmp_path / "log.jsonl")
    notifier = TelegramNotifier(client=client, chat_id="123", logger=logger)

    notifier.send("hello")  # не должно бросить исключение


# --- TradingState ----------------------------------------------------------------------


def test_trading_state_pause_toggle(tmp_path: Path) -> None:
    broker = FakeBroker(
        position=BrokerPosition(symbol="BTCUSDT", side="flat", qty=0.0, entry_price=None),
        equity=10_000.0,
    )
    state = TradingState(
        symbol="BTCUSDT",
        mode="paper",
        broker=broker,
        risk_manager=_risk_manager(),
        db_path=_db(tmp_path),
    )

    assert state.is_paused() is False
    state.set_paused(True)
    assert state.is_paused() is True
    state.set_paused(False)
    assert state.is_paused() is False


def test_trading_state_should_alert_deduplicates_same_key(tmp_path: Path) -> None:
    broker = FakeBroker(
        position=BrokerPosition(symbol="BTCUSDT", side="flat", qty=0.0, entry_price=None),
        equity=10_000.0,
    )
    state = TradingState(
        symbol="BTCUSDT",
        mode="paper",
        broker=broker,
        risk_manager=_risk_manager(),
        db_path=_db(tmp_path),
    )

    assert state.should_alert("kill_switch") is True
    assert state.should_alert("kill_switch") is False
    assert state.should_alert(None) is False
    assert state.should_alert("kill_switch") is True


def test_trading_state_status_text_contains_key_fields(tmp_path: Path) -> None:
    broker = FakeBroker(
        position=BrokerPosition(symbol="BTCUSDT", side="long", qty=0.5, entry_price=100.0),
        equity=9_500.0,
    )
    state = TradingState(
        symbol="BTCUSDT",
        mode="paper",
        broker=broker,
        risk_manager=_risk_manager(),
        db_path=_db(tmp_path),
    )

    text = state.status_text()

    assert "BTCUSDT" in text
    assert "9500.00" in text
    assert "long" in text


# --- TelegramCommandListener -----------------------------------------------------------


def _state(tmp_path: Path, *, position: BrokerPosition | None = None) -> TradingState:
    broker = FakeBroker(
        position=position
        or BrokerPosition(symbol="BTCUSDT", side="flat", qty=0.0, entry_price=None),
        equity=10_000.0,
    )
    return TradingState(
        symbol="BTCUSDT",
        mode="paper",
        broker=broker,
        risk_manager=_risk_manager(),
        db_path=_db(tmp_path),
    )


def test_command_listener_status_replies_with_status_text(tmp_path: Path) -> None:
    client = FakeTelegramClient()
    state = _state(tmp_path)
    listener = TelegramCommandListener(client=client, allowed_chat_id="42", state=state)

    listener._handle_update(
        {"update_id": 1, "message": {"chat": {"id": 42}, "text": "/status"}}
    )

    assert len(client.sent) == 1
    assert client.sent[0][0] == "42"
    assert "BTCUSDT" in client.sent[0][1]


def test_command_listener_ignores_messages_from_other_chat(tmp_path: Path) -> None:
    client = FakeTelegramClient()
    state = _state(tmp_path)
    listener = TelegramCommandListener(client=client, allowed_chat_id="42", state=state)

    listener._handle_update(
        {"update_id": 1, "message": {"chat": {"id": 999}, "text": "/stop"}}
    )

    assert client.sent == []
    assert state.is_paused() is False


def test_command_listener_stop_and_start_toggle_pause(tmp_path: Path) -> None:
    client = FakeTelegramClient()
    state = _state(tmp_path)
    listener = TelegramCommandListener(client=client, allowed_chat_id="42", state=state)

    listener._handle_update({"update_id": 1, "message": {"chat": {"id": 42}, "text": "/stop"}})
    assert state.is_paused() is True

    listener._handle_update({"update_id": 2, "message": {"chat": {"id": 42}, "text": "/start"}})
    assert state.is_paused() is False


def test_command_listener_unknown_command_replies_with_help(tmp_path: Path) -> None:
    client = FakeTelegramClient()
    state = _state(tmp_path)
    listener = TelegramCommandListener(client=client, allowed_chat_id="42", state=state)

    listener._handle_update({"update_id": 1, "message": {"chat": {"id": 42}, "text": "/blah"}})

    assert "Неизвестная команда" in client.sent[0][1]


def test_command_listener_start_stop_thread_processes_queued_updates(tmp_path: Path) -> None:
    client = FakeTelegramClient(
        updates=[[{"update_id": 1, "message": {"chat": {"id": 42}, "text": "/status"}}]]
    )
    state = _state(tmp_path)
    listener = TelegramCommandListener(
        client=client, allowed_chat_id="42", state=state, poll_interval_sec=0.01
    )

    listener.start()
    try:
        for _ in range(200):
            if client.sent:
                break
            time.sleep(0.01)
    finally:
        listener.stop()

    assert len(client.sent) == 1


def test_command_listener_poll_failure_is_logged_not_raised(tmp_path: Path) -> None:
    class FailingClient(FakeTelegramClient):
        def get_updates(self, *, offset: int | None, timeout_sec: float) -> list[dict[str, Any]]:
            raise RuntimeError("network down")

    logger = configure_json_logging(log_path=tmp_path / "log.jsonl")
    state = _state(tmp_path)
    listener = TelegramCommandListener(
        client=FailingClient(),
        allowed_chat_id="42",
        state=state,
        poll_interval_sec=0.01,
        logger=logger,
    )

    listener.start()
    time.sleep(0.05)
    listener.stop()  # не должно зависнуть/упасть несмотря на постоянные ошибки поллинга
